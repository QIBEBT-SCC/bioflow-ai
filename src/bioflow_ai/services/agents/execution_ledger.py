"""Project execution transactions. Callers own the transaction and never wait inside it."""

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.crud import execution as ledger
from bioflow_ai.crud import project_workflow
from bioflow_ai.crud.agent import initial_payload
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.models.agent import AgentRun
from bioflow_ai.models.execution import ExecutionBatch, ExecutionRunBinding, ProjectExecution
from bioflow_ai.models.project import Project
from bioflow_ai.models.user import User
from bioflow_ai.schemas.agent import AgentRunStatus
from bioflow_ai.schemas.execution import BatchStatus, ExecutionStatus
from bioflow_ai.schemas.user import CurrentUser
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.schemas.workflow_config import ExecutionScope
from bioflow_ai.schemas.workflow_run import RunStatus
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.workflow.runs import create_project_runs_in_session
from bioflow_ai.utils.jsonable import to_json_object
from bioflow_ai.utils.system import utc_now

if TYPE_CHECKING:
    from bioflow_ai.models.resource import Sample


def _actor(session: Session, owner_id: int, project_id: int) -> tuple[CurrentUser, Project]:
    user = session.get(User, owner_id)
    project = session.get(Project, project_id)
    if (
        not user
        or not user.is_active
        or user.role < UserRole.MEMBER
        or not project
        or (project.owner_id != owner_id and user.role != UserRole.ADMIN)
    ):
        msg = 'Project execution is not authorized.'
        raise ValueError(msg)
    return CurrentUser.model_validate(user), project


def get_or_create_execution(
    session: Session, run: AgentRun, goal: str, language: str | None, wakeup: dict[str, Any] | None
) -> ProjectExecution:
    """Use the originating turn id as the execution id, including after human interrupts."""
    owner_id = run.agent_session.owner_id
    if run.project_id is None:
        msg = 'Auto-executor requires a project.'
        raise ValueError(msg)
    _actor(session, owner_id, run.project_id)
    uid = UUID(wakeup['execution_uid']) if wakeup else run.uid
    execution = session.get(ProjectExecution, uid)
    if execution is None and not wakeup:
        execution = ProjectExecution(
            uid=uid,
            project_id=run.project_id,
            owner_id=owner_id,
            session_uid=run.session_uid,
            goal=goal,
            state_summary={'language': language},
        )
        session.add(execution)
        session.flush()
    if not execution or execution.session_uid != run.session_uid or execution.owner_id != owner_id:
        msg = 'Execution does not belong to the current session.'
        raise ValueError(msg)
    if wakeup:
        inspect_batch_status(session, execution)
    return execution


def record_file_source(
    execution: ProjectExecution,
    *,
    downstream_workflow_uid: str | None = None,
    source_run_uid: UUID | None = None,
    generation: int | None = None,
    report_path: str | None = None,
) -> None:
    """Keep delegated file origins across interruptions and wakeups, once per source."""
    sources = execution.state_summary.get('file_sources', [])
    source: dict[str, Any] = {}
    if downstream_workflow_uid:
        source['downstream_workflow_uid'] = downstream_workflow_uid
    if source_run_uid and generation:
        source.update(source_run_uid=str(source_run_uid), generation=generation)
    if report_path:
        source['report_path'] = report_path
    if source and source not in sources:
        execution.state_summary = {**execution.state_summary, 'file_sources': [*sources, source]}


def inspect_batch_status(session: Session, execution: ProjectExecution) -> dict[str, Any]:
    """Reconcile the current batch, including generations settled directly by the compiler."""
    result: dict[str, Any] = {
        'execution_uid': execution.uid,
        'goal': execution.goal,
        'remaining_repairs': execution.max_repair_rounds - execution.repair_rounds_used,
        'summary': {k: v for k, v in execution.state_summary.items() if k != 'file_sources'},
    }
    if execution.active_batch_uid:
        batch = session.get_one(ExecutionBatch, execution.active_batch_uid)
        runs = []
        outcomes = set()
        for binding, run in ledger.bound_runs(session, batch.uid):
            if not run or run.generation != binding.generation:
                outcome = BatchStatus.SUPERSEDED.value
            else:
                outcome = run.status.value
                if run.settled:
                    binding.final_status = outcome
                elif run.status != RunStatus.CANCELLED:
                    outcomes.add(BatchStatus.RUNNING)
            outcomes.add(outcome)
            runs.append(
                {
                    'run_uid': binding.workflow_run_uid,
                    'generation': binding.generation,
                    'sample_uid': binding.sample_uid,
                    'status': outcome,
                }
            )
        # Missing/cancelled bindings stop the batch even if other samples are still running.
        priority = (BatchStatus.SUPERSEDED, BatchStatus.CANCELLED, BatchStatus.RUNNING, BatchStatus.FAILED)
        status = next((value for value in priority if value in outcomes), BatchStatus.SUCCEEDED)
        batch.status = status
        if status != BatchStatus.RUNNING:
            batch.end_time = batch.end_time or utc_now()
        if status in {BatchStatus.SUPERSEDED, BatchStatus.CANCELLED}:
            execution.status = ExecutionStatus.PAUSED
        result.update(
            batch_uid=batch.uid,
            workflow_uid=batch.workflow_uid,
            workflow_revision=batch.workflow_revision,
            is_pilot=batch.is_pilot,
            batch_status=status,
            runs=runs,
            failed_runs=[r for r in runs if r['status'] == RunStatus.FAILED],
        )
    return to_json_object({**result, 'status': execution.status})


def submit_workflow_batch(
    session: Session,
    execution: ProjectExecution,
    *,
    workflow_uid: UUID,
    revision: int,
    sample_uids: list[UUID],
    is_pilot: bool,
    key: str,
) -> ExecutionBatch:
    """Commit nothing here. The locked execution, generations and bindings must advance together."""
    actor, project = _actor(session, execution.owner_id, execution.project_id)
    if existing := ledger.batch_by_key(session, execution.uid, key):
        return existing
    previous = inspect_batch_status(session, execution)
    if execution.status != ExecutionStatus.ACTIVE or previous.get('batch_status') == BatchStatus.RUNNING:
        msg = 'Execution paused or already running. Check execution status.'
        raise ValueError(msg)
    workflow = project_workflow.get(session, project.id, workflow_uid)
    if not workflow or workflow.revision != revision or not workflow.enabled:
        msg = 'Workflow missing, disabled or changed. Refresh the workflow list.'
        raise ValueError(msg)
    samples: list[Sample | None]
    if workflow.execution_scope == ExecutionScope.PROJECT_LEVEL:
        if sample_uids or is_pilot:
            msg = 'Project workflows require an empty sample list and no pilot.'
            raise ValueError(msg)
        samples = [None]
    else:
        if not sample_uids or len(set(sample_uids)) != len(sample_uids) or (is_pilot and len(sample_uids) != 1):
            msg = 'Select distinct sample ids. A pilot requires exactly one sample.'
            raise ValueError(msg)
        samples = list(sample_crud.get_by_uids(session, sample_uids, project_id=project.id))
        if len(samples) != len(sample_uids):
            msg = 'Unknown project sample.'
            raise ValueError(msg)
    batch = ExecutionBatch(
        execution_uid=execution.uid,
        workflow_uid=workflow_uid,
        workflow_revision=revision,
        is_pilot=is_pilot,
        idempotency_key=key,
    )
    session.add(batch)
    session.flush()
    runs = create_project_runs_in_session(
        session,
        project_id=project.id,
        project_name=project.name,
        workflow=workflow,
        samples=samples,
        current_user=actor,
        run_name_prefix=None,
    )
    session.add_all(
        ExecutionRunBinding(
            batch_uid=batch.uid, workflow_run_uid=r.uid, generation=r.generation, sample_uid=r.sample_uid
        )
        for r in runs
    )
    execution.active_batch_uid = batch.uid
    session.flush()
    return batch


def mark_waiting_workflow(session: Session, execution: ProjectExecution, summary: str) -> dict[str, Any]:
    """Yield only for unfinished work. Cached results continue in the current turn."""
    execution.state_summary = {**execution.state_summary, 'continuation': summary}
    result = inspect_batch_status(session, execution)
    if result.get('batch_status') == BatchStatus.RUNNING:
        execution.status = ExecutionStatus.WAITING_WORKFLOW
        result['status'] = execution.status.value
    return result


def record_repair_attempt(execution: ProjectExecution, call_id: str) -> None:
    """Charge once per delegated repair call, even if a human interrupt replays its wrapper."""
    attempts: list[str] = list(execution.state_summary.get('repairs', []))
    if call_id in attempts:
        return
    if execution.repair_rounds_used >= execution.max_repair_rounds:
        msg = 'Automatic repair limit reached. Ask the user for guidance.'
        raise ValueError(msg)
    execution.repair_rounds_used += 1
    execution.state_summary = {**execution.state_summary, 'repairs': [*attempts, call_id]}


def pause_session_executions(session: Session, session_uid: UUID) -> int:
    """Pause waiting auto-executions in a session without cancelling already running workflows."""
    with committing(session):
        waiting = list(
            session.scalars(
                select(ProjectExecution)
                .where(
                    ProjectExecution.session_uid == session_uid,
                    ProjectExecution.status == ExecutionStatus.WAITING_WORKFLOW,
                )
                .with_for_update()
            )
        )
        for item in waiting:
            item.status = ExecutionStatus.PAUSED
        return len(waiting)


def finish_execution_turn(session: Session, run: AgentRun) -> None:
    """Keep a yielded batch alive even though its agent run is terminal."""
    wakeup = initial_payload(session, run.uid).get('wakeup_payload')
    uid = UUID(wakeup['execution_uid']) if wakeup else run.uid
    execution = session.get(ProjectExecution, uid, with_for_update=True)
    if not execution or execution.status == ExecutionStatus.PAUSED:
        return
    if run.status == AgentRunStatus.CANCELLED:
        execution.status = ExecutionStatus.PAUSED
    elif run.status == AgentRunStatus.FAILED:
        execution.status = ExecutionStatus.FAILED
    elif execution.status == ExecutionStatus.ACTIVE:
        # A model may close its turn immediately after submitting, without calling yield.
        batch = session.get(ExecutionBatch, execution.active_batch_uid) if execution.active_batch_uid else None
        if batch and batch.status == BatchStatus.RUNNING:
            execution.status = ExecutionStatus.WAITING_WORKFLOW
        else:
            execution.status = (
                ExecutionStatus.FAILED if batch and batch.status == BatchStatus.FAILED else ExecutionStatus.COMPLETED
            )
