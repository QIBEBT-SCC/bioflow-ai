"""Tools for a single auto-executor turn. No transaction spans a nested graph invocation."""

import asyncio
from collections import defaultdict
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import ToolRuntime
from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.crud.execution import bound_runs
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.agents.fs_agent.downstream_builder import build_downstream_builder
from bioflow_ai.llm.agents.fs_agent.project_planner import build_project_planner
from bioflow_ai.llm.agents.workflow_agent.workflow_assistant import build_workflow_assistant
from bioflow_ai.llm.agents.workflow_agent.workflow_editor import build_workflow_editor
from bioflow_ai.llm.context import AutoExecutorContext, WorkflowAssistantContext
from bioflow_ai.models.agent import AgentRun
from bioflow_ai.models.downstream import DownstreamRun
from bioflow_ai.models.execution import ProjectExecution
from bioflow_ai.models.resource import Sample
from bioflow_ai.models.workflow import ProjectWorkflow, WorkflowRun
from bioflow_ai.schemas.downstream import ACTIVE_DOWNSTREAM_RUN_STATUSES
from bioflow_ai.schemas.execution import BatchStatus, ExecutionStatus
from bioflow_ai.schemas.workflow_run import RunStatus
from bioflow_ai.services.agents.downstream_builder import (
    finalize_downstream_step,
    has_upstream_dynamic_outputs,
    missing_upstream_outputs_message,
    prepare_downstream_builder_run,
)
from bioflow_ai.services.agents.execution_ledger import (
    inspect_batch_status,
    mark_waiting_workflow,
    record_file_source,
    record_repair_attempt,
    submit_workflow_batch,
)
from bioflow_ai.services.agents.progress import editor_result, planner_changes
from bioflow_ai.services.agents.project_documents import PLAN_FILENAME, SAMPLES_FILENAME
from bioflow_ai.services.agents.workflow_assistant import prepare_workflow_assistant_input
from bioflow_ai.services.agents.workflow_editor import prepare_editor
from bioflow_ai.services.workflow.runs import WorkflowRunConflictError, WorkflowRunNotFoundError
from bioflow_ai.utils.file.paths import to_safe_path_segment


def _call_id(runtime: ToolRuntime[AutoExecutorContext]) -> str:
    return str(uuid5(UUID(runtime.context.agent_run_uid), str(runtime.tool_call_id)))


def _execution(session: Session, context: AutoExecutorContext) -> ProjectExecution:
    return session.get_one(ProjectExecution, UUID(context.execution_uid), with_for_update=True)


def _source(session: Session, project_id: int, uid: UUID, generation: int | None) -> WorkflowRun:
    run = session.get(WorkflowRun, uid)
    if not run or run.project_id != project_id or run.generation != generation:
        msg = 'Missing or superseded run. Check the project and generation.'
        raise ValueError(msg)
    return run


@tool
def list_project_workflows(runtime: ToolRuntime[AutoExecutorContext]) -> list[dict[str, Any]]:
    """List saved project workflows with revision, scope and current generation outcomes."""
    project_id = runtime.context.project_id
    with Session(engine) as session:
        recent = defaultdict(list)
        statement = select(
            WorkflowRun.workflow_uid,
            WorkflowRun.uid,
            WorkflowRun.generation,
            WorkflowRun.sample_uid,
            WorkflowRun.status,
        ).where(WorkflowRun.project_id == project_id, WorkflowRun.parent_node_uid.is_(None))
        for workflow_uid, uid, generation, sample, status in session.execute(statement):
            recent[workflow_uid].append(
                {
                    'run_uid': str(uid),
                    'generation': generation,
                    'sample_uid': str(sample) if sample else None,
                    'status': status.value,
                }
            )
        workflows = session.execute(
            select(
                ProjectWorkflow.uid,
                ProjectWorkflow.name,
                ProjectWorkflow.execution_scope,
                ProjectWorkflow.enabled,
                ProjectWorkflow.revision,
            ).where(ProjectWorkflow.project_id == project_id)
        )
        return [
            {
                'workflow_uid': str(w.uid),
                'name': w.name,
                'scope': w.execution_scope.name,
                'enabled': w.enabled,
                'revision': w.revision,
                'runs': recent[w.uid],
            }
            for w in workflows
        ]


@tool
def list_project_samples(runtime: ToolRuntime[AutoExecutorContext]) -> list[dict[str, str]]:
    """List selectable samples in the current project, in name order."""
    with Session(engine) as session:
        rows = session.execute(
            select(Sample.uid, Sample.sample_name)
            .where(Sample.project_id == runtime.context.project_id)
            .order_by(Sample.sample_name)
        )
        return [{'sample_uid': str(uid), 'name': name} for uid, name in rows]


@tool
async def plan_project(request: str, runtime: ToolRuntime[AutoExecutorContext]) -> dict[str, Any]:
    """Delegate sample/file registration (SAMPLES.md), analysis planning (PLAN.md) and plan confirmation in one call."""
    ctx = runtime.context
    values = await build_project_planner(nested=True).ainvoke(
        {'messages': [HumanMessage(content=request)]}, context=ctx
    )
    for change in planner_changes(ctx.project_id):
        runtime.stream_writer({'resource_changed': change})
    root = Path(ctx.workdir)
    return {
        'summary': values['messages'][-1].text,
        'samples_ready': (root / SAMPLES_FILENAME).is_file(),
        'plan_ready': (root / PLAN_FILENAME).is_file(),
    }


@tool
async def edit_workflow(
    request: str,
    runtime: ToolRuntime[AutoExecutorContext],
    workflow_uid: UUID | None = None,
    source_run_uid: UUID | None = None,
    generation: int | None = None,
) -> dict[str, Any]:
    """Build or edit a workflow. To repair a failed run always supply its source_run_uid and generation."""
    ctx = runtime.context
    current = HumanMessage(content=request)
    call_id = _call_id(runtime)
    try:
        with Session(engine) as session, session.begin():
            execution = _execution(session, ctx)
            snapshot = inspect_batch_status(session, execution)
            if execution.status != ExecutionStatus.ACTIVE or snapshot.get('batch_status') == BatchStatus.RUNNING:
                return {'error': 'Execution paused or batch still running.'}
            if source_run_uid:
                source = _source(session, ctx.project_id, source_run_uid, generation)
                if source.status == RunStatus.FAILED:
                    record_repair_attempt(execution, call_id)
            parent = session.get_one(AgentRun, UUID(ctx.agent_run_uid))
            context, inputs = prepare_editor(
                session,
                parent,
                source_run_uid,
                Path(ctx.workdir),
                ctx.language,
                [],
                current,
                resumed=False,
                workflow_uid=workflow_uid,
            )
    except ValueError as error:
        return {'error': str(error)}
    context = context.model_copy(update={'agent_run_uid': call_id})
    values = await build_workflow_editor(nested=True).ainvoke(inputs, context=context)
    result, changes = editor_result(ctx.project_id, values, context)
    with Session(engine) as session, session.begin():
        record_file_source(
            _execution(session, ctx),
            source_run_uid=source_run_uid,
            generation=context.source_generation,
            report_path=result.get('update_path'),
        )
    for change in changes:
        runtime.stream_writer({'resource_changed': change})
    return {
        **result,
        'outcome': 'saved' if result['workflow_changed'] else 'no_change',
        'summary': values['messages'][-1].text,
    }


@tool
async def inspect_workflow_run(
    source_run_uid: UUID, generation: int, question: str, runtime: ToolRuntime[AutoExecutorContext]
) -> dict[str, Any]:
    """Ask the read-only assistant about a specific run generation, optionally requesting a diagnosis report."""
    ctx = runtime.context
    try:
        with Session(engine) as session:
            source = _source(session, ctx.project_id, source_run_uid, generation)
            context = WorkflowAssistantContext(
                user_id=ctx.user_id,
                language=ctx.language,
                project_id=ctx.project_id,
                workdir=ctx.workdir,
                agent_run_uid=_call_id(runtime),
                source_run_uid=str(source.uid),
                source_generation=generation,
                workflow_uid=str(source.workflow_uid) if source.workflow_uid else None,
                run_base_dir=source.base_dir,
            )
    except ValueError as error:
        return {'error': str(error)}
    inputs = prepare_workflow_assistant_input([], HumanMessage(content=question), context, None)
    values = await build_workflow_assistant(nested=True).ainvoke(inputs, context=context)
    with Session(engine) as session, session.begin():
        record_file_source(
            _execution(session, ctx),
            source_run_uid=source_run_uid,
            generation=generation,
            report_path=values.get('diagnosis_path'),
        )
    return {'summary': values['messages'][-1].text, 'diagnosis_path': values.get('diagnosis_path')}


@tool
def submit_workflow(
    workflow_uid: UUID,
    revision: int,
    sample_uids: list[UUID],
    runtime: ToolRuntime[AutoExecutorContext],
    *,
    is_pilot: bool = False,
) -> dict[str, Any]:
    """Submit one revision. Use [] for project scope, explicit sample ids otherwise, one id for a pilot."""
    try:
        with Session(engine) as session, session.begin():
            execution = _execution(session, runtime.context)
            batch = submit_workflow_batch(
                session,
                execution,
                workflow_uid=workflow_uid,
                revision=revision,
                sample_uids=sample_uids,
                is_pilot=is_pilot,
                key=_call_id(runtime),
            )
            return {
                'batch_uid': str(batch.uid),
                'is_pilot': batch.is_pilot,
                'status': batch.status.value,
                'runs': [
                    {
                        'run_uid': str(binding.workflow_run_uid),
                        'generation': binding.generation,
                        'sample_uid': str(binding.sample_uid) if binding.sample_uid else None,
                    }
                    for binding, _ in bound_runs(session, batch.uid)
                ],
            }
    except (ValueError, WorkflowRunConflictError, WorkflowRunNotFoundError) as error:
        return {'error': str(error)}


@tool
def get_execution_status(runtime: ToolRuntime[AutoExecutorContext]) -> dict[str, Any]:
    """Check the current execution and its latest batch, including failed generation references."""
    with Session(engine) as session, session.begin():
        execution = _execution(session, runtime.context)
        result = inspect_batch_status(session, execution)
        if not execution.active_batch_uid:
            waiting = session.scalars(
                select(ProjectExecution)
                .where(
                    ProjectExecution.session_uid == execution.session_uid,
                    ProjectExecution.status == ExecutionStatus.WAITING_WORKFLOW,
                )
                .with_for_update()
            )
            result['waiting_executions'] = [inspect_batch_status(session, other) for other in waiting]
        return result


@tool
def yield_until_settled(
    batch_uid: UUID, continuation: str, runtime: ToolRuntime[AutoExecutorContext]
) -> dict[str, Any]:
    """Register background wait for a running batch (include remaining samples/next steps), or return immediately if settled."""
    with Session(engine) as session, session.begin():
        execution = _execution(session, runtime.context)
        if execution.active_batch_uid != batch_uid:
            return {'error': 'Unknown current batch. Check execution status.'}
        result = mark_waiting_workflow(session, execution, continuation)
        if execution.status in {ExecutionStatus.WAITING_WORKFLOW, ExecutionStatus.PAUSED}:
            result['note'] = (
                'Background wait registered. Briefly summarize this stage for the user in plain text and end this turn.'
            )
        return result


def _has_unfinished_samples(session: Session, project_id: int, workflow_uid: UUID) -> bool:
    succeeded = select(WorkflowRun.uid).where(
        WorkflowRun.workflow_uid == workflow_uid,
        WorkflowRun.sample_uid == Sample.uid,
        WorkflowRun.parent_node_uid.is_(None),
        WorkflowRun.settled,
        WorkflowRun.status == RunStatus.SUCCEEDED,
    )
    missing = select(Sample.uid).where(Sample.project_id == project_id, ~succeeded.exists())
    return session.scalar(missing.limit(1)) is not None


@tool
async def build_downstream(
    request: str,
    runtime: ToolRuntime[AutoExecutorContext],
    downstream_workflow_uid: UUID | None = None,
    *,
    allow_pilot_only: bool = False,
) -> dict[str, Any]:
    """Build, run and verify downstream analysis. Allow pilot-only input only on explicit user request."""
    ctx = runtime.context
    step_uid = UUID(_call_id(runtime))
    with Session(engine) as session, session.begin():
        # An interrupted child owns an existing step. Resume it without re-applying launch gates.
        step = session.get(DownstreamRun, step_uid)
        if step is not None:
            if step.status not in ACTIVE_DOWNSTREAM_RUN_STATUSES:
                record_file_source(_execution(session, ctx), downstream_workflow_uid=str(step.workflow_uid))
                return {
                    'run_uid': str(step_uid),
                    'workflow_uid': str(step.workflow_uid),
                    'status': step.status.value,
                    'error_message': step.error_message,
                }
            downstream_workflow_uid = step.workflow_uid
        else:
            execution = _execution(session, ctx)
            snapshot = inspect_batch_status(session, execution)
            if snapshot.get('batch_status') == BatchStatus.RUNNING:
                return {'error': 'Upstream batch still running. Call yield_until_settled first.'}
            if execution.status != ExecutionStatus.ACTIVE:
                return {'error': 'Execution paused. Stop automatic execution.'}
            if not has_upstream_dynamic_outputs(session, ctx.project_id):
                return {'error': missing_upstream_outputs_message(ctx.language)}
            if snapshot.get('is_pilot') and allow_pilot_only:
                pilot = snapshot['runs'][0]['sample_uid']
                sample = session.get_one(Sample, UUID(pilot))
                folder = to_safe_path_segment(sample.sample_name, fallback=pilot)
                request = f'Use only pilot sample_uid={pilot} in data/collections/<mark>/{folder}/.\n{request}'
            elif snapshot.get('is_pilot') and _has_unfinished_samples(
                session, ctx.project_id, UUID(snapshot['workflow_uid'])
            ):
                return {
                    'error': (
                        'Pilot only. Run the remaining required samples first, '
                        'or set allow_pilot_only for explicit single-sample analysis.'
                    )
                }

    try:
        prepared = await asyncio.to_thread(
            prepare_downstream_builder_run,
            run_uid=UUID(ctx.agent_run_uid),
            owner_id=ctx.user_id,
            project_id=ctx.project_id,
            project_path=Path(ctx.workdir),
            language=ctx.language,
            history=[],
            current_message=HumanMessage(content=request),
            downstream_workflow_uid=downstream_workflow_uid,
            step_uid=step_uid,
        )
    except (ValueError, RuntimeError) as error:
        return {'error': str(error)}
    if prepared is None:
        return {'error': 'Agent run no longer exists.'}
    context, inputs = prepared
    interrupted = cancelled = False
    error_message = None
    summary = ''
    try:
        with Session(engine) as session, session.begin():
            record_file_source(_execution(session, ctx), downstream_workflow_uid=context.downstream_workflow_uid)
        values = await build_downstream_builder().ainvoke(inputs, context=context)
        summary = values['messages'][-1].text
    except GraphBubbleUp:
        interrupted = True
        raise
    except asyncio.CancelledError:
        cancelled = True
        raise
    except Exception as error:
        error_message = f'{type(error).__name__}: {error}'
    finally:
        if not interrupted:
            result = await asyncio.to_thread(
                finalize_downstream_step, context, cancelled=cancelled, error_message=error_message
            )
            runtime.stream_writer(
                {
                    'resource_changed': {
                        'resource': 'downstream_workflow',
                        'uid': context.downstream_workflow_uid,
                        'project_id': ctx.project_id,
                    }
                }
            )
    return {**result, 'summary': summary}
