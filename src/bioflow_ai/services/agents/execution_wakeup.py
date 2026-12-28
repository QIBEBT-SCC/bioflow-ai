"""Resume completed batches as fresh, short-lived agent turns."""

import threading
from uuid import UUID

from loguru import logger
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from bioflow_ai.crud import agent, execution
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.models.agent import AgentEvent, AgentRun, AgentRunDownstreamTarget
from bioflow_ai.models.execution import ProjectExecution
from bioflow_ai.schemas.agent import AgentEventType, AgentName
from bioflow_ai.schemas.execution import BatchStatus, ExecutionStatus
from bioflow_ai.services.agents.execution_ledger import inspect_batch_status
from bioflow_ai.services.agents.sessions import dispatch_agent_run, is_active_run_integrity_error
from bioflow_ai.utils.system import random_uid, utc_now


def wake_execution(session: Session, uid: UUID) -> None:
    """Claim and enqueue one continuation. A concurrent chat turn wins the unique-index race."""
    try:
        with session.begin():
            item = session.get(ProjectExecution, uid, with_for_update={'skip_locked': True})
            if not item or item.status != ExecutionStatus.WAITING_WORKFLOW:
                return
            snapshot = inspect_batch_status(session, item)
            if snapshot.get('batch_status') not in {BatchStatus.SUCCEEDED, BatchStatus.FAILED}:
                return
            if agent.get_active_run(session, item.session_uid):
                return
            item.status = ExecutionStatus.ACTIVE
            snapshot['status'] = item.status.value
            language = item.state_summary.get('language')
            # Keep the page selected at launch even if intervening chat turns targeted another workflow.
            target = agent.get_run_downstream_target(session, item.uid)
            if target:
                snapshot['downstream_workflow_uid'] = str(target.downstream_workflow_uid)
            run_uid = random_uid()
            run = AgentRun(
                uid=run_uid,
                session_uid=item.session_uid,
                project_id=item.project_id,
                agent_name=AgentName.AUTO_EXECUTOR.value,
                checkpoint_thread_id=str(run_uid),
                result_payload={'wakeup_payload': snapshot},
            )
            session.add(run)
            session.flush()
            if target:
                agent.insert_run_downstream_target(
                    session,
                    AgentRunDownstreamTarget(
                        agent_run_uid=run_uid, downstream_workflow_uid=target.downstream_workflow_uid
                    ),
                )
            run.agent_session.update_time = utc_now()
            agent.insert_event(
                session,
                AgentEvent(
                    run_uid=run_uid,
                    event_type=AgentEventType.QUEUED.value,
                    payload={'agent_name': run.agent_name, 'wakeup_payload': snapshot},
                ),
            )
    except IntegrityError as error:
        if is_active_run_integrity_error(error):
            return
        raise
    dispatch_agent_run(session, run, language)


class ExecutionWakeupDispatcher:
    """Scan durable waits independently of node dispatch and Redis notifications."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='execution-wakeup', daemon=True)

    def start(self) -> None:
        """Start the background sweep."""
        self._thread.start()

    def stop(self) -> None:
        """Stop the sweep at API shutdown."""
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.wait(3):
            try:
                with Session(engine) as session:
                    waiting = execution.waiting_uids(session)
                for uid in waiting:
                    try:
                        with Session(engine) as session:
                            wake_execution(session, uid)
                    except Exception:
                        logger.exception('Failed to resume execution {}', uid)
            except Exception:
                logger.exception('Failed to scan waiting executions')
