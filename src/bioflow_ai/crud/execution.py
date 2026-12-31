"""Queries shared by the executor tools and the wakeup dispatcher."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from bioflow_ai.models.execution import ExecutionBatch, ExecutionRunBinding, ProjectExecution
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.schemas.execution import ExecutionStatus


def waiting_uids(session: Session) -> list[UUID]:
    """Snapshot candidates without holding locks across dispatch."""
    return list(
        session.scalars(select(ProjectExecution.uid).where(ProjectExecution.status == ExecutionStatus.WAITING_WORKFLOW))
    )


def has_waiting_execution(session: Session, session_uid: UUID) -> bool:
    """Return whether a chat session currently has an execution waiting on a workflow batch."""
    return (
        session.scalar(
            select(ProjectExecution.uid)
            .where(
                ProjectExecution.session_uid == session_uid,
                ProjectExecution.status == ExecutionStatus.WAITING_WORKFLOW,
            )
            .limit(1)
        )
        is not None
    )


def batch_by_key(session: Session, execution_uid: UUID, key: str) -> ExecutionBatch | None:
    """Find the original batch on tool replay."""
    return session.scalar(
        select(ExecutionBatch).where(
            ExecutionBatch.execution_uid == execution_uid, ExecutionBatch.idempotency_key == key
        )
    )


def bound_runs(session: Session, batch_uid: UUID) -> list[tuple[ExecutionRunBinding, WorkflowRun | None]]:
    """Include missing runs so a workflow reset cannot masquerade as completion."""
    statement = (
        select(ExecutionRunBinding, WorkflowRun)
        .options(load_only(WorkflowRun.generation, WorkflowRun.status, WorkflowRun.settled))
        .outerjoin(WorkflowRun, WorkflowRun.uid == ExecutionRunBinding.workflow_run_uid)
        .where(ExecutionRunBinding.batch_uid == batch_uid)
        .order_by(ExecutionRunBinding.workflow_run_uid)
    )
    return [(binding, run) for binding, run in session.execute(statement)]
