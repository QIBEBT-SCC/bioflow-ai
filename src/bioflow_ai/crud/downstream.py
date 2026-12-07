"""CRUD helpers for downstream workflows, runs, and node runs."""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.models.downstream import DownstreamNodeRun, DownstreamRun, DownstreamWorkflow
from bioflow_ai.schemas.downstream import ACTIVE_DOWNSTREAM_RUN_STATUSES, DownstreamNodeRunStatus
from bioflow_ai.utils.system import utc_now


def insert_workflow(session: Session, workflow: DownstreamWorkflow) -> DownstreamWorkflow:
    """Stage a new downstream workflow row."""
    session.add(workflow)
    session.flush()
    session.refresh(workflow)
    return workflow


def get_workflow(session: Session, workflow_uid: uuid.UUID) -> DownstreamWorkflow | None:
    """Return a downstream workflow by UID."""
    return session.get(DownstreamWorkflow, workflow_uid)


def get_project_workflow(session: Session, project_id: int, workflow_uid: uuid.UUID) -> DownstreamWorkflow | None:
    """Return a downstream workflow scoped to ``project_id``."""
    statement = select(DownstreamWorkflow).where(
        DownstreamWorkflow.uid == workflow_uid,
        DownstreamWorkflow.project_id == project_id,
    )
    return session.scalar(statement)


def list_project_workflows(session: Session, project_id: int) -> list[DownstreamWorkflow]:
    """List downstream workflows under a project ordered by most recently updated."""
    statement = (
        select(DownstreamWorkflow)
        .where(DownstreamWorkflow.project_id == project_id)
        .order_by(DownstreamWorkflow.update_time.desc())
    )
    return list(session.scalars(statement))


def delete_workflow(session: Session, workflow: DownstreamWorkflow) -> None:
    """Stage deletion of a downstream workflow."""
    session.delete(workflow)
    session.flush()


def insert_run(session: Session, run: DownstreamRun) -> DownstreamRun:
    """Stage a new downstream run row."""
    session.add(run)
    session.flush()
    session.refresh(run)
    return run


def get_run(session: Session, run_uid: uuid.UUID) -> DownstreamRun | None:
    """Return a downstream run by UID."""
    return session.get(DownstreamRun, run_uid)


def get_workflow_run(session: Session, workflow_uid: uuid.UUID, run_uid: uuid.UUID) -> DownstreamRun | None:
    """Return a downstream run scoped to ``workflow_uid``."""
    statement = select(DownstreamRun).where(
        DownstreamRun.uid == run_uid,
        DownstreamRun.workflow_uid == workflow_uid,
    )
    return session.scalar(statement)


def list_workflow_runs(
    session: Session,
    workflow_uid: uuid.UUID,
    *,
    offset: int = 0,
    limit: int = 20,
) -> list[DownstreamRun]:
    """List downstream runs for a workflow ordered newest first."""
    statement = (
        select(DownstreamRun)
        .where(DownstreamRun.workflow_uid == workflow_uid)
        .order_by(DownstreamRun.create_time.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(session.scalars(statement))


def get_active_run(session: Session, workflow_uid: uuid.UUID) -> DownstreamRun | None:
    """Return the active (pending or running) downstream run for a workflow, if any."""
    statement = (
        select(DownstreamRun)
        .where(
            DownstreamRun.workflow_uid == workflow_uid,
            DownstreamRun.status.in_(ACTIVE_DOWNSTREAM_RUN_STATUSES),
        )
        .order_by(DownstreamRun.create_time.desc())
    )
    return session.scalar(statement)


def get_node_run(session: Session, run_uid: uuid.UUID, node_id: str) -> DownstreamNodeRun | None:
    """Return one node run row within a run."""
    statement = select(DownstreamNodeRun).where(
        DownstreamNodeRun.run_uid == run_uid,
        DownstreamNodeRun.node_id == node_id,
    )
    return session.scalar(statement)


def list_node_runs(session: Session, run_uid: uuid.UUID) -> list[DownstreamNodeRun]:
    """List all node runs belonging to a run."""
    statement = (
        select(DownstreamNodeRun)
        .where(DownstreamNodeRun.run_uid == run_uid)
        .order_by(DownstreamNodeRun.update_time.asc())
    )
    return list(session.scalars(statement))


def upsert_node_run(
    session: Session,
    run_uid: uuid.UUID,
    node_id: str,
    *,
    node_type: str,
    status: DownstreamNodeRunStatus,
    fingerprint: str | None = None,
    output_kind: str = 'none',
    output_path: str | None = None,
    extra_outputs: dict[str, Any] | None = None,
    log_path: str | None = None,
    error_message: str | None = None,
    duration_ms: int = 0,
) -> DownstreamNodeRun:
    """Create or update a node run record for ``(run_uid, node_id)``."""
    existing = get_node_run(session, run_uid, node_id)
    if existing is None:
        record = DownstreamNodeRun(
            run_uid=run_uid,
            node_id=node_id,
            node_type=node_type,
            status=status,
            fingerprint=fingerprint,
            output_kind=output_kind,
            output_path=output_path,
            extra_outputs=dict(extra_outputs or {}),
            log_path=log_path,
            error_message=error_message,
            duration_ms=duration_ms,
        )
        session.add(record)
        session.flush()
        session.refresh(record)
        return record

    existing.node_type = node_type
    existing.status = status
    if fingerprint is not None:
        existing.fingerprint = fingerprint
    existing.output_kind = output_kind
    existing.output_path = output_path
    existing.extra_outputs = dict(extra_outputs or {})
    if log_path is not None:
        existing.log_path = log_path
    existing.error_message = error_message
    existing.duration_ms = duration_ms
    existing.update_time = utc_now()
    session.flush()
    session.refresh(existing)
    return existing
