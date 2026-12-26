"""Workflow run persistence; callers own transactions and business decisions."""

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import case, delete, func, or_, select, update
from sqlalchemy.orm import Session, defer

from bioflow_ai.infrastructure.workflow_events import record_changes
from bioflow_ai.models.workflow import NodeRun, WorkflowRun
from bioflow_ai.schemas.workflow_run import RunStatus


def get(session: Session, uid: uuid.UUID, *, lock: bool = False, defer_graph: bool = False) -> WorkflowRun | None:
    """Load a run, optionally taking a ``FOR NO KEY UPDATE`` row lock."""
    if not lock:
        return session.get(WorkflowRun, uid, options=[defer(WorkflowRun.workflow)] if defer_graph else None)
    return session.scalar(
        select(WorkflowRun)
        .where(WorkflowRun.uid == uid)
        .with_for_update(key_share=True)
        .execution_options(populate_existing=True)
    )


def insert(session: Session, run: WorkflowRun) -> None:
    """Stage a run without flushing or committing the caller's transaction."""
    session.add(run)


def find_project_run(
    session: Session,
    project_id: int,
    workflow_uid: uuid.UUID,
    sample_uid: uuid.UUID | None,
) -> WorkflowRun | None:
    """Find and lock the reusable identity for a project/workflow/sample."""
    statement = select(WorkflowRun).where(
        WorkflowRun.project_id == project_id,
        WorkflowRun.workflow_uid == workflow_uid,
    )
    statement = (
        statement.where(WorkflowRun.sample_uid.is_(None))
        if sample_uid is None
        else statement.where(WorkflowRun.sample_uid == sample_uid)
    )
    return session.scalar(statement.with_for_update(key_share=True))


def get_page(
    session: Session,
    *,
    owner_id: int | None,
    project_id: int | None = None,
    workflow_uid: uuid.UUID | None = None,
    status: RunStatus | None = None,
    offset: int = 0,
    limit: int = 20,
) -> tuple[list[WorkflowRun], int]:
    """Load a page of top-level runs without deserializing graph definitions."""
    filters = [WorkflowRun.parent_node_uid.is_(None)]
    if owner_id is not None:
        filters.append(WorkflowRun.owner_id == owner_id)
    if project_id is not None:
        filters.append(WorkflowRun.project_id == project_id)
    if workflow_uid is not None:
        filters.append(WorkflowRun.workflow_uid == workflow_uid)
    if status is not None:
        filters.append(WorkflowRun.status == status)
    statement = (
        select(WorkflowRun)
        .options(defer(WorkflowRun.workflow))
        .where(*filters)
        .order_by(WorkflowRun.create_time.desc(), WorkflowRun.uid.desc())
        .offset(offset)
        .limit(limit)
    )
    count_statement = select(func.count()).select_from(WorkflowRun).where(*filters)
    runs = list(session.scalars(statement))
    total = session.scalar(count_statement) or 0
    return runs, total


def count_by_status(session: Session, *, owner_id: int | None, project_id: int | None = None) -> dict[RunStatus, int]:
    """Count top-level runs by persisted status."""
    filters = [WorkflowRun.parent_node_uid.is_(None)]
    if owner_id is not None:
        filters.append(WorkflowRun.owner_id == owner_id)
    if project_id is not None:
        filters.append(WorkflowRun.project_id == project_id)
    statement = select(WorkflowRun.status, func.count()).where(*filters).group_by(WorkflowRun.status)
    return dict(session.execute(statement).tuples().all())


def has_project_runs(session: Session, project_id: int) -> bool:
    """Return whether the project has at least one top-level workflow run."""
    statement = (
        select(WorkflowRun.uid)
        .where(WorkflowRun.project_id == project_id, WorkflowRun.parent_node_uid.is_(None))
        .limit(1)
    )
    return session.scalar(statement) is not None


def list_for_workflow(
    session: Session, *, project_id: int, workflow_uid: uuid.UUID, owner_id: int | None
) -> list[WorkflowRun]:
    """Load current runs belonging to a project workflow."""
    filters = [WorkflowRun.project_id == project_id, WorkflowRun.workflow_uid == workflow_uid]
    if owner_id is not None:
        filters.append(WorkflowRun.owner_id == owner_id)
    return list(session.scalars(select(WorkflowRun).where(*filters).order_by(WorkflowRun.sample_uid)))


def count_active_by_workflow(
    session: Session,
    project_id: int,
    workflow_uids: Sequence[uuid.UUID],
) -> dict[uuid.UUID, tuple[int, int]]:
    """Count unsettled top-level runs and cancel-requested runs per project workflow."""
    if not workflow_uids:
        return {}
    rows = session.execute(
        select(
            WorkflowRun.workflow_uid,
            func.count(WorkflowRun.uid),
            func.coalesce(func.sum(case((WorkflowRun.cancel_requested.is_(True), 1), else_=0)), 0),
        )
        .where(
            WorkflowRun.project_id == project_id,
            WorkflowRun.workflow_uid.in_(workflow_uids),
            WorkflowRun.parent_node_uid.is_(None),
            WorkflowRun.settled.is_(False),
        )
        .group_by(WorkflowRun.workflow_uid)
    )
    return {wf_uid: (int(active), int(cancelling)) for wf_uid, active, cancelling in rows if wf_uid is not None}


def list_unsettled_for_workflow(
    session: Session,
    *,
    project_id: int,
    workflow_uid: uuid.UUID,
) -> list[WorkflowRun]:
    """Load unsettled top-level runs for a project workflow in deterministic lock order."""
    statement = (
        select(WorkflowRun)
        .where(
            WorkflowRun.project_id == project_id,
            WorkflowRun.workflow_uid == workflow_uid,
            WorkflowRun.parent_node_uid.is_(None),
            WorkflowRun.settled.is_(False),
        )
        .order_by(WorkflowRun.uid)
    )
    return list(session.scalars(statement))


def list_children(session: Session, parent_node_uid: uuid.UUID) -> list[WorkflowRun]:
    """Load child runs in item order without locking them."""
    statement = (
        select(WorkflowRun).where(WorkflowRun.parent_node_uid == parent_node_uid).order_by(WorkflowRun.item_index)
    )
    return list(session.scalars(statement))


def list_children_for_nodes(
    session: Session,
    parent_node_uids: Sequence[uuid.UUID],
    *,
    lock: bool = False,
) -> list[WorkflowRun]:
    """Load child runs across parent ForEach nodes in deterministic UID lock order."""
    if not parent_node_uids:
        return []
    statement = select(WorkflowRun).where(WorkflowRun.parent_node_uid.in_(parent_node_uids)).order_by(WorkflowRun.uid)
    if lock:
        statement = statement.with_for_update(key_share=True)
    return list(session.scalars(statement))


def count_active_children(session: Session, parent_node_uid: uuid.UUID) -> int:
    """Count started child runs that have not settled yet."""
    return (
        session.scalar(
            select(func.count(WorkflowRun.uid)).where(
                WorkflowRun.parent_node_uid == parent_node_uid,
                WorkflowRun.start_time.is_not(None),
                WorkflowRun.settled.is_(False),
            )
        )
        or 0
    )


def count_unsettled_children_for_node(session: Session, parent_node_uid: uuid.UUID) -> int:
    """Count unsettled child runs under one ForEach node."""
    return (
        session.scalar(
            select(func.count(WorkflowRun.uid)).where(
                WorkflowRun.parent_node_uid == parent_node_uid,
                WorkflowRun.settled.is_(False),
            )
        )
        or 0
    )


def lock_unstarted_children(session: Session, parent_node_uid: uuid.UUID, limit: int) -> list[WorkflowRun]:
    """Lock up to ``limit`` waiting child runs in item order without blocking on started items."""
    if limit <= 0:
        return []
    statement = (
        select(WorkflowRun)
        .where(WorkflowRun.parent_node_uid == parent_node_uid, WorkflowRun.start_time.is_(None))
        .order_by(WorkflowRun.item_index)
        .limit(limit)
        .with_for_update(key_share=True, skip_locked=True)
    )
    return list(session.scalars(statement))


def count_children_by_state(
    session: Session, parent_node_uids: Sequence[uuid.UUID]
) -> list[tuple[uuid.UUID, RunStatus, bool, bool, int]]:
    """Group children by parent, status, start presence and settlement."""
    if not parent_node_uids:
        return []
    started = WorkflowRun.start_time.is_not(None)
    rows = session.execute(
        select(WorkflowRun.parent_node_uid, WorkflowRun.status, started, WorkflowRun.settled, func.count())
        .where(WorkflowRun.parent_node_uid.in_(parent_node_uids))
        .group_by(WorkflowRun.parent_node_uid, WorkflowRun.status, started, WorkflowRun.settled)
    )
    return [tuple(row) for row in rows]


def count_unsettled_children(session: Session, run_uid: uuid.UUID) -> int:
    """Count unsettled children across a run's control nodes."""
    return (
        session.scalar(
            select(func.count(WorkflowRun.uid))
            .join(NodeRun, WorkflowRun.parent_node_uid == NodeRun.uid)
            .where(NodeRun.run_uid == run_uid, WorkflowRun.settled.is_(False))
        )
        or 0
    )


def list_unsettled_uids(session: Session) -> list[uuid.UUID]:
    """Load run identities awaiting settlement, excluding waiting ForEach items."""
    return list(
        session.scalars(
            select(WorkflowRun.uid)
            .where(
                WorkflowRun.settled.is_(False),
                or_(WorkflowRun.parent_node_uid.is_(None), WorkflowRun.start_time.is_not(None)),
            )
            .order_by(WorkflowRun.uid)
        )
    )


def update_unstarted_children(session: Session, parent_node_uid: uuid.UUID, values: dict[str, Any]) -> None:
    """Update only children that have not started."""
    changed = session.scalars(
        update(WorkflowRun)
        .where(WorkflowRun.parent_node_uid == parent_node_uid, WorkflowRun.start_time.is_(None))
        .values(**values)
        .returning(WorkflowRun.uid)
    )
    record_changes(session, changed)


def get_parent_details(session: Session, node_uids: Sequence[uuid.UUID]) -> dict[uuid.UUID, tuple[uuid.UUID, str, str]]:
    """Batch-load parent node and run labels."""
    if not node_uids:
        return {}
    rows = session.execute(
        select(NodeRun.uid, NodeRun.run_uid, WorkflowRun.name, NodeRun.name)
        .join(WorkflowRun, WorkflowRun.uid == NodeRun.run_uid)
        .where(NodeRun.uid.in_(node_uids))
    )
    return {uid: (run_uid, run_name, node_name) for uid, run_uid, run_name, node_name in rows}


def delete_for_project(session: Session, project_id: int) -> None:
    """Delete a project's runs inside the caller's transaction."""
    rows = session.execute(
        delete(WorkflowRun).where(WorkflowRun.project_id == project_id).returning(WorkflowRun.uid, WorkflowRun.owner_id)
    ).all()
    record_changes(session, (uid for uid, _ in rows), (owner for _, owner in rows))


def delete_for_workflow(session: Session, project_id: int, workflow_uid: uuid.UUID) -> None:
    """Delete project workflow runs; database cascades remove execution records."""
    rows = session.execute(
        delete(WorkflowRun)
        .where(WorkflowRun.project_id == project_id, WorkflowRun.workflow_uid == workflow_uid)
        .returning(WorkflowRun.uid, WorkflowRun.owner_id)
    ).all()
    record_changes(session, (uid for uid, _ in rows), (owner for _, owner in rows))
