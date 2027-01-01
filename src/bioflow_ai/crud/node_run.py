"""Node run queries and conditional writes; never commit here."""

import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any, NamedTuple

from sqlalchemy import JSON, and_, case, delete, func, or_, select, type_coerce, update
from sqlalchemy.orm import Session, defer, load_only
from sqlalchemy.sql.elements import ColumnElement

from bioflow_ai.infrastructure.workflow_events import record_changes
from bioflow_ai.models.user import User
from bioflow_ai.models.workflow import NodeRun, WorkflowRun
from bioflow_ai.schemas.workflow_run import ACTIVE_NODE_STATUSES, NodeRunStatus, TimelineTask

_NON_TIMELINE_NODE_TYPES = (
    'switch',
    'merge',
    'resource_file',
    'resource_frozen_path',
    'resource_text_file',
    'resource_sequence',
    'resource_db',
    'value_string',
    'bind_param',
    'project_mark',
    'sample_mark',
    'resource_sample_mark_collection',
    'collect_mount_dirs',
    'select_file_in_folder',
    'read_file_content',
    'join_path',
    'optional_file',
    'collect_file_collection',
    'foreach',
    'downstream_summary',
)


def get(session: Session, uid: uuid.UUID, *, lock: bool = False, skip_locked: bool = False) -> NodeRun | None:
    """Load a node with an optional ``FOR NO KEY UPDATE`` row lock."""
    if not lock:
        return session.get(NodeRun, uid)
    return session.scalar(
        select(NodeRun)
        .where(NodeRun.uid == uid)
        .with_for_update(key_share=True, skip_locked=skip_locked)
        .execution_options(populate_existing=True)
    )


def get_run_uid(session: Session, uid: uuid.UUID) -> uuid.UUID | None:
    """Return the immutable owning ``run_uid`` without locking the node row."""
    return session.scalar(select(NodeRun.run_uid).where(NodeRun.uid == uid))


def insert(session: Session, node: NodeRun) -> None:
    """Stage a node without flushing."""
    session.add(node)


def delete_for_run(session: Session, run_uid: uuid.UUID) -> None:
    """Delete a run's nodes; database cascades remove their dependencies."""
    session.execute(delete(NodeRun).where(NodeRun.run_uid == run_uid))
    record_changes(session, [run_uid], reset=[run_uid])


def delete_by_uids(session: Session, uids: Collection[uuid.UUID]) -> None:
    """Delete specific node runs; database cascades remove their dependencies."""
    if not uids:
        return
    affected = session.scalars(delete(NodeRun).where(NodeRun.uid.in_(uids)).returning(NodeRun.run_uid)).all()
    record_changes(session, affected, reset=affected)


def list_for_runs(session: Session, run_uids: Sequence[uuid.UUID]) -> list[NodeRun]:
    """Load nodes for multiple runs in definition order."""
    if not run_uids:
        return []
    return list(
        session.scalars(
            select(NodeRun).where(NodeRun.run_uid.in_(run_uids)).order_by(NodeRun.position_index, NodeRun.uid)
        )
    )


def get_all_by_uid(session: Session, uids: Collection[uuid.UUID], *, lock: bool = False) -> list[NodeRun]:
    """Load nodes in stable lock order."""
    if not uids:
        return []
    statement = select(NodeRun).where(NodeRun.uid.in_(uids)).order_by(NodeRun.uid)
    if lock:
        statement = statement.with_for_update(key_share=True)
    return list(session.scalars(statement))


def _node_list_filters(
    *,
    owner_id: int | None,
    project_id: int | None,
    status: NodeRunStatus | None,
) -> list[ColumnElement[bool]]:
    filters: list[ColumnElement[bool]] = []
    if owner_id is not None:
        filters.append(WorkflowRun.owner_id == owner_id)
    if project_id is not None:
        filters.append(WorkflowRun.project_id == project_id)
    if status is not None:
        filters.append(NodeRun.status == status)
    return filters


_TASK_COLUMNS = (
    NodeRun.uid,
    NodeRun.run_uid,
    NodeRun.definition_node_id,
    NodeRun.node_type,
    NodeRun.name,
    NodeRun.track_progress,
    NodeRun.status,
    NodeRun.prepared_data,
    NodeRun.create_time,
    NodeRun.start_time,
    NodeRun.end_time,
)


def get_page(
    session: Session,
    *,
    owner_id: int | None,
    project_id: int | None = None,
    status: NodeRunStatus | None = None,
    offset: int = 0,
    limit: int = 20,
) -> tuple[list[tuple[NodeRun, WorkflowRun, str]], int]:
    """Load task-center rows and their total count."""
    filters = _node_list_filters(owner_id=owner_id, project_id=project_id, status=status)
    statement = (
        select(NodeRun, WorkflowRun, User.username)
        .options(load_only(*_TASK_COLUMNS), defer(WorkflowRun.workflow))
        .join(WorkflowRun, WorkflowRun.uid == NodeRun.run_uid)
        .join(User, User.id == WorkflowRun.owner_id)
        .where(*filters)
        .order_by(NodeRun.create_time.desc(), NodeRun.uid.desc())
        .offset(offset)
        .limit(limit)
    )
    count_statement = (
        select(func.count()).select_from(NodeRun).join(WorkflowRun, WorkflowRun.uid == NodeRun.run_uid).where(*filters)
    )
    rows = session.execute(statement).all()
    total = session.scalar(count_statement) or 0
    return [tuple(row) for row in rows], total


class NodeProgress(NamedTuple):
    """A status bucket, retaining interval boundaries only for reused nodes."""

    run_uid: uuid.UUID
    status: NodeRunStatus
    reused: bool
    start_time: datetime | None
    end_time: datetime | None
    count: int


def list_progress(session: Session, run_uids: Collection[uuid.UUID]) -> list[NodeProgress]:
    """Count nodes in SQL while preserving overlapping reuse intervals for merging."""
    if not run_uids:
        return []
    reused = NodeRun.prepared_data['reused'].as_boolean().is_(True)
    start = case((reused, NodeRun.start_time))
    end = case((reused, NodeRun.end_time))
    buckets = (NodeRun.run_uid, NodeRun.status, reused, start, end)
    statement = select(*buckets, func.count()).where(NodeRun.run_uid.in_(run_uids)).group_by(*buckets)
    return [NodeProgress(*row) for row in session.execute(statement)]


def list_task_records(session: Session, run_uid: uuid.UUID) -> list[NodeRun]:
    """Load only attributes consumed by the expanded task list."""
    statement = (
        select(NodeRun)
        .options(load_only(*_TASK_COLUMNS))
        .where(NodeRun.run_uid == run_uid)
        .order_by(NodeRun.position_index, NodeRun.uid)
    )
    return list(session.scalars(statement))


def _recent_filters(owner_id: int | None, since: datetime) -> list[ColumnElement[bool]]:
    filters = _node_list_filters(owner_id=owner_id, project_id=None, status=None)
    filters.append(NodeRun.track_progress.is_(True))
    filters.append(NodeRun.node_type.notin_(_NON_TIMELINE_NODE_TYPES))
    filters.append(NodeRun.status.notin_([NodeRunStatus.BLOCKED, NodeRunStatus.SKIPPED]))
    filters.append(
        or_(
            NodeRun.end_time >= since,
            and_(NodeRun.end_time.is_(None), NodeRun.status.in_(ACTIVE_NODE_STATUSES)),
            func.coalesce(NodeRun.start_time, NodeRun.create_time) >= since,
        )
    )
    return filters


def _recent_order() -> tuple[ColumnElement[Any], ...]:
    return (
        NodeRun.end_time.is_(None).desc(),
        func.coalesce(NodeRun.end_time, NodeRun.start_time, NodeRun.create_time).desc(),
        NodeRun.uid.desc(),
    )


def list_timeline(
    session: Session,
    *,
    owner_id: int | None,
    since: datetime,
    limit: int,
    node_uids: Collection[uuid.UUID] | None = None,
    include_active: bool = False,
) -> list[TimelineTask]:
    """Select the display columns directly, avoiding repeated graph and output decoding."""
    statement = (
        select(
            NodeRun.uid,
            NodeRun.name,
            WorkflowRun.name.label('run_name'),
            User.username.label('owner_username'),
            NodeRun.status,
            NodeRun.create_time,
            NodeRun.start_time,
            NodeRun.end_time,
        )
        .join_from(NodeRun, WorkflowRun, WorkflowRun.uid == NodeRun.run_uid)
        .join(User, User.id == WorkflowRun.owner_id)
        .where(*_recent_filters(owner_id, since))
    )
    if node_uids is not None:
        rows = session.execute(statement.where(NodeRun.uid.in_(node_uids)))
    elif include_active:
        # The history cap must not hide active work, even for large batches.
        active = NodeRun.status.in_(ACTIVE_NODE_STATUSES)
        history = statement.where(~active).order_by(*_recent_order()).limit(limit).subquery()
        rows = session.execute(statement.where(active).union_all(select(history)))
    else:
        rows = session.execute(statement.order_by(*_recent_order()).limit(limit))
    return [TimelineTask.model_validate(row) for row in rows.mappings()]


def list_recent(
    session: Session, *, owner_id: int | None, since: datetime, limit: int
) -> list[tuple[NodeRun, WorkflowRun, str]]:
    """Load tracked node executions whose active interval overlaps the window starting at ``since``."""
    statement = (
        select(NodeRun, WorkflowRun, User.username)
        .options(load_only(*_TASK_COLUMNS), defer(WorkflowRun.workflow))
        .join(WorkflowRun, WorkflowRun.uid == NodeRun.run_uid)
        .join(User, User.id == WorkflowRun.owner_id)
        .where(*_recent_filters(owner_id, since))
        .order_by(*_recent_order())
        .limit(limit)
    )
    return [tuple(row) for row in session.execute(statement)]


def count_by_status(session: Session, run_uid: uuid.UUID, statuses: Collection[NodeRunStatus]) -> int:
    """Count nodes matching any supplied status."""
    return (
        session.scalar(select(func.count(NodeRun.uid)).where(NodeRun.run_uid == run_uid, NodeRun.status.in_(statuses)))
        or 0
    )


def _update_matching(session: Session, values: dict[str, Any], *filters: ColumnElement[bool]) -> int:
    statement = update(NodeRun).where(*filters).values(**values)
    if 'status' not in values:
        # Heartbeats do not affect any monitor view.
        return len(session.scalars(statement.returning(NodeRun.uid)).all())
    changed = session.execute(statement.returning(NodeRun.run_uid, NodeRun.uid)).tuples().all()
    if changed:
        record_changes(session, (), nodes=changed)
    return len(changed)


def update_if_status(
    session: Session, uids: Collection[uuid.UUID], statuses: Collection[NodeRunStatus], values: dict[str, Any]
) -> int:
    """Atomically update nodes still in an expected state and return affected count."""
    return _update_matching(session, values, NodeRun.uid.in_(uids), NodeRun.status.in_(statuses))


def update_for_runs_if_status(
    session: Session, run_uids: Collection[uuid.UUID], statuses: Collection[NodeRunStatus], values: dict[str, Any]
) -> int:
    """Atomically update nodes belonging to any of ``run_uids`` matching ``statuses``."""
    if not run_uids:
        return 0
    return _update_matching(session, values, NodeRun.run_uid.in_(run_uids), NodeRun.status.in_(statuses))


def list_running_uids_for_runs(session: Session, run_uids: Collection[uuid.UUID]) -> list[uuid.UUID]:
    """Return UIDs of currently running non-ForEach worker nodes across ``run_uids``."""
    if not run_uids:
        return []
    return list(
        session.scalars(
            select(NodeRun.uid).where(
                NodeRun.run_uid.in_(run_uids),
                NodeRun.status == NodeRunStatus.RUNNING,
                NodeRun.node_type != 'foreach',
            )
        )
    )


def update_by_status(session: Session, statuses: Collection[NodeRunStatus], values: dict[str, Any]) -> int:
    """Update every node in one of the supplied states and return affected count."""
    return _update_matching(session, values, NodeRun.status.in_(statuses))


def list_uids_by_status(
    session: Session, statuses: Collection[NodeRunStatus], *, node_type: str | None = None
) -> list[uuid.UUID]:
    """Load node identities in creation order, optionally restricted by type."""
    statement = select(NodeRun.uid).where(NodeRun.status.in_(statuses))
    if node_type is not None:
        statement = statement.where(NodeRun.node_type == node_type)
    return list(session.scalars(statement.order_by(NodeRun.create_time)))


def lock_ready_uids(session: Session, limit: int) -> list[uuid.UUID]:
    """Select a dispatcher batch, skipping nodes locked by other dispatchers."""
    return list(
        session.scalars(
            select(NodeRun.uid)
            .where(NodeRun.status == NodeRunStatus.READY, NodeRun.node_type != 'foreach')
            .order_by(NodeRun.create_time, NodeRun.uid)
            .limit(limit)
            .with_for_update(key_share=True, skip_locked=True)
        )
    )


def list_stale_uids(session: Session, cutoff: datetime) -> list[uuid.UUID]:
    """Find running worker nodes with expired heartbeats."""
    return list(
        session.scalars(
            select(NodeRun.uid).where(
                NodeRun.status == NodeRunStatus.RUNNING, NodeRun.node_type != 'foreach', NodeRun.heartbeat_at < cutoff
            )
        )
    )


class PropagationNode(NamedTuple):
    """Only state needed to classify bindings and compute effective fingerprints."""

    node: NodeRun
    guard: dict[str, list[str]] | None
    selected_case: str | None
    fingerprint: str


def propagation_nodes(session: Session, run_uid: uuid.UUID) -> list[PropagationNode]:
    """Load mutable statuses and scalar plan fields without hydrating code or artifacts."""
    plan = NodeRun.prepared_data
    statement = (
        select(
            NodeRun,
            plan['branch_guard'],
            type_coerce(NodeRun.tool_output, JSON)['control']['selected_case'].as_string(),
            func.coalesce(plan['effective_fingerprint'].as_string(), plan['fingerprint'].as_string()),
        )
        .options(load_only(NodeRun.uid, NodeRun.run_uid, NodeRun.node_type, NodeRun.position_index, NodeRun.status))
        .where(NodeRun.run_uid == run_uid)
        .order_by(NodeRun.position_index)
    )
    return [PropagationNode(*row) for row in session.execute(statement)]
