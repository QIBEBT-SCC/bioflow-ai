"""Collect workflow changes per SQLAlchemy transaction and publish committed invalidations."""

from collections.abc import Iterable
from functools import lru_cache
from uuid import UUID

from loguru import logger
from pydantic import BaseModel, Field
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from sqlalchemy import event, inspect
from sqlalchemy.orm import Session, SessionTransaction

from bioflow_ai.core.config import get_settings
from bioflow_ai.models import NodeRun, Project, WorkflowRun

CHANNEL = 'bioflow:workflow-changes:v1'
_PENDING = 'workflow_changes'


class WorkflowChanges(BaseModel):
    """Internal routing keys only. Deleted rows cannot be looked up after commit."""

    runs: set[UUID] = Field(default_factory=set)
    nodes: dict[UUID, set[UUID]] = Field(default_factory=dict)
    status_changes: set[UUID] = Field(default_factory=set)
    reset: set[UUID] = Field(default_factory=set)
    deleted_owners: set[int] = Field(default_factory=set)

    def merge(self, other: 'WorkflowChanges') -> None:
        """Combine changes within a savepoint or notification batch."""
        self.runs.update(other.runs)
        self.reset.update(other.reset)
        self.status_changes.update(other.status_changes)
        for uid, nodes in other.nodes.items():
            self.nodes.setdefault(uid, set()).update(nodes)
        self.deleted_owners.update(other.deleted_owners)


@lru_cache(maxsize=1)
def _publisher() -> Redis:
    return Redis.from_url(
        get_settings().persistent.cache.NOTIFICATION_CACHE.unicode_string(),
        socket_connect_timeout=0.25,
        socket_timeout=0.25,
        retry=Retry(NoBackoff(), 0),
    )


def record_changes(
    session: Session,
    runs: Iterable[UUID],
    deleted_owners: Iterable[int] = (),
    *,
    nodes: Iterable[tuple[UUID, UUID]] = (),
    reset: Iterable[UUID] = (),
    status_changes: Iterable[UUID] = (),
) -> None:
    """Also called by bulk DML paths that bypass ORM flush events."""
    transaction = session.get_nested_transaction() or session.get_transaction()
    if transaction is None:
        return
    pending = session.info.setdefault(_PENDING, {}).setdefault(transaction, WorkflowChanges())
    pending.runs.update(runs)
    pending.reset.update(reset)
    pending.status_changes.update(status_changes)
    for run_uid, node_uid in nodes:
        pending.runs.add(run_uid)
        pending.nodes.setdefault(run_uid, set()).add(node_uid)
    pending.deleted_owners.update(deleted_owners)


@event.listens_for(Session, 'after_flush')
def _collect(session: Session, _context: object) -> None:
    runs: set[UUID] = set()
    deleted: set[int] = set()
    nodes: list[tuple[UUID, UUID]] = []
    reset: set[UUID] = set()
    status_changes: set[UUID] = set()
    dirty, new, removed = session.dirty, session.new, session.deleted
    for row in new | dirty | removed:
        if isinstance(row, WorkflowRun):
            runs.add(row.uid)
            if row.parent_node_uid is None and inspect(row).attrs.status.history.has_changes():
                status_changes.add(row.uid)
            if (row in new and row.parent_node_uid is None) or (
                row not in new and inspect(row).attrs.generation.history.has_changes()
            ):
                reset.add(row.uid)
            if row in removed:
                deleted.add(row.owner_id)
        elif isinstance(row, NodeRun):
            if row in dirty and not any(
                attr.history.has_changes() for attr in inspect(row).attrs if attr.key != 'heartbeat_at'
            ):
                continue
            nodes.append((row.run_uid, row.uid))
            if row in removed:
                reset.add(row.run_uid)
        elif isinstance(row, Project) and row in removed:
            deleted.add(row.owner_id)
    if runs or nodes or deleted:
        record_changes(session, runs, deleted, nodes=nodes, reset=reset, status_changes=status_changes)


@event.listens_for(Session, 'after_commit')
def _publish(session: Session) -> None:
    transaction = session.get_nested_transaction() or session.get_transaction()
    changes = session.info.get(_PENDING, {}).pop(transaction, None)
    if not changes or not (changes.runs or changes.deleted_owners):
        return
    if transaction is not None and transaction.nested:
        session.info[_PENDING].setdefault(transaction.parent, WorkflowChanges()).merge(changes)
        return
    try:
        _publisher().publish(CHANNEL, changes.model_dump_json())
    except Exception:
        # Committed work must never be retried because of a missed hint.
        logger.warning('Workflow event publish failed. Streams will reconcile on their next snapshot.')


@event.listens_for(Session, 'after_transaction_end')
def _discard(session: Session, transaction: SessionTransaction) -> None:
    session.info.get(_PENDING, {}).pop(transaction, None)
