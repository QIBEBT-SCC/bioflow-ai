"""One Pub/Sub reader per API process, with coalesced, permission-scoped wakeups."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field
from uuid import UUID

from loguru import logger
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.infrastructure.database import engine
from bioflow_ai.infrastructure.workflow_events import CHANNEL, WorkflowChanges
from bioflow_ai.models import NodeRun, WorkflowRun

_MAX_PATCH_SIZE = 256


@dataclass
class _Routes:
    changes: WorkflowChanges
    owners: dict[int, set[UUID]] = field(default_factory=dict)
    parents: set[UUID] = field(default_factory=set)


def _routes(changes: WorkflowChanges) -> _Routes:
    """Resolve current owners and wake parent views when ForEach child counts change."""
    routes = _Routes(changes)
    with Session(engine) as session:
        ids = list(changes.runs)
        for start in range(0, len(ids), 5000):
            statement = (
                select(WorkflowRun.uid, WorkflowRun.owner_id, NodeRun.run_uid)
                .outerjoin(NodeRun, NodeRun.uid == WorkflowRun.parent_node_uid)
                .where(WorkflowRun.uid.in_(ids[start : start + 5000]))
            )
            for uid, owner, parent in session.execute(statement):
                routes.owners.setdefault(owner, set()).add(uid)
                if parent is not None:
                    routes.parents.add(parent)
    return routes


@dataclass
class _Listener:
    owner: int | None
    run: UUID | None
    node: UUID | None
    pending: WorkflowChanges | None = None

    def enqueue(self, routes: _Routes) -> bool:
        """Accumulate only visible IDs, falling back to a snapshot on overflow."""
        batch = routes.changes
        if self.run is not None:
            if self.run in routes.parents and self.node is None:
                return True
            if self.run not in batch.runs:
                return False
            return (
                self.node is None
                or self.run in batch.reset
                or bool(batch.deleted_owners)
                or self.node in batch.nodes.get(self.run, set())
            )
        if batch.deleted_owners and (self.owner is None or self.owner in batch.deleted_owners):
            self.pending = None
            return True
        visible = batch.runs if self.owner is None else routes.owners.get(self.owner, set())
        if not visible:
            return False
        if self.pending is None:
            return True
        self.pending.runs.update(visible)
        self.pending.status_changes.update(batch.status_changes.intersection(visible))
        if len(self.pending.runs) > _MAX_PATCH_SIZE or batch.reset.intersection(visible):
            self.pending = None
            return True
        for uid in visible:
            self.pending.nodes.setdefault(uid, set()).update(batch.nodes.get(uid, ()))
        if sum(map(len, self.pending.nodes.values())) > _MAX_PATCH_SIZE:
            self.pending = None
        return True


class WorkflowEvents:
    """Use level-triggered events so a slow client never accumulates a backlog."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis
        self._listeners: dict[asyncio.Event, _Listener] = {}
        self._reader: asyncio.Task[None] | None = None
        self._online = False

    def start(self) -> None:
        """Start the shared Redis subscription."""
        self._reader = asyncio.create_task(self._listen(), name='workflow-events')

    async def close(self) -> None:
        """Release the dedicated Redis subscription before closing the shared client."""
        if self._reader:
            self._reader.cancel()
            with suppress(asyncio.CancelledError):
                await self._reader

    def _wake(self, routes: _Routes | None = None) -> None:
        for signal, listener in self._listeners.items():
            if routes is None:
                listener.pending = None
                signal.set()
            elif listener.enqueue(routes):
                signal.set()

    async def _listen(self) -> None:
        while True:
            try:
                async with self._redis.pubsub() as sub:
                    await sub.subscribe(CHANNEL)
                    while True:
                        message = await sub.get_message(timeout=None)
                        if not message:
                            continue
                        if message['type'] == 'subscribe':
                            self._online = True
                            self._wake()
                            continue
                        if not self._listeners or message['type'] != 'message':
                            continue
                        changes = WorkflowChanges.model_validate_json(message['data'])
                        await asyncio.sleep(0.2)
                        for _ in range(500):
                            extra = await sub.get_message(timeout=0)
                            if not extra:
                                break
                            if extra['type'] == 'message':
                                changes.merge(WorkflowChanges.model_validate_json(extra['data']))
                            else:
                                self._wake()
                        self._wake(await asyncio.to_thread(_routes, changes))
            except Exception:
                self._online = False
                self._wake()
                logger.exception('Workflow subscription interrupted, retrying in 3 seconds.')
                await asyncio.sleep(3)

    async def watch(
        self, *, owner: int | None = None, run: UUID | None = None, node: UUID | None = None
    ) -> AsyncIterator[bool | WorkflowChanges]:
        """Yield True for snapshots, False for heartbeats or a scoped monitor patch."""
        signal = asyncio.Event()
        listener = _Listener(owner, run, node)
        self._listeners[signal] = listener
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        try:
            while True:
                signal.clear()
                pending = listener.pending
                listener.pending = WorkflowChanges()
                if pending is None or loop.time() >= deadline or not self._online:
                    deadline = loop.time() + 60
                    yield True
                else:
                    yield pending if run is None else True
                while True:
                    timeout = min(15, max(0, deadline - loop.time())) if self._online else 3
                    try:
                        await asyncio.wait_for(signal.wait(), timeout=timeout)
                        await asyncio.sleep(0.5)
                        break
                    except TimeoutError:
                        if not self._online or loop.time() >= deadline:
                            break
                        yield False
        finally:
            self._listeners.pop(signal, None)
