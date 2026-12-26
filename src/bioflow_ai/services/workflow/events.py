"""One Pub/Sub reader per API process, with coalesced, permission-scoped wakeups."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from uuid import UUID

from loguru import logger
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.infrastructure.database import engine
from bioflow_ai.infrastructure.workflow_events import CHANNEL, WorkflowChanges
from bioflow_ai.models import NodeRun, WorkflowRun


def _routes(changes: WorkflowChanges) -> tuple[set[int], set[UUID]]:
    """Resolve current owners and wake parent views when ForEach child counts change."""
    owners = changes.deleted_owners.copy()
    runs = changes.runs.copy()
    with Session(engine) as session:
        ids = list(changes.runs)
        for start in range(0, len(ids), 5000):
            statement = (
                select(WorkflowRun.owner_id, NodeRun.run_uid)
                .outerjoin(NodeRun, NodeRun.uid == WorkflowRun.parent_node_uid)
                .where(WorkflowRun.uid.in_(ids[start : start + 5000]))
            )
            for owner, parent in session.execute(statement):
                owners.add(owner)
                if parent is not None:
                    runs.add(parent)
    return owners, runs


class WorkflowEvents:
    """Use level-triggered events so a slow client never accumulates a backlog."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis
        self._listeners: dict[asyncio.Event, tuple[int | None, UUID | None]] = {}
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

    def _wake(self, routes: tuple[set[int], set[UUID]] | None = None) -> None:
        for signal, (owner, run) in self._listeners.items():
            if routes is None or (run in routes[1] if run is not None else owner is None or owner in routes[0]):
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

    async def watch(self, *, owner: int | None = None, run: UUID | None = None) -> AsyncIterator[bool]:
        """Yield immediate and periodic snapshots, event notifications, or idle heartbeats."""
        signal = asyncio.Event()
        self._listeners[signal] = (owner, run)
        try:
            while True:
                signal.clear()
                yield True
                # Recover a missed publish within one minute. Poll faster during Redis outages.
                for _ in range(4):
                    try:
                        await asyncio.wait_for(signal.wait(), timeout=15 if self._online else 3)
                        await asyncio.sleep(0.5)
                        break
                    except TimeoutError:
                        if not self._online:
                            break
                        yield False
        finally:
            self._listeners.pop(signal, None)
