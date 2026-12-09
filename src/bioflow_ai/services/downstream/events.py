"""Per-workflow mutex locking and Redis Stream SSE event bus for downstream workflows."""

import asyncio
import contextlib
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Generator
from typing import Any

import orjson
from loguru import logger
from redis.asyncio import Redis as AsyncRedis
from redis.exceptions import LockError, RedisError

from bioflow_ai.infrastructure.redis.client import sync_monitor_redis_client
from bioflow_ai.utils.system import utc_now

_EVENT_STREAM_TTL_SECONDS = 3600
_EVENT_STREAM_MAXLEN = 500
_LOCK_TIMEOUT_SECONDS = 120
_LOCK_RENEW_INTERVAL_SECONDS = 40.0
_SSE_HEARTBEAT_SECONDS = 15.0
_SSE_BLOCK_MS = 3000

_LOCAL_FALLBACK_LOCK_GUARD = threading.Lock()
_LOCAL_FALLBACK_LOCKS: dict[uuid.UUID, threading.RLock] = {}


def downstream_lock_key(workflow_uid: uuid.UUID) -> str:
    """Return the Redis mutex key for a downstream workflow."""
    return f'bioflow:downstream:lock:{workflow_uid}'


def downstream_event_stream_key(workflow_uid: uuid.UUID) -> str:
    """Return the Redis Stream key for live downstream workflow events."""
    return f'bioflow:downstream:events:{workflow_uid}'


def is_workflow_locked(workflow_uid: uuid.UUID) -> bool:
    """Check whether another execution or mutation currently holds the workflow lock."""
    try:
        return bool(sync_monitor_redis_client.exists(downstream_lock_key(workflow_uid)))
    except RedisError:
        return False


def _local_lock(workflow_uid: uuid.UUID) -> threading.RLock:
    with _LOCAL_FALLBACK_LOCK_GUARD:
        lock = _LOCAL_FALLBACK_LOCKS.get(workflow_uid)
        if lock is None:
            lock = threading.RLock()
            _LOCAL_FALLBACK_LOCKS[workflow_uid] = lock
        return lock


def _renew_lock_until_stopped(lock: Any, workflow_uid: uuid.UUID, stop_event: threading.Event) -> None:
    while not stop_event.wait(_LOCK_RENEW_INTERVAL_SECONDS):
        try:
            if not lock.extend(_LOCK_TIMEOUT_SECONDS, replace_ttl=True):
                logger.warning('Lost Redis mutex lock for downstream workflow {}', workflow_uid)
                return
        except Exception:
            logger.exception('Failed to renew Redis mutex lock for downstream workflow {}', workflow_uid)
            return


@contextlib.contextmanager
def workflow_mutex(workflow_uid: uuid.UUID, *, blocking: bool = True) -> Generator[None]:
    """Serialize workspace mutations and executions for a single ``workflow_uid``."""
    try:
        lock = sync_monitor_redis_client.lock(
            downstream_lock_key(workflow_uid),
            timeout=_LOCK_TIMEOUT_SECONDS,
            thread_local=False,
        )
        acquired = lock.acquire(blocking=blocking)
    except RedisError as error:
        logger.warning(
            'Redis lock unavailable for downstream workflow {}, falling back to local lock: {}', workflow_uid, error
        )
        local = _local_lock(workflow_uid)
        if not local.acquire(blocking=blocking):
            msg = f'Downstream workflow {workflow_uid} is currently busy.'
            raise RuntimeError(msg) from error
        try:
            yield
        finally:
            local.release()
        return

    if not acquired:
        msg = f'Downstream workflow {workflow_uid} is currently busy.'
        raise RuntimeError(msg)

    stop_event = threading.Event()
    renewer = threading.Thread(
        target=_renew_lock_until_stopped,
        args=(lock, workflow_uid, stop_event),
        name=f'ds-lock-renew-{workflow_uid}',
        daemon=True,
    )
    renewer.start()
    try:
        yield
    finally:
        stop_event.set()
        renewer.join(timeout=1.0)
        with contextlib.suppress(LockError, RedisError):
            lock.release()


def publish_downstream_event(
    workflow_uid: uuid.UUID,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Publish a best-effort live event to the workflow's Redis Stream."""
    stream_key = downstream_event_stream_key(workflow_uid)
    body = {
        'event': event_type,
        'timestamp': utc_now().isoformat(),
        **payload,
    }
    try:
        sync_monitor_redis_client.xadd(
            stream_key,
            {'event': event_type, 'payload': orjson.dumps(body).decode()},
            maxlen=_EVENT_STREAM_MAXLEN,
            approximate=True,
        )
        sync_monitor_redis_client.expire(stream_key, _EVENT_STREAM_TTL_SECONDS)
    except RedisError as error:
        logger.debug('Skipped downstream event publish ({}): {}', event_type, error)


def publish_workspace_changed(workflow_uid: uuid.UUID, revision: str, *, reason: str = 'updated') -> None:
    """Emit a ``workspace_changed`` SSE event carrying the latest ``revision``."""
    publish_downstream_event(
        workflow_uid,
        'workspace_changed',
        {'workflow_uid': str(workflow_uid), 'revision': revision, 'reason': reason},
    )


async def iter_downstream_events(
    redis: AsyncRedis,
    workflow_uid: uuid.UUID,
    *,
    is_disconnected: Any,
    last_id: str = '$',
) -> AsyncGenerator[str]:
    """Yield SSE-formatted frames for a workflow's Redis Stream with periodic heartbeats."""
    stream_key = downstream_event_stream_key(workflow_uid)
    cursor = last_id
    last_heartbeat = time.monotonic()

    while not await is_disconnected():
        try:
            entries = await redis.xread({stream_key: cursor}, count=50, block=_SSE_BLOCK_MS)
        except asyncio.CancelledError:
            raise
        except RedisError:
            entries = []
            await asyncio.sleep(1.0)

        if entries:
            for _, messages in entries:
                for msg_id, fields in messages:
                    cursor = msg_id
                    event_name = fields.get('event', 'message')
                    raw_payload = fields.get('payload', '{}')
                    yield f'id: {msg_id}\nevent: {event_name}\ndata: {raw_payload}\n\n'
            last_heartbeat = time.monotonic()
            continue

        if time.monotonic() - last_heartbeat >= _SSE_HEARTBEAT_SECONDS:
            yield ': heartbeat\n\n'
            last_heartbeat = time.monotonic()
