import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import orjson

from bioflow_ai.core.config import get_settings

TRAJECTORY_DIRECTORY = 'agent_trajectories'
SCHEMA_VERSION = 2
_PATH_SEGMENT_PATTERN = re.compile(r'[^A-Za-z0-9._-]+')

_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _lock_for(path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(path)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[path] = lock
        return lock


class TrajectoryStore(Protocol):
    """Storage interface for append-only agent trajectory events."""

    def append_event(self, root_agent: str, identity: str, event: Mapping[str, Any]) -> Path:
        """Persist one event line and return the target trajectory file path."""
        ...


@dataclass(frozen=True)
class TraceContext:
    """Active trace propagation context linking parent tool calls to child sub-agents."""

    root_agent: str
    root_identity: str
    trace_id: str
    parent_span_id: str | None = None
    store: TrajectoryStore | None = None
    enabled: bool = True


_ACTIVE_TRACE: ContextVar[TraceContext | None] = ContextVar('bioflow_active_trace', default=None)


def get_active_trace() -> TraceContext | None:
    """Return the active trace context for the current execution, if any."""
    return _ACTIVE_TRACE.get()


@contextmanager
def trace_scope(ctx: TraceContext) -> Iterator[TraceContext]:
    """Bind ``ctx`` as the active trace for the current synchronous or async scope."""
    token = _ACTIVE_TRACE.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_TRACE.reset(token)


def safe_path_segment(value: str) -> str:
    """Normalize an agent or run identifier into a safe single path segment."""
    normalized = _PATH_SEGMENT_PATTERN.sub('_', value).strip('._-')
    return normalized or 'unknown'


def get_trajectory_root() -> Path:
    """Return the configured persistent root for agent trajectories."""
    storage_root = Path(get_settings().persistent.storage.STORAGE_PATH).expanduser().resolve()
    return storage_root / TRAJECTORY_DIRECTORY


def is_trajectory_enabled() -> bool:
    """Return whether local agent trajectory persistence is enabled in settings."""
    return bool(get_settings().trace.ENABLED)


def trajectory_file_path(
    root_agent: str,
    identity: str,
    root_path: str | Path | None = None,
) -> Path:
    """Return the JSONL file path for one root agent trajectory."""
    root = Path(root_path).expanduser().resolve() if root_path is not None else get_trajectory_root()
    return root / safe_path_segment(root_agent) / f'{safe_path_segment(identity)}.jsonl'


class LocalEventStore:
    """Store one trajectory tree (root agent + nested sub-agents) as a single JSONL file."""

    def __init__(self, root_path: str | Path | None = None):
        self.root_path = Path(root_path).expanduser().resolve() if root_path is not None else get_trajectory_root()

    def append_event(self, root_agent: str, identity: str, event: Mapping[str, Any]) -> Path:
        """Append one JSONL event record safely under a per-file lock."""
        path = trajectory_file_path(root_agent, identity, self.root_path)
        event_record = {
            'schema_version': SCHEMA_VERSION,
            **event,
        }
        line = orjson.dumps(event_record, option=orjson.OPT_APPEND_NEWLINE)
        lock = _lock_for(path)
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('ab') as stream:
                stream.write(line)
                stream.flush()
        return path


def read_trajectory_file(path: Path, *, skip_invalid: bool = False) -> list[dict[str, Any]]:
    """Read all JSONL trajectory events from ``path`` in file order."""
    events: list[dict[str, Any]] = []
    with path.open('rb') as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                decoded = orjson.loads(stripped)
            except orjson.JSONDecodeError as error:
                if skip_invalid:
                    continue
                msg = f'Invalid JSON in {path} line {line_number}: {error}'
                raise ValueError(msg) from error
            if not isinstance(decoded, dict):
                if skip_invalid:
                    continue
                msg = f'Invalid trajectory event in {path} line {line_number}: expected a JSON object.'
                raise TypeError(msg)
            events.append(decoded)
    return events


def iter_trajectory_files(
    root_path: str | Path | None = None,
    *,
    root_agent: str | None = None,
    identity: str | None = None,
) -> Iterator[Path]:
    """Iterate trajectory JSONL files matching optional root agent and identity filters."""
    root = Path(root_path).expanduser().resolve() if root_path is not None else get_trajectory_root()
    if root_agent is not None and identity is not None:
        path = trajectory_file_path(root_agent, identity, root)
        if path.is_file():
            yield path
        return

    agent_pattern = safe_path_segment(root_agent) if root_agent is not None else '*'
    file_pattern = f'{safe_path_segment(identity)}.jsonl' if identity is not None else '*.jsonl'
    yield from sorted(root.glob(f'{agent_pattern}/{file_pattern}'))


def iter_trajectory_events(
    root_path: str | Path | None = None,
    *,
    root_agent: str | None = None,
    identity: str | None = None,
    agent_name: str | None = None,
    skip_invalid: bool = False,
) -> Iterator[dict[str, Any]]:
    """Iterate trajectory events across matching JSONL files."""
    for path in iter_trajectory_files(root_path, root_agent=root_agent, identity=identity):
        for event in read_trajectory_file(path, skip_invalid=skip_invalid):
            if agent_name is not None and event.get('agent') != agent_name:
                continue
            yield event


def delete_trajectory_run(
    root_agent: str,
    identity: str,
    root_path: str | Path | None = None,
) -> bool:
    """Delete one saved trajectory JSONL file and prune an empty agent directory."""
    path = trajectory_file_path(root_agent, identity, root_path)
    if not path.is_file():
        return False

    path.unlink()
    with suppress(OSError):
        path.parent.rmdir()
    return True


@dataclass
class _SpanHydrationState:
    model: Any = None
    system_message: Any = None
    tools: Any = None
    messages: list[Any] = field(default_factory=list)


def hydrate_trajectory_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Reconstruct full per-step ``model_call`` requests from delta-encoded v2 events."""
    span_states: dict[str, _SpanHydrationState] = {}
    hydrated: list[dict[str, Any]] = []

    for raw_event in events:
        event = dict(raw_event)
        event_type = event.get('event_type')
        if event_type == 'agent_start':
            span_states[str(event.get('span_id') or 'root')] = _SpanHydrationState()
            hydrated.append(event)
            continue
        if event_type != 'model_call':
            hydrated.append(event)
            continue

        span_id = str(event.get('span_id') or 'root')
        state = span_states.setdefault(span_id, _SpanHydrationState())
        payload = dict(event.get('payload') or {})
        request = dict(payload.get('request') or {})

        if 'model' in request:
            state.model = deepcopy(request['model'])
        elif state.model is not None:
            request['model'] = deepcopy(state.model)

        if 'system_message' in request:
            state.system_message = deepcopy(request['system_message'])
        elif state.system_message is not None:
            request['system_message'] = deepcopy(state.system_message)

        if 'tools' in request:
            state.tools = deepcopy(request['tools'])
        elif state.tools is not None:
            request['tools'] = deepcopy(state.tools)

        mode = request.get('messages_mode', 'snapshot')
        raw_messages = list(request.get('messages') or [])
        if mode == 'delta':
            base_count = int(request.get('messages_base_count') or 0)
            full_messages = [*deepcopy(state.messages[:base_count]), *deepcopy(raw_messages)]
        else:
            full_messages = deepcopy(raw_messages)

        state.messages = deepcopy(full_messages)
        request['messages'] = full_messages
        request['messages_mode'] = 'snapshot'
        request.pop('messages_base_count', None)
        request['messages_count'] = len(full_messages)

        payload['request'] = request
        event['payload'] = payload
        hydrated.append(event)

    return hydrated
