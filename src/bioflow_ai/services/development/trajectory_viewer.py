"""Inspect and render saved agent trajectory runs into self-contained HTML reports."""

import hashlib
import os
import re
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

import orjson
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt
from markupsafe import Markup
from pydantic import BaseModel, ConfigDict

from bioflow_ai.core.config import get_settings
from bioflow_ai.utils.observability.trajectories import _safe_component

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from bioflow_ai.models.agent import AgentRun

REPORT_DIRECTORY = 'agent_trajectory_reports'
_TEMPLATE_NAME = 'trajectory_report.html'
_SLUG_PATTERN = re.compile(r'[^A-Za-z0-9._-]+')
_AMBIGUOUS_PREVIEW_LIMIT = 10
_DATA_URI_PREFIX = 'data:'
_TOOL_MESSAGE_TEXT_THRESHOLD = 4000
_TOOL_MESSAGE_LINE_THRESHOLD = 60
_PREVIEW_CHAR_THRESHOLD = 120
_SHORT_ID_LENGTH = 12
_MIN_UUID_TAIL_LENGTH = 8
_MS_PER_SECOND = 1000
_SECONDS_PER_MINUTE = 60

_DB_TO_ARCHIVE_AGENTS: dict[str, tuple[str, ...]] = {
    'workflow-builder': ('workflow_builder',),
    'workflow-fixer': ('workflow_fixer',),
    'tool-generator': ('tool_generator', 'test_run'),
}
TRACKED_DB_AGENTS: tuple[str, ...] = tuple(_DB_TO_ARCHIVE_AGENTS.keys())
_AGENT_FILTER_ALIASES: dict[str, tuple[str | None, str | None]] = {
    'workflow-builder': ('workflow-builder', 'workflow_builder'),
    'workflow_builder': ('workflow-builder', 'workflow_builder'),
    'workflow-fixer': ('workflow-fixer', 'workflow_fixer'),
    'workflow_fixer': ('workflow-fixer', 'workflow_fixer'),
    'tool-generator': ('tool-generator', None),
    'tool_generator': ('tool-generator', 'tool_generator'),
    'test-run': ('tool-generator', 'test_run'),
    'test_run': ('tool-generator', 'test_run'),
}

_MARKDOWN = MarkdownIt('commonmark', {'html': False, 'breaks': True}).enable(['table', 'strikethrough'])


class TrajectoryNotFoundError(FileNotFoundError):
    """Raised when no matching run record or saved trajectory archive exists."""


class RecentAgentRun(BaseModel):
    """Database summary and O(1) archive availability for one recent agent run."""

    model_config = ConfigDict(frozen=True)

    agent_name: str
    short_id: str
    checkpoint_thread_id: str
    status: str
    project_id: int | None
    updated_at: str | None
    available_archives: tuple[str, ...]


class TrajectoryRunSummary(BaseModel):
    """Metadata summary for one locally recorded agent trajectory run."""

    model_config = ConfigDict(frozen=True)

    agent: str
    run_id: str
    identity: str
    thread_id: str | None
    user_id: int | None
    run_dir: Path
    event_count: int
    started_at: str | None
    ended_at: str | None
    last_recorded_at_ns: int
    status: str


class TrajectoryRenderResult(BaseModel):
    """Outcome of rendering one trajectory run into an HTML report."""

    model_config = ConfigDict(frozen=True)

    output: Path
    run: TrajectoryRunSummary
    event_count: int
    model_call_count: int
    tool_call_count: int
    error_count: int
    total_tokens: int | None


@dataclass(frozen=True)
class _KeyValueItem:
    key: str
    value: str
    is_multiline: bool = False


@dataclass(frozen=True)
class _ToolCallView:
    call_id: str | None
    name: str
    is_invalid: bool
    error: str | None
    args_items: list[_KeyValueItem]
    args_json: str
    linked_tool_step: int | None = None
    linked_tool_status: str | None = None
    linked_tool_duration: str | None = None


@dataclass(frozen=True)
class _ReasoningBlockView:
    label: str
    summary_text: str | None
    content_text: str | None
    encrypted_length: int | None = None


@dataclass(frozen=True)
class _ContentBlockView:
    kind: str
    text_raw: str | None = None
    text_html: Markup | None = None
    reasoning: _ReasoningBlockView | None = None
    extra_json: str | None = None


@dataclass(frozen=True)
class _MessageView:
    role: str
    role_label: str
    name: str | None
    message_id: str | None
    blocks: list[_ContentBlockView]
    tool_calls: list[_ToolCallView]
    invalid_tool_calls: list[_ToolCallView]
    usage_summary: str | None = None
    metadata_json: str | None = None


@dataclass(frozen=True)
class _ToolResponseView:
    kind_label: str
    tool_name: str | None
    tool_call_id: str | None
    status: str | None
    content_raw: str
    content_pretty_json: str | None
    content_blocks: list[_ContentBlockView] = field(default_factory=list)
    line_count: int = 0
    char_count: int = 0
    is_long: bool = False
    artifact_json: str | None = None


@dataclass(frozen=True)
class _CommandView:
    messages: list[_ToolResponseView]
    state_updates: list[_KeyValueItem]
    goto: str | None = None
    resume: str | None = None
    graph: str | None = None


@dataclass(frozen=True)
class _ToolSchemaView:
    name: str
    description: str
    schema_json: str | None


@dataclass(frozen=True)
class _StepView:
    index: int
    event_id: str
    event_type: str
    badge_label: str
    title: str
    subtitle: str | None
    started_at: str | None
    ended_at: str | None
    duration_ms: float | None
    duration_display: str | None
    has_error: bool
    error_type: str | None
    error_message: str | None
    tool_name: str | None = None
    model_name: str | None = None
    token_pills: list[str] = field(default_factory=list)
    linked_model_step: int | None = None
    linked_tool_steps: list[int] = field(default_factory=list)
    context_message_count: int | None = None
    context_compacted: bool = False
    compacted_from_count: int | None = None
    system_prompt_changed: bool = False
    system_prompt_text: str | None = None
    tools_changed: bool = False
    tools_changed_summary: str | None = None
    new_input_messages: list[_MessageView] = field(default_factory=list)
    response_messages: list[_MessageView] = field(default_factory=list)
    structured_response_json: str | None = None
    model_command: _CommandView | None = None
    model_settings_json: str | None = None
    tool_call_args_items: list[_KeyValueItem] = field(default_factory=list)
    tool_call_args_json: str | None = None
    tool_response_view: _ToolResponseView | None = None
    tool_command_view: _CommandView | None = None
    tool_raw_response_json: str | None = None
    lifecycle_context_json: str | None = None
    lifecycle_messages: list[_MessageView] = field(default_factory=list)
    state_json: str | None = None
    state_unchanged_since_step: int | None = None
    raw_event_json: str = ''
    raw_event_summarized: bool = False


@dataclass(frozen=True)
class _ToolCountView:
    name: str
    count: int
    error_count: int


@dataclass(frozen=True)
class _TokenTotalsView:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    reasoning_tokens: int
    total_tokens: int
    max_input_tokens: int | None
    metered_calls: int
    unmetered_calls: int


def default_trajectory_report_path(agent_name: str, run_id: str) -> Path:
    """Return the default persistent HTML destination path for one trajectory run."""
    storage_root = Path(get_settings().persistent.storage.STORAGE_PATH).expanduser().resolve()
    slug = _SLUG_PATTERN.sub('_', run_id).strip('._-') or _SLUG_PATTERN.sub('_', agent_name).strip('._-') or 'run'
    return storage_root / REPORT_DIRECTORY / f'{slug}.html'


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _pretty_json(value: Any) -> str:
    return orjson.dumps(value, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS | orjson.OPT_SORT_KEYS).decode()


def _hash_value(value: Any) -> str:
    return hashlib.sha256(orjson.dumps(value, option=orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS)).hexdigest()


def _format_duration(duration_ms: float | None) -> str | None:
    if duration_ms is None:
        return None
    if duration_ms < _MS_PER_SECOND:
        return f'{duration_ms:.0f} ms'
    seconds = duration_ms / float(_MS_PER_SECOND)
    if seconds < _SECONDS_PER_MINUTE:
        return f'{seconds:.2f} s'
    minutes = int(seconds // _SECONDS_PER_MINUTE)
    rem_seconds = seconds % _SECONDS_PER_MINUTE
    return f'{minutes}m {rem_seconds:.1f}s'


def _parse_iso_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _identity_from_run_id(agent: str, run_id: str) -> str:
    prefix = f'{agent}:'
    if run_id.startswith(prefix):
        return run_id[len(prefix) :]
    return run_id


def _load_event_file(path: Path) -> dict[str, Any]:
    try:
        data = orjson.loads(path.read_bytes())
    except orjson.JSONDecodeError as error:
        msg = f'Invalid JSON in trajectory event file {path}: {error}'
        raise ValueError(msg) from error
    if not isinstance(data, dict):
        msg = f'Invalid trajectory event in {path}: top-level JSON value must be an object.'
        raise TypeError(msg)
    return data


def _event_files_in_dir(run_dir: Path) -> list[Path]:
    events_subdir = run_dir / 'events'
    if events_subdir.is_dir():
        return sorted(events_subdir.glob('*.json'))
    return sorted(run_dir.glob('*.json'))


def _summarize_run_dir(run_dir: Path) -> TrajectoryRunSummary | None:
    event_files = _event_files_in_dir(run_dir)
    if not event_files:
        return None

    first_event = _load_event_file(event_files[0])
    last_event = first_event if len(event_files) == 1 else _load_event_file(event_files[-1])

    agent = str(first_event.get('agent') or last_event.get('agent') or 'unknown')
    run_id = str(first_event.get('run_id') or last_event.get('run_id') or run_dir.name)
    thread_id_raw = first_event.get('thread_id') or last_event.get('thread_id')
    thread_id = str(thread_id_raw) if thread_id_raw is not None else None
    user_id_raw = first_event.get('user_id') if first_event.get('user_id') is not None else last_event.get('user_id')
    user_id = int(user_id_raw) if isinstance(user_id_raw, int) and not isinstance(user_id_raw, bool) else None

    started_at = first_event.get('started_at') or first_event.get('recorded_at')
    ended_at = last_event.get('ended_at') or last_event.get('recorded_at')
    last_ns = int(last_event.get('recorded_at_ns') or 0)

    if last_event.get('event_type') == 'agent_end':
        status = 'completed'
    elif last_event.get('error') is not None:
        status = 'failed'
    else:
        status = 'incomplete'

    return TrajectoryRunSummary(
        agent=agent,
        run_id=run_id,
        identity=_identity_from_run_id(agent, run_id),
        thread_id=thread_id,
        user_id=user_id,
        run_dir=run_dir.resolve(),
        event_count=len(event_files),
        started_at=str(started_at) if started_at is not None else None,
        ended_at=str(ended_at) if ended_at is not None else None,
        last_recorded_at_ns=last_ns,
        status=status,
    )


def short_run_id(thread_id: str) -> str:
    """Return a copy-friendly short suffix (UUIDv7 random tail) for one checkpoint thread ID."""
    if '-' in thread_id:
        tail = thread_id.rsplit('-', 1)[-1]
        if len(tail) >= _MIN_UUID_TAIL_LENGTH:
            return tail
    if len(thread_id) > _SHORT_ID_LENGTH:
        return thread_id[-_SHORT_ID_LENGTH:]
    return thread_id


def _normalize_agent_filter(agent_name: str | None) -> tuple[str | None, str | None]:
    if agent_name is None:
        return None, None
    cleaned = agent_name.strip()
    if not cleaned:
        return None, None
    if cleaned in _AGENT_FILTER_ALIASES:
        return _AGENT_FILTER_ALIASES[cleaned]
    return cleaned, cleaned.replace('-', '_')


def _trajectory_run_dir(trajectory_root: Path, archive_agent: str, identity: str) -> Path:
    run_id = f'{archive_agent}:{identity}'
    return trajectory_root / f'agent={_safe_component(archive_agent)}' / f'run={_safe_component(run_id)}'


def _has_trajectory_events(run_dir: Path) -> bool:
    events_dir = run_dir / 'events'
    target = events_dir if events_dir.is_dir() else run_dir
    if not target.is_dir():
        return False
    with os.scandir(target) as entries:
        return any(entry.name.endswith('.json') and entry.is_file() for entry in entries)


def _candidate_archive_agents(db_agent_name: str, archive_agent_filter: str | None) -> tuple[str, ...]:
    if archive_agent_filter is not None:
        return (archive_agent_filter,)
    return _DB_TO_ARCHIVE_AGENTS.get(db_agent_name, (db_agent_name.replace('-', '_'),))


def _available_archives_for_run(
    trajectory_root: Path,
    db_agent_name: str,
    thread_id: str,
    *,
    archive_agent_filter: str | None = None,
) -> tuple[str, ...]:
    if not trajectory_root.is_dir():
        return ()
    return tuple(
        archive_agent
        for archive_agent in _candidate_archive_agents(db_agent_name, archive_agent_filter)
        if _has_trajectory_events(_trajectory_run_dir(trajectory_root, archive_agent, thread_id))
    )


def list_recent_agent_runs(
    trajectory_root: Path,
    *,
    agents: Sequence[str] = (),
    limit_per_agent: int = 3,
    session: 'Session | None' = None,
) -> list[RecentAgentRun]:
    """Return the most recent database runs per tracked agent without scanning disk directories."""
    if limit_per_agent < 1:
        msg = 'limit_per_agent must be at least 1.'
        raise ValueError(msg)

    root = trajectory_root.expanduser().resolve()
    targets: list[tuple[str, str | None]] = []
    seen_targets: set[tuple[str, str | None]] = set()
    if not agents:
        targets = [(name, None) for name in TRACKED_DB_AGENTS]
    else:
        for raw_agent in agents:
            db_name, archive_filter = _normalize_agent_filter(raw_agent)
            if db_name is None:
                continue
            target = (db_name, archive_filter)
            if target not in seen_targets:
                seen_targets.add(target)
                targets.append(target)
        if not targets:
            targets = [(name, None) for name in TRACKED_DB_AGENTS]

    def _collect(db_session: 'Session') -> list[RecentAgentRun]:
        from sqlalchemy import select

        from bioflow_ai.models.agent import AgentRun

        results: list[RecentAgentRun] = []
        for db_agent_name, archive_filter in targets:
            rows = db_session.scalars(
                select(AgentRun)
                .where(AgentRun.agent_name == db_agent_name)
                .order_by(AgentRun.update_time.desc(), AgentRun.create_time.desc(), AgentRun.uid.desc())
                .limit(limit_per_agent)
            ).all()
            for row in rows:
                updated = row.update_time or row.end_time or row.start_time or row.create_time
                results.append(
                    RecentAgentRun(
                        agent_name=row.agent_name,
                        short_id=short_run_id(row.checkpoint_thread_id),
                        checkpoint_thread_id=row.checkpoint_thread_id,
                        status=row.status,
                        project_id=row.project_id,
                        updated_at=updated.isoformat() if updated is not None else None,
                        available_archives=_available_archives_for_run(
                            root,
                            row.agent_name,
                            row.checkpoint_thread_id,
                            archive_agent_filter=archive_filter,
                        ),
                    )
                )
        return results

    if session is not None:
        return _collect(session)

    from sqlalchemy.orm import Session as SqlAlchemySession

    from bioflow_ai.infrastructure.database import engine

    with SqlAlchemySession(engine) as db_session:
        return _collect(db_session)


def _resolve_from_archive_candidates(
    trajectory_root: Path,
    archive_agents: tuple[str, ...],
    identity: str,
    *,
    label: str,
) -> TrajectoryRunSummary:
    candidates: list[tuple[str, Path, TrajectoryRunSummary]] = []
    expected_paths: list[Path] = []
    for archive_agent in archive_agents:
        run_dir = _trajectory_run_dir(trajectory_root, archive_agent, identity)
        expected_paths.append(run_dir)
        if run_dir.is_dir():
            summary = _summarize_run_dir(run_dir)
            if summary is not None:
                candidates.append((archive_agent, run_dir, summary))

    if len(candidates) == 1:
        return candidates[0][2]
    if len(candidates) > 1:
        matched_agents = ', '.join(item[0] for item in candidates)
        msg = (
            f'Multiple trajectory archives exist for {label} ({matched_agents}). '
            'Specify --agent to select one (for example --agent tool_generator or --agent test_run).'
        )
        raise ValueError(msg)

    paths_text = ', '.join(str(path) for path in expected_paths)
    msg = f'No saved trajectory events found for {label} at expected path(s): {paths_text}'
    raise TrajectoryNotFoundError(msg)


def _query_agent_runs(
    db_session: 'Session',
    run_ref: str,
    *,
    db_agent_name: str | None,
) -> 'AgentRun':
    from sqlalchemy import or_, select

    from bioflow_ai.models.agent import AgentRun

    base_stmt = select(AgentRun)
    if db_agent_name is not None:
        base_stmt = base_stmt.where(AgentRun.agent_name == db_agent_name)

    exact_rows = list(db_session.scalars(base_stmt.where(AgentRun.checkpoint_thread_id == run_ref).limit(2)).all())
    if len(exact_rows) == 1:
        return exact_rows[0]

    matching_rows = list(
        db_session.scalars(
            base_stmt.where(
                or_(
                    AgentRun.checkpoint_thread_id.startswith(run_ref, autoescape=True),
                    AgentRun.checkpoint_thread_id.endswith(run_ref, autoescape=True),
                )
            )
            .order_by(AgentRun.update_time.desc(), AgentRun.create_time.desc())
            .limit(_AMBIGUOUS_PREVIEW_LIMIT + 1)
        ).all()
    )
    if not matching_rows:
        suffix = f' for agent "{db_agent_name}"' if db_agent_name else ''
        msg = f'No agent_runs record found in database matching "{run_ref}"{suffix}.'
        raise TrajectoryNotFoundError(msg)
    if len(matching_rows) == 1:
        return matching_rows[0]

    preview = ', '.join(
        f'{row.agent_name}:{row.checkpoint_thread_id}' for row in matching_rows[:_AMBIGUOUS_PREVIEW_LIMIT]
    )
    suffix = ' ...' if len(matching_rows) > _AMBIGUOUS_PREVIEW_LIMIT else ''
    msg = (
        f'Ambiguous run reference "{run_ref}" matches multiple database runs: {preview}{suffix}. '
        'Provide a longer ID or specify --agent.'
    )
    raise ValueError(msg)


def _lookup_agent_run_in_db(
    run_ref: str,
    *,
    db_agent_name: str | None,
    session: 'Session | None' = None,
) -> 'AgentRun':
    if session is not None:
        return _query_agent_runs(session, run_ref, db_agent_name=db_agent_name)

    from sqlalchemy.orm import Session as SqlAlchemySession

    from bioflow_ai.infrastructure.database import engine

    with SqlAlchemySession(engine) as db_session:
        return _query_agent_runs(db_session, run_ref, db_agent_name=db_agent_name)


def resolve_trajectory_run(
    run_ref: str,
    *,
    trajectory_root: Path,
    agent_name: str | None = None,
    session: 'Session | None' = None,
) -> TrajectoryRunSummary:
    """Resolve one trajectory run via O(1) archive path derivation or the agent_runs database."""
    root = trajectory_root.expanduser().resolve()
    if not root.is_dir():
        msg = f'Agent trajectory directory does not exist: {root}'
        raise TrajectoryNotFoundError(msg)

    db_agent_name, archive_agent_filter = _normalize_agent_filter(agent_name)

    cleaned_ref = run_ref.strip()
    if not cleaned_ref:
        msg = 'Run reference must not be empty.'
        raise ValueError(msg)

    candidate_path = Path(cleaned_ref).expanduser()
    if candidate_path.is_dir():
        summary = _summarize_run_dir(candidate_path)
        if summary is None:
            msg = f'No trajectory events found in directory {candidate_path}.'
            raise TrajectoryNotFoundError(msg)
        if archive_agent_filter and summary.agent != archive_agent_filter:
            msg = f'Directory {candidate_path} belongs to agent "{summary.agent}", not "{archive_agent_filter}".'
            raise ValueError(msg)
        return summary

    if ':' in cleaned_ref:
        prefix_agent, identity = cleaned_ref.split(':', 1)
        prefix_db, prefix_archive = _normalize_agent_filter(prefix_agent)
        if archive_agent_filter and prefix_archive != archive_agent_filter:
            msg = f'Run reference "{cleaned_ref}" does not match --agent "{agent_name}".'
            raise ValueError(msg)
        if db_agent_name and prefix_db != db_agent_name:
            msg = f'Run reference "{cleaned_ref}" does not match --agent "{agent_name}".'
            raise ValueError(msg)
        candidates = (
            (prefix_archive,)
            if prefix_archive is not None
            else _DB_TO_ARCHIVE_AGENTS.get(prefix_db or prefix_agent, (prefix_agent.replace('-', '_'),))
        )
        return _resolve_from_archive_candidates(root, candidates, identity, label=cleaned_ref)

    if archive_agent_filter is not None:
        direct_dir = _trajectory_run_dir(root, archive_agent_filter, cleaned_ref)
        if direct_dir.is_dir():
            summary = _summarize_run_dir(direct_dir)
            if summary is not None:
                return summary

    db_run = _lookup_agent_run_in_db(cleaned_ref, db_agent_name=db_agent_name, session=session)
    candidates = _candidate_archive_agents(db_run.agent_name, archive_agent_filter)
    return _resolve_from_archive_candidates(
        root,
        candidates,
        db_run.checkpoint_thread_id,
        label=f'{db_run.agent_name}:{db_run.checkpoint_thread_id}',
    )


def load_trajectory_events(run_dir: Path) -> list[dict[str, Any]]:
    """Load and deterministically sort all immutable JSON events in one run directory."""
    resolved = run_dir.expanduser().resolve()
    event_files = _event_files_in_dir(resolved)
    if not event_files:
        msg = f'No trajectory events found in {resolved}.'
        raise ValueError(msg)

    events = [_load_event_file(path) for path in event_files]
    events.sort(key=lambda item: (int(item.get('recorded_at_ns') or 0), str(item.get('event_id') or '')))
    return events


def _sanitize_data_uri(value: str) -> str:
    if value.startswith(_DATA_URI_PREFIX) and len(value) > _PREVIEW_CHAR_THRESHOLD:
        header = value.split(',', 1)[0]
        return f'{header},<base64 payload {len(value):,} chars>'
    return value


def _summarize_large_opaque_fields(value: Any) -> Any:
    if isinstance(value, dict):
        summarized: dict[str, Any] = {}
        for key, item in value.items():
            if key == 'encrypted_content' and isinstance(item, str) and len(item) > _PREVIEW_CHAR_THRESHOLD:
                summarized[key] = f'<encrypted_content: {len(item):,} chars>'
            else:
                summarized[key] = _summarize_large_opaque_fields(item)
        return summarized
    if isinstance(value, list):
        return [_summarize_large_opaque_fields(item) for item in value]
    if isinstance(value, str):
        return _sanitize_data_uri(value)
    return value


def _compact_raw_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize repetitive context fields in the raw JSON drawer while keeping outputs intact."""
    copied = dict(event)
    payload = event.get('payload')
    if not isinstance(payload, Mapping):
        return copied

    compact_payload: dict[str, Any] = {}
    for key, value in payload.items():
        if key == 'state' and isinstance(value, Mapping):
            compact_payload[key] = f'<state object with {len(value)} keys: {", ".join(map(str, value.keys()))}>'
        elif key == 'request' and isinstance(value, Mapping) and event.get('event_type') == 'model_call':
            compact_req: dict[str, Any] = {}
            for req_key, req_val in value.items():
                if req_key == 'messages' and isinstance(req_val, list):
                    compact_req[req_key] = f'<{len(req_val)} context messages>'
                elif req_key == 'tools' and isinstance(req_val, list):
                    tool_names = [
                        str(tool.get('name')) if isinstance(tool, Mapping) and tool.get('name') else '?'
                        for tool in req_val
                    ]
                    compact_req[req_key] = f'<{len(req_val)} tool schemas: {", ".join(tool_names)}>'
                elif req_key == 'system_message' and req_val is not None:
                    compact_req[req_key] = '<system_message omitted; see Run Configuration>'
                elif req_key == 'state' and isinstance(req_val, Mapping):
                    compact_req[req_key] = f'<state object with {len(req_val)} keys>'
                else:
                    compact_req[req_key] = _summarize_large_opaque_fields(req_val)
            compact_payload[key] = compact_req
        else:
            compact_payload[key] = _summarize_large_opaque_fields(value)
    copied['payload'] = compact_payload
    return copied


def _format_kv_items(mapping: Mapping[str, Any]) -> list[_KeyValueItem]:
    items: list[_KeyValueItem] = []
    for key, value in mapping.items():
        if isinstance(value, str):
            text = _sanitize_data_uri(value)
            items.append(
                _KeyValueItem(
                    key=str(key),
                    value=text,
                    is_multiline='\n' in text or len(text) > _PREVIEW_CHAR_THRESHOLD,
                )
            )
        elif isinstance(value, (int, float, bool)) or value is None:
            items.append(_KeyValueItem(key=str(key), value=str(value), is_multiline=False))
        else:
            rendered = _pretty_json(_summarize_large_opaque_fields(value))
            items.append(_KeyValueItem(key=str(key), value=rendered, is_multiline=True))
    return items


def _render_markdown(text: str) -> Markup:
    return Markup(_MARKDOWN.render(text))  # noqa: S704


def _extract_text_from_system_message(system_message: Any) -> str | None:
    if system_message is None:
        return None
    if isinstance(system_message, str):
        return system_message
    if isinstance(system_message, Mapping):
        data = system_message.get('data') if isinstance(system_message.get('data'), Mapping) else system_message
        content = data.get('content')
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, Mapping) and isinstance(block.get('text'), str):
                    parts.append(block['text'])
                else:
                    parts.append(_pretty_json(block))
            return '\n\n'.join(parts)
    return _pretty_json(system_message)


def _extract_tool_schemas(tools: Any) -> list[_ToolSchemaView]:
    if not isinstance(tools, list):
        return []
    views: list[_ToolSchemaView] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        if 'function' in tool and isinstance(tool['function'], Mapping):
            fn = tool['function']
            name = str(fn.get('name') or 'unnamed_tool')
            description = str(fn.get('description') or '')
            schema = fn.get('parameters')
        else:
            name = str(tool.get('name') or 'unnamed_tool')
            description = str(tool.get('description') or '')
            schema = tool.get('args_schema')
        views.append(
            _ToolSchemaView(
                name=name,
                description=description,
                schema_json=_pretty_json(schema) if schema is not None else None,
            )
        )
    return views


def _token_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _format_usage_summary(usage: Any) -> str | None:
    if not isinstance(usage, Mapping):
        return None
    parts: list[str] = []
    inp = _token_int(usage.get('input_tokens'))
    out = _token_int(usage.get('output_tokens'))
    total = _token_int(usage.get('total_tokens'))
    input_details = usage.get('input_token_details') if isinstance(usage.get('input_token_details'), Mapping) else {}
    output_details = usage.get('output_token_details') if isinstance(usage.get('output_token_details'), Mapping) else {}
    cache_read = _token_int(input_details.get('cache_read'))
    reasoning = _token_int(output_details.get('reasoning'))

    if inp is not None:
        parts.append(f'in {inp:,}')
    if out is not None:
        parts.append(f'out {out:,}')
    if cache_read:
        parts.append(f'cache_read {cache_read:,}')
    if reasoning:
        parts.append(f'reasoning {reasoning:,}')
    if total is not None:
        parts.append(f'total {total:,}')
    return ' · '.join(parts) if parts else None


def _build_tool_call_view(
    call: Mapping[str, Any],
    *,
    is_invalid: bool,
    tool_step_index: dict[str, tuple[int, str, str | None]],
) -> _ToolCallView:
    call_id_raw = call.get('id')
    call_id = str(call_id_raw) if call_id_raw else None
    name = str(call.get('name') or 'unknown_tool')
    args = call.get('args')
    if isinstance(args, Mapping):
        args_items = _format_kv_items(args)
        args_json = _pretty_json(_summarize_large_opaque_fields(args))
    elif args is None:
        args_items = []
        args_json = '{}'
    else:
        args_items = [_KeyValueItem(key='raw', value=str(args), is_multiline='\n' in str(args))]
        args_json = _pretty_json(args)

    linked = tool_step_index.get(call_id) if call_id else None
    return _ToolCallView(
        call_id=call_id,
        name=name,
        is_invalid=is_invalid,
        error=str(call.get('error')) if call.get('error') is not None else None,
        args_items=args_items,
        args_json=args_json,
        linked_tool_step=linked[0] if linked else None,
        linked_tool_status=linked[1] if linked else None,
        linked_tool_duration=linked[2] if linked else None,
    )


def _extract_reasoning_text(items: Any) -> str | None:
    if isinstance(items, str):
        return items or None
    if isinstance(items, list):
        parts: list[str] = []
        for item in items:
            if isinstance(item, str) and item:
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get('text') or item.get('thinking') or item.get('content')
                if isinstance(text, str) and text:
                    parts.append(text)
                elif item:
                    parts.append(_pretty_json(item))
        return '\n\n'.join(parts) if parts else None
    if isinstance(items, Mapping):
        return _pretty_json(items)
    return None


def _parse_content_blocks(
    content: Any,
    *,
    has_structured_tool_calls: bool,
    fallback_tool_calls: list[_ToolCallView],
    tool_step_index: dict[str, tuple[int, str, str | None]],
) -> list[_ContentBlockView]:
    blocks: list[_ContentBlockView] = []
    if isinstance(content, str):
        if content:
            blocks.append(_ContentBlockView(kind='text', text_raw=content, text_html=_render_markdown(content)))
        return blocks

    if not isinstance(content, list):
        if content is not None:
            blocks.append(
                _ContentBlockView(kind='json', extra_json=_pretty_json(_summarize_large_opaque_fields(content)))
            )
        return blocks

    for item in content:
        if isinstance(item, str):
            if item:
                blocks.append(_ContentBlockView(kind='text', text_raw=item, text_html=_render_markdown(item)))
            continue
        if not isinstance(item, Mapping):
            blocks.append(_ContentBlockView(kind='json', extra_json=_pretty_json(item)))
            continue

        block_type = str(item.get('type') or 'unknown')
        if block_type == 'text':
            text = item.get('text')
            text_str = text if isinstance(text, str) else _pretty_json(text)
            if text_str:
                blocks.append(_ContentBlockView(kind='text', text_raw=text_str, text_html=_render_markdown(text_str)))
        elif block_type in {'reasoning', 'thinking'}:
            summary_text = _extract_reasoning_text(item.get('summary'))
            content_text = _extract_reasoning_text(item.get('content') or item.get('thinking') or item.get('text'))
            encrypted = item.get('encrypted_content')
            enc_len = len(encrypted) if isinstance(encrypted, str) and encrypted else None
            blocks.append(
                _ContentBlockView(
                    kind='reasoning',
                    reasoning=_ReasoningBlockView(
                        label='Thinking' if block_type == 'thinking' else 'Reasoning',
                        summary_text=summary_text,
                        content_text=content_text,
                        encrypted_length=enc_len,
                    ),
                )
            )
        elif block_type in {'function_call', 'tool_use'}:
            if has_structured_tool_calls:
                continue
            call_payload = {
                'id': item.get('call_id') or item.get('id'),
                'name': item.get('name'),
                'args': item.get('arguments') if 'arguments' in item else item.get('input'),
            }
            if isinstance(call_payload['args'], str):
                with suppress(orjson.JSONDecodeError):
                    call_payload['args'] = orjson.loads(call_payload['args'])
            fallback_tool_calls.append(
                _build_tool_call_view(call_payload, is_invalid=False, tool_step_index=tool_step_index)
            )
        else:
            blocks.append(
                _ContentBlockView(kind='json', extra_json=_pretty_json(_summarize_large_opaque_fields(dict(item))))
            )

    return blocks


def _role_label(role: str) -> str:
    labels = {
        'ai': 'Assistant',
        'assistant': 'Assistant',
        'human': 'Human',
        'user': 'User',
        'system': 'System',
        'tool': 'Tool',
    }
    return labels.get(role.lower(), role.capitalize() if role else 'Message')


def _parse_message_view(
    raw_msg: Any,
    *,
    tool_step_index: dict[str, tuple[int, str, str | None]],
) -> _MessageView:
    if not isinstance(raw_msg, Mapping):
        text = str(raw_msg)
        return _MessageView(
            role='unknown',
            role_label='Message',
            name=None,
            message_id=None,
            blocks=[_ContentBlockView(kind='text', text_raw=text, text_html=_render_markdown(text))],
            tool_calls=[],
            invalid_tool_calls=[],
        )

    if isinstance(raw_msg.get('data'), Mapping):
        msg_type = str(raw_msg.get('type') or raw_msg['data'].get('type') or 'unknown')
        data = raw_msg['data']
    else:
        msg_type = str(raw_msg.get('type') or raw_msg.get('role') or 'unknown')
        data = raw_msg

    raw_tool_calls = data.get('tool_calls') if isinstance(data.get('tool_calls'), list) else []
    raw_invalid_calls = data.get('invalid_tool_calls') if isinstance(data.get('invalid_tool_calls'), list) else []
    tool_calls = [
        _build_tool_call_view(call, is_invalid=False, tool_step_index=tool_step_index)
        for call in raw_tool_calls
        if isinstance(call, Mapping)
    ]
    invalid_calls = [
        _build_tool_call_view(call, is_invalid=True, tool_step_index=tool_step_index)
        for call in raw_invalid_calls
        if isinstance(call, Mapping)
    ]

    fallback_tool_calls: list[_ToolCallView] = []
    blocks = _parse_content_blocks(
        data.get('content'),
        has_structured_tool_calls=bool(tool_calls),
        fallback_tool_calls=fallback_tool_calls,
        tool_step_index=tool_step_index,
    )
    if not tool_calls and fallback_tool_calls:
        tool_calls = fallback_tool_calls

    additional_kwargs = data.get('additional_kwargs') if isinstance(data.get('additional_kwargs'), Mapping) else {}
    reasoning_content = additional_kwargs.get('reasoning_content')
    if isinstance(reasoning_content, str) and reasoning_content:
        blocks.insert(
            0,
            _ContentBlockView(
                kind='reasoning',
                reasoning=_ReasoningBlockView(
                    label='Reasoning',
                    summary_text=None,
                    content_text=reasoning_content,
                    encrypted_length=None,
                ),
            ),
        )

    metadata_payload: dict[str, Any] = {}
    if data.get('response_metadata'):
        metadata_payload['response_metadata'] = data['response_metadata']
    if additional_kwargs:
        metadata_payload['additional_kwargs'] = additional_kwargs
    if data.get('usage_metadata'):
        metadata_payload['usage_metadata'] = data['usage_metadata']

    return _MessageView(
        role=msg_type,
        role_label=_role_label(msg_type),
        name=str(data['name']) if data.get('name') else None,
        message_id=str(data['id']) if data.get('id') else None,
        blocks=blocks,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_calls,
        usage_summary=_format_usage_summary(data.get('usage_metadata')),
        metadata_json=_pretty_json(_summarize_large_opaque_fields(metadata_payload)) if metadata_payload else None,
    )


def _try_parse_json_string(text: str) -> str | None:
    stripped = text.strip()
    if not stripped or stripped[0] not in {'{', '['}:
        return None
    try:
        parsed = orjson.loads(stripped)
    except orjson.JSONDecodeError:
        return None
    return _pretty_json(_summarize_large_opaque_fields(parsed))


def _parse_tool_message_response(response: Mapping[str, Any]) -> _ToolResponseView:
    data = _as_mapping(response.get('data')) or response
    content = data.get('content')
    tool_name = str(data['name']) if data.get('name') else None
    tool_call_id = str(data['tool_call_id']) if data.get('tool_call_id') else None
    status = str(data['status']) if data.get('status') else None
    artifact = data.get('artifact')

    content_blocks: list[_ContentBlockView] = []
    content_pretty_json: str | None = None
    if isinstance(content, str):
        content_raw = content
        content_pretty_json = _try_parse_json_string(content)
    elif isinstance(content, list):
        content_raw = _pretty_json(_summarize_large_opaque_fields(content))
        content_blocks = _parse_content_blocks(
            content,
            has_structured_tool_calls=True,
            fallback_tool_calls=[],
            tool_step_index={},
        )
    elif content is None:
        content_raw = ''
    else:
        content_raw = _pretty_json(_summarize_large_opaque_fields(content))
        content_pretty_json = content_raw

    return _ToolResponseView(
        kind_label='ToolMessage',
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        status=status,
        content_raw=content_raw,
        content_pretty_json=content_pretty_json,
        content_blocks=content_blocks,
        line_count=content_raw.count('\n') + 1 if content_raw else 0,
        char_count=len(content_raw),
        is_long=(
            len(content_raw) > _TOOL_MESSAGE_TEXT_THRESHOLD or content_raw.count('\n') > _TOOL_MESSAGE_LINE_THRESHOLD
        ),
        artifact_json=_pretty_json(_summarize_large_opaque_fields(artifact)) if artifact is not None else None,
    )


def _is_command_dict(value: Any) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(value, Mapping) and 'update' in value and 'goto' in value


def _parse_command_response(response: Mapping[str, Any]) -> _CommandView:
    update = response.get('update')
    tool_messages: list[_ToolResponseView] = []
    state_updates: list[_KeyValueItem] = []

    if isinstance(update, Mapping):
        raw_messages = update.get('messages')
        if isinstance(raw_messages, list):
            tool_messages.extend(_parse_tool_message_response(msg) for msg in raw_messages if isinstance(msg, Mapping))
        other_updates = {key: val for key, val in update.items() if key != 'messages'}
        if other_updates:
            state_updates = _format_kv_items(other_updates)
    elif update is not None:
        state_updates = [_KeyValueItem(key='update', value=_pretty_json(update), is_multiline=True)]

    goto_raw = response.get('goto')
    resume_raw = response.get('resume')
    graph_raw = response.get('graph')
    goto_str = _pretty_json(goto_raw) if goto_raw not in (None, [], {}) else None
    resume_str = _pretty_json(resume_raw) if resume_raw is not None else None
    graph_str = str(graph_raw) if graph_raw is not None else None
    return _CommandView(
        messages=tool_messages,
        state_updates=state_updates,
        goto=goto_str,
        resume=resume_str,
        graph=graph_str,
    )


def _message_identity(raw_msg: Any) -> str:
    if isinstance(raw_msg, Mapping):
        data = _as_mapping(raw_msg.get('data')) or raw_msg
        msg_id = data.get('id')
        if msg_id:
            return f'id:{msg_id}'
    return f'hash:{_hash_value(raw_msg)}'


def _message_role(raw_msg: Any) -> str:
    if isinstance(raw_msg, Mapping):
        nested = _as_mapping(raw_msg.get('data'))
        if nested:
            return str(raw_msg.get('type') or nested.get('type') or '').lower()
        return str(raw_msg.get('type') or raw_msg.get('role') or '').lower()
    return ''


def _compute_run_status(events: list[dict[str, Any]]) -> str:
    if not events:
        return 'incomplete'
    if events[-1].get('event_type') == 'agent_end':
        return 'completed'
    if any(event.get('error') is not None for event in events):
        return 'failed'
    return 'incomplete'


def _build_cross_links(
    events: list[dict[str, Any]],
) -> tuple[dict[str, tuple[int, str, str | None]], dict[str, int]]:
    """Index tool_call_id <-> step index for bidirectional jumps between model calls and tool calls."""
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]] = {}
    model_step_by_call_id: dict[str, int] = {}

    for step_idx, event in enumerate(events, start=1):
        event_type = event.get('event_type')
        payload = _as_mapping(event.get('payload'))
        if event_type == 'model_call':
            response = _as_mapping(payload.get('response'))
            messages = _as_list(response.get('messages'))
            for msg in messages:
                if not isinstance(msg, Mapping):
                    continue
                data = _as_mapping(msg.get('data')) or msg
                calls = _as_list(data.get('tool_calls'))
                for call in calls:
                    if isinstance(call, Mapping) and call.get('id'):
                        model_step_by_call_id.setdefault(str(call['id']), step_idx)
                content = data.get('content')
                if not calls and isinstance(content, list):
                    for block in content:
                        if isinstance(block, Mapping) and block.get('type') in {'function_call', 'tool_use'}:
                            cid = block.get('call_id') or block.get('id')
                            if cid:
                                model_step_by_call_id.setdefault(str(cid), step_idx)
        elif event_type == 'tool_call':
            req = _as_mapping(payload.get('request'))
            cid = req.get('id')
            if cid:
                status = 'error' if event.get('error') else 'ok'
                resp = payload.get('response')
                if isinstance(resp, Mapping):
                    data = _as_mapping(resp.get('data')) or resp
                    if data.get('status') == 'error':
                        status = 'error'
                duration = _format_duration(
                    float(event['duration_ms']) if isinstance(event.get('duration_ms'), (int, float)) else None
                )
                tool_step_by_call_id.setdefault(str(cid), (step_idx, status, duration))

    return tool_step_by_call_id, model_step_by_call_id


def _accumulate_usage(
    events: list[dict[str, Any]],
) -> _TokenTotalsView:
    input_total = 0
    output_total = 0
    cache_read_total = 0
    reasoning_total = 0
    total_sum = 0
    max_input: int | None = None
    metered = 0
    unmetered = 0

    for event in events:
        if event.get('event_type') != 'model_call':
            continue
        payload = _as_mapping(event.get('payload'))
        response = _as_mapping(payload.get('response'))
        messages = _as_list(response.get('messages'))

        call_has_usage = False
        call_input = 0
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            data = _as_mapping(msg.get('data')) or msg
            usage = data.get('usage_metadata')
            if not isinstance(usage, Mapping):
                continue
            inp = _token_int(usage.get('input_tokens'))
            out = _token_int(usage.get('output_tokens'))
            tot = _token_int(usage.get('total_tokens'))
            if inp is None and out is None and tot is None:
                continue
            call_has_usage = True
            if inp is not None:
                input_total += inp
                call_input = max(call_input, inp)
            if out is not None:
                output_total += out
            if tot is not None:
                total_sum += tot
            elif inp is not None and out is not None:
                total_sum += inp + out

            in_details = _as_mapping(usage.get('input_token_details'))
            out_details = _as_mapping(usage.get('output_token_details'))
            cache_read_total += _token_int(in_details.get('cache_read')) or 0
            reasoning_total += _token_int(out_details.get('reasoning')) or 0

        if call_has_usage:
            metered += 1
            if call_input > 0:
                max_input = max(max_input or 0, call_input)
        else:
            unmetered += 1

    return _TokenTotalsView(
        input_tokens=input_total,
        output_tokens=output_total,
        cache_read_tokens=cache_read_total,
        reasoning_tokens=reasoning_total,
        total_tokens=total_sum,
        max_input_tokens=max_input,
        metered_calls=metered,
        unmetered_calls=unmetered,
    )


def _model_call_step(
    *,
    step_idx: int,
    event: dict[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]],
    seen_message_ids: set[str],
    previous_msg_count: int | None,
    last_system_hash: str | None,
    last_tools_hash: str | None,
) -> tuple[_StepView, set[str], int | None, str | None, str | None]:
    req = _as_mapping(payload.get('request'))
    resp = _as_mapping(payload.get('response'))
    error = _as_mapping(event.get('error')) or None

    model_info = _as_mapping(req.get('model'))
    model_name = str(model_info.get('name') or model_info.get('class') or 'unknown_model')

    req_messages = _as_list(req.get('messages'))
    msg_count = len(req_messages)
    compacted = previous_msg_count is not None and msg_count < previous_msg_count

    new_input_messages: list[_MessageView] = []
    for raw_msg in req_messages:
        identity = _message_identity(raw_msg)
        if identity not in seen_message_ids:
            role = _message_role(raw_msg)
            if role not in {'ai', 'assistant', 'tool'}:
                new_input_messages.append(_parse_message_view(raw_msg, tool_step_index=tool_step_by_call_id))
        seen_message_ids.add(identity)

    sys_text = _extract_text_from_system_message(req.get('system_message'))
    sys_hash = _hash_value(sys_text) if sys_text is not None else None
    system_prompt_changed = last_system_hash is not None and sys_hash is not None and sys_hash != last_system_hash
    next_system_hash = sys_hash if sys_hash is not None else last_system_hash

    tools_raw = _as_list(req.get('tools'))
    tools_hash = _hash_value(tools_raw) if tools_raw else None
    tools_changed = last_tools_hash is not None and tools_hash is not None and tools_hash != last_tools_hash
    tools_changed_summary = f'{len(tools_raw)} tools configured' if tools_changed else None
    next_tools_hash = tools_hash if tools_hash is not None else last_tools_hash

    resp_messages_raw = _as_list(resp.get('messages'))
    resp_messages = [_parse_message_view(msg, tool_step_index=tool_step_by_call_id) for msg in resp_messages_raw]

    linked_tool_steps: list[int] = []
    token_pills: list[str] = []
    subtitle_parts: list[str] = [f'{msg_count} ctx msgs']
    for msg_view in resp_messages:
        if msg_view.usage_summary:
            token_pills.append(msg_view.usage_summary)
        linked_tool_steps.extend(
            call.linked_tool_step for call in msg_view.tool_calls if call.linked_tool_step is not None
        )

    total_tool_calls = sum(len(msg.tool_calls) for msg in resp_messages)
    if total_tool_calls:
        subtitle_parts.append(f'{total_tool_calls} tool call{"s" if total_tool_calls != 1 else ""}')
    elif resp_messages:
        subtitle_parts.append('text response')
    if error:
        subtitle_parts.append('error')

    structured_resp = resp.get('structured_response')
    command_raw = resp.get('command')
    model_command = _parse_command_response(command_raw) if _is_command_dict(command_raw) else None

    settings_obj: dict[str, Any] = {}
    for key in ('tool_choice', 'response_format', 'model_settings'):
        if req.get(key) is not None:
            settings_obj[key] = req.get(key)

    state_val = req.get('state')
    duration_ms = float(event['duration_ms']) if isinstance(event.get('duration_ms'), (int, float)) else None
    step = _StepView(
        index=step_idx,
        event_id=str(event.get('event_id') or step_idx),
        event_type='model_call',
        badge_label='MODEL',
        title=model_name,
        subtitle=' · '.join(subtitle_parts),
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=str(event.get('ended_at')) if event.get('ended_at') else None,
        duration_ms=duration_ms,
        duration_display=_format_duration(duration_ms),
        has_error=error is not None,
        error_type=str(error.get('type')) if error and error.get('type') else None,
        error_message=str(error.get('message')) if error and error.get('message') else None,
        model_name=model_name,
        token_pills=token_pills,
        linked_tool_steps=linked_tool_steps,
        context_message_count=msg_count,
        context_compacted=compacted,
        compacted_from_count=previous_msg_count if compacted else None,
        system_prompt_changed=system_prompt_changed,
        system_prompt_text=sys_text if system_prompt_changed else None,
        tools_changed=tools_changed,
        tools_changed_summary=tools_changed_summary,
        new_input_messages=new_input_messages,
        response_messages=resp_messages,
        structured_response_json=_pretty_json(_summarize_large_opaque_fields(structured_resp))
        if structured_resp is not None
        else None,
        model_command=model_command,
        model_settings_json=_pretty_json(_summarize_large_opaque_fields(settings_obj)) if settings_obj else None,
        state_json=_pretty_json(_summarize_large_opaque_fields(state_val)) if state_val else None,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )
    return step, seen_message_ids, msg_count, next_system_hash, next_tools_hash


def _tool_call_step(
    *,
    step_idx: int,
    event: dict[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    model_step_by_call_id: dict[str, int],
) -> _StepView:
    req = _as_mapping(payload.get('request'))
    error = _as_mapping(event.get('error')) or None
    tool_name = str(req.get('name') or 'unknown_tool')
    call_id = str(req.get('id')) if req.get('id') else None

    args = req.get('args')
    if isinstance(args, Mapping):
        args_items = _format_kv_items(args)
        args_json = _pretty_json(_summarize_large_opaque_fields(args))
    elif args is None:
        args_items = []
        args_json = None
    else:
        args_items = [_KeyValueItem(key='raw', value=str(args), is_multiline='\n' in str(args))]
        args_json = _pretty_json(args)

    resp = payload.get('response')
    tool_response_view: _ToolResponseView | None = None
    tool_command_view: _CommandView | None = None
    tool_raw_response_json: str | None = None
    resp_has_error = False

    if _is_command_dict(resp):
        tool_command_view = _parse_command_response(resp)
        resp_has_error = any(msg.status == 'error' for msg in tool_command_view.messages)
    elif isinstance(resp, Mapping) and (resp.get('type') == 'tool' or 'content' in resp):
        tool_response_view = _parse_tool_message_response(resp)
        resp_has_error = tool_response_view.status == 'error'
    elif resp is not None:
        tool_raw_response_json = _pretty_json(_summarize_large_opaque_fields(resp))
    elif error is None:
        tool_raw_response_json = 'null'

    has_error = error is not None or resp_has_error
    duration_ms = float(event['duration_ms']) if isinstance(event.get('duration_ms'), (int, float)) else None
    state_val = payload.get('state')

    subtitle_parts: list[str] = []
    if call_id:
        subtitle_parts.append(call_id)
    if tool_command_view is not None:
        subtitle_parts.append('Command')
    if has_error:
        subtitle_parts.append('error')

    return _StepView(
        index=step_idx,
        event_id=str(event.get('event_id') or step_idx),
        event_type='tool_call',
        badge_label='TOOL',
        title=tool_name,
        subtitle=' · '.join(subtitle_parts) if subtitle_parts else None,
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=str(event.get('ended_at')) if event.get('ended_at') else None,
        duration_ms=duration_ms,
        duration_display=_format_duration(duration_ms),
        has_error=has_error,
        error_type=str(error.get('type')) if error and error.get('type') else None,
        error_message=str(error.get('message')) if error and error.get('message') else None,
        tool_name=tool_name,
        linked_model_step=model_step_by_call_id.get(call_id) if call_id else None,
        tool_call_args_items=args_items,
        tool_call_args_json=args_json,
        tool_response_view=tool_response_view,
        tool_command_view=tool_command_view,
        tool_raw_response_json=tool_raw_response_json,
        state_json=_pretty_json(_summarize_large_opaque_fields(state_val)) if state_val else None,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )


def _lifecycle_step(
    *,
    step_idx: int,
    event: dict[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]],
    seen_message_ids: set[str],
) -> _StepView:
    event_type = str(event.get('event_type') or 'unknown')
    error = _as_mapping(event.get('error')) or None
    raw_messages = _as_list(payload.get('messages'))
    for raw_msg in raw_messages:
        seen_message_ids.add(_message_identity(raw_msg))

    messages = [_parse_message_view(msg, tool_step_index=tool_step_by_call_id) for msg in raw_messages]
    context_val = payload.get('context')
    state_val = payload.get('state')
    duration_ms = float(event['duration_ms']) if isinstance(event.get('duration_ms'), (int, float)) else None

    return _StepView(
        index=step_idx,
        event_id=str(event.get('event_id') or step_idx),
        event_type=event_type,
        badge_label='START'
        if event_type == 'agent_start'
        else 'END'
        if event_type == 'agent_end'
        else event_type.upper(),
        title=f'{event.get("agent", "agent")} ({event_type})',
        subtitle=f'{len(messages)} message{"s" if len(messages) != 1 else ""} in state',
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=str(event.get('ended_at')) if event.get('ended_at') else None,
        duration_ms=duration_ms,
        duration_display=_format_duration(duration_ms),
        has_error=error is not None,
        error_type=str(error.get('type')) if error and error.get('type') else None,
        error_message=str(error.get('message')) if error and error.get('message') else None,
        lifecycle_context_json=_pretty_json(_summarize_large_opaque_fields(context_val))
        if context_val is not None
        else None,
        lifecycle_messages=messages,
        state_json=_pretty_json(_summarize_large_opaque_fields(state_val)) if state_val else None,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )


def _build_template_context(
    run: TrajectoryRunSummary,
    events: list[dict[str, Any]],
    *,
    include_raw_events: bool,
) -> tuple[dict[str, Any], int, int, int, int | None]:
    tool_step_by_call_id, model_step_by_call_id = _build_cross_links(events)
    usage_totals = _accumulate_usage(events)
    exact_status = _compute_run_status(events)

    initial_system_prompt: str | None = None
    initial_tools: list[_ToolSchemaView] = []
    seen_message_ids: set[str] = set()
    previous_msg_count: int | None = None
    last_system_hash: str | None = None
    last_tools_hash: str | None = None
    last_state_json: str | None = None
    last_state_step: int | None = None

    steps: list[_StepView] = []
    tool_counts: Counter[str] = Counter()
    tool_errors: Counter[str] = Counter()
    models_used: list[str] = []
    model_call_count = 0
    tool_call_count = 0
    error_count = 0

    for step_idx, event in enumerate(events, start=1):
        event_type = str(event.get('event_type') or 'unknown')
        payload = _as_mapping(event.get('payload'))
        raw_source = event if include_raw_events else _compact_raw_event(event)
        raw_event_json = _pretty_json(raw_source)

        if event_type == 'model_call':
            model_call_count += 1
            req = _as_mapping(payload.get('request'))
            if initial_system_prompt is None and req.get('system_message') is not None:
                initial_system_prompt = _extract_text_from_system_message(req.get('system_message'))
                last_system_hash = _hash_value(initial_system_prompt) if initial_system_prompt is not None else None
            if not initial_tools and isinstance(req.get('tools'), list) and req.get('tools'):
                initial_tools = _extract_tool_schemas(req.get('tools'))
                last_tools_hash = _hash_value(req.get('tools'))

            step, seen_message_ids, previous_msg_count, last_system_hash, last_tools_hash = _model_call_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                tool_step_by_call_id=tool_step_by_call_id,
                seen_message_ids=seen_message_ids,
                previous_msg_count=previous_msg_count,
                last_system_hash=last_system_hash,
                last_tools_hash=last_tools_hash,
            )
            if step.model_name and step.model_name not in models_used:
                models_used.append(step.model_name)
        elif event_type == 'tool_call':
            tool_call_count += 1
            step = _tool_call_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                model_step_by_call_id=model_step_by_call_id,
            )
            if step.tool_name:
                tool_counts[step.tool_name] += 1
                if step.has_error:
                    tool_errors[step.tool_name] += 1
        else:
            step = _lifecycle_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                tool_step_by_call_id=tool_step_by_call_id,
                seen_message_ids=seen_message_ids,
            )

        if step.state_json is not None:
            if step.state_json == last_state_json:
                step = replace(step, state_json=None, state_unchanged_since_step=last_state_step)
            else:
                last_state_json = step.state_json
                last_state_step = step_idx

        if step.has_error:
            error_count += 1
        steps.append(step)

    started_dt = _parse_iso_datetime(events[0].get('started_at') or events[0].get('recorded_at'))
    ended_dt = _parse_iso_datetime(events[-1].get('ended_at') or events[-1].get('recorded_at'))
    total_duration: str | None = None
    if started_dt is not None and ended_dt is not None:
        total_duration = _format_duration(max(0.0, (ended_dt - started_dt).total_seconds() * 1000.0))

    tool_count_views = [
        _ToolCountView(name=name, count=count, error_count=tool_errors.get(name, 0))
        for name, count in sorted(tool_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    total_tokens = usage_totals.total_tokens if usage_totals.metered_calls > 0 else None

    context = {
        'run': run,
        'exact_status': exact_status,
        'started_at': events[0].get('started_at') or events[0].get('recorded_at'),
        'ended_at': events[-1].get('ended_at') or events[-1].get('recorded_at'),
        'total_duration': total_duration,
        'models_used': models_used,
        'model_call_count': model_call_count,
        'tool_call_count': tool_call_count,
        'error_count': error_count,
        'event_count': len(events),
        'usage': usage_totals,
        'tool_counts': tool_count_views,
        'initial_system_prompt': initial_system_prompt,
        'initial_tools': initial_tools,
        'steps': steps,
    }
    return context, len(events), model_call_count, tool_call_count, total_tokens


def _resolve_output_destination(run: TrajectoryRunSummary, output_path: Path | None) -> Path:
    default_path = default_trajectory_report_path(run.agent, run.run_id)
    if output_path is None:
        return default_path
    resolved = output_path.expanduser().resolve()
    if resolved.is_dir():
        return resolved / default_path.name
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        temp_path.write_text(text, encoding='utf-8')
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def render_trajectory_html(
    run: TrajectoryRunSummary,
    output_path: Path | None = None,
    *,
    include_raw_events: bool = False,
) -> TrajectoryRenderResult:
    """Render one trajectory run's complete model and tool history to an HTML report."""
    events = load_trajectory_events(run.run_dir)
    context, event_count, model_call_count, tool_call_count, total_tokens = _build_template_context(
        run,
        events,
        include_raw_events=include_raw_events,
    )

    template_env = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=select_autoescape(['html', 'xml']),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = template_env.get_template(_TEMPLATE_NAME)
    rendered_html = template.render(**context)

    destination = _resolve_output_destination(run, output_path)
    _atomic_write_text(destination, rendered_html)

    updated_run = run.model_copy(
        update={
            'event_count': event_count,
            'status': context['exact_status'],
            'started_at': context['started_at'],
            'ended_at': context['ended_at'],
        }
    )
    return TrajectoryRenderResult(
        output=destination,
        run=updated_run,
        event_count=event_count,
        model_call_count=model_call_count,
        tool_call_count=tool_call_count,
        error_count=int(context['error_count']),
        total_tokens=total_tokens,
    )
