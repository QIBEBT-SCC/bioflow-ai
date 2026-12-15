"""Inspect and render saved v2 JSONL agent trajectory trees into self-contained HTML reports."""

import hashlib
import itertools
import os
import re
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

import orjson
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt
from markupsafe import Markup
from pydantic import BaseModel, ConfigDict

from bioflow_ai.core.config import get_settings
from bioflow_ai.utils.observability.trajectories import (
    read_trajectory_file,
    safe_path_segment,
    trajectory_file_path,
)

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

_DB_TO_TRAJECTORY_AGENT: dict[str, str] = {
    'project-planner': 'project_planner',
    'workflow-builder': 'workflow_builder',
    'workflow-assistant': 'workflow_assistant',
    'workflow-fixer': 'workflow_fixer',
    'downstream-builder': 'downstream_builder',
    'tool-generator': 'tool_generator',
}
TRACKED_DB_AGENTS: tuple[str, ...] = tuple(_DB_TO_TRAJECTORY_AGENT.keys())
_AGENT_FILTER_ALIASES: dict[str, tuple[str | None, str | None]] = {
    'project-planner': ('project-planner', 'project_planner'),
    'project_planner': ('project-planner', 'project_planner'),
    'workflow-builder': ('workflow-builder', 'workflow_builder'),
    'workflow_builder': ('workflow-builder', 'workflow_builder'),
    'workflow-assistant': ('workflow-assistant', 'workflow_assistant'),
    'workflow_assistant': ('workflow-assistant', 'workflow_assistant'),
    'workflow-fixer': ('workflow-fixer', 'workflow_fixer'),
    'workflow_fixer': ('workflow-fixer', 'workflow_fixer'),
    'downstream-builder': ('downstream-builder', 'downstream_builder'),
    'downstream_builder': ('downstream-builder', 'downstream_builder'),
    'tool-generator': ('tool-generator', 'tool_generator'),
    'tool_generator': ('tool-generator', 'tool_generator'),
    'simple-coding': (None, 'simple_coding'),
    'simple_coding': (None, 'simple_coding'),
    'subgraph-builder': (None, 'subgraph_builder'),
    'subgraph_builder': (None, 'subgraph_builder'),
    'bio-db-creator': (None, 'bio_db_creator'),
    'bio_db_creator': (None, 'bio_db_creator'),
}

_MARKDOWN = MarkdownIt('commonmark', {'html': False, 'breaks': True}).enable(['table', 'strikethrough'])


class TrajectoryNotFoundError(FileNotFoundError):
    """Raised when no matching run record or saved trajectory file exists."""


class RecentAgentRun(BaseModel):
    """Summary and O(1) local trace file status for one recent agent run."""

    model_config = ConfigDict(frozen=True)

    agent_name: str
    short_id: str
    checkpoint_thread_id: str
    status: str
    project_id: int | None
    updated_at: str | None
    trace_file: Path | None = None
    file_size_bytes: int | None = None


class TrajectoryRunSummary(BaseModel):
    """Metadata summary for one locally recorded v2 agent trajectory file."""

    model_config = ConfigDict(frozen=True)

    agent: str
    run_id: str
    identity: str
    thread_id: str | None
    user_id: int | None
    run_path: Path
    event_count: int
    started_at: str | None
    ended_at: str | None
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
    role_kind: str
    name: str | None
    message_id: str | None
    blocks: list[_ContentBlockView]
    tool_calls: list[_ToolCallView]
    invalid_tool_calls: list[_ToolCallView]
    usage_summary: str | None = None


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
class _TokenTotalsView:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    reasoning_tokens: int
    total_tokens: int
    max_input_tokens: int | None
    metered_calls: int
    unmetered_calls: int


@dataclass(frozen=True)
class _SpanView:
    span_id: str
    parent_span_id: str | None
    agent: str
    depth: int
    status: str
    started_at: str | None
    ended_at: str | None
    duration_display: str | None
    models_used: list[str]
    model_call_count: int
    tool_call_count: int
    subagent_count: int
    error_count: int
    event_count: int
    usage: _TokenTotalsView
    initial_system_prompt: str | None
    initial_tools: list[_ToolSchemaView]
    steps: list['_StepView']


@dataclass(frozen=True)
class _BreadcrumbItem:
    view_id: str
    label: str
    step_index: int | None = None


@dataclass(frozen=True)
class _SpanPanelView:
    dom_id: str
    span: _SpanView
    parent_view_id: str
    parent_step_index: int | None
    parent_step_label: str | None
    breadcrumb: list[_BreadcrumbItem]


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
    child_spans: list[_SpanView] = field(default_factory=list)
    span_depth: int = 0
    raw_event_json: str = ''
    raw_event_summarized: bool = False


@dataclass(frozen=True)
class _ToolCountView:
    name: str
    count: int
    error_count: int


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


def _event_ended_at(event: Mapping[str, Any]) -> str | None:
    started_at = event.get('started_at')
    if not isinstance(started_at, str) or not started_at:
        return None
    duration_ms = event.get('duration_ms')
    if isinstance(duration_ms, (int, float)):
        started_dt = _parse_iso_datetime(started_at)
        if started_dt is not None:
            return (started_dt + timedelta(milliseconds=float(duration_ms))).isoformat()
    return started_at


def _identity_from_trace_id(agent: str, trace_id: str) -> str:
    prefix = f'{agent}:'
    if trace_id.startswith(prefix):
        return trace_id[len(prefix) :]
    return trace_id


def _summarize_run_file(path: Path) -> TrajectoryRunSummary | None:
    events = read_trajectory_file(path, skip_invalid=True)
    if not events:
        return None

    first_event = events[0]
    last_event = events[-1]
    root_agent = path.parent.name
    trace_id = str(first_event.get('trace_id') or last_event.get('trace_id') or f'{root_agent}:{path.stem}')
    if ':' in trace_id:
        root_agent = trace_id.split(':', 1)[0] or root_agent

    thread_id = next(
        (str(e['thread_id']) for e in events if e.get('thread_id') is not None),
        None,
    )
    user_id = next(
        (
            int(e['user_id'])
            for e in events
            if isinstance(e.get('user_id'), int) and not isinstance(e.get('user_id'), bool)
        ),
        None,
    )

    root_events = [e for e in events if str(e.get('span_id') or 'root') == 'root']
    status = _compute_run_status(root_events or events)

    started_at = first_event.get('started_at')
    ended_at = _event_ended_at(last_event)

    return TrajectoryRunSummary(
        agent=root_agent,
        run_id=trace_id,
        identity=_identity_from_trace_id(root_agent, trace_id),
        thread_id=thread_id,
        user_id=user_id,
        run_path=path.resolve(),
        event_count=len(events),
        started_at=str(started_at) if started_at is not None else None,
        ended_at=ended_at,
        status=status,
    )


def short_run_id(thread_id: str) -> str:
    """Return a concise lookup ID from the variable suffix of UUIDv7 thread IDs."""
    cleaned = thread_id.strip()
    if '-' in cleaned:
        tail = cleaned.rsplit('-', 1)[-1]
        if len(tail) >= _MIN_UUID_TAIL_LENGTH:
            return tail[-_SHORT_ID_LENGTH:]
    return cleaned[-_SHORT_ID_LENGTH:]


def _normalize_agent_filter(agent_name: str | None) -> tuple[str | None, str | None]:
    if agent_name is None:
        return None, None
    cleaned = agent_name.strip()
    if not cleaned:
        return None, None
    if cleaned in _AGENT_FILTER_ALIASES:
        return _AGENT_FILTER_ALIASES[cleaned]
    return cleaned, cleaned.replace('-', '_')


def _trace_agent_for_db_agent(db_agent_name: str, trace_agent_filter: str | None = None) -> str:
    if trace_agent_filter is not None:
        return trace_agent_filter
    return _DB_TO_TRAJECTORY_AGENT.get(db_agent_name, db_agent_name.replace('-', '_'))


def _inspect_trace_file(trajectory_root: Path, trace_agent: str, identity: str) -> tuple[Path | None, int | None]:
    if not trajectory_root.is_dir():
        return None, None
    path = trajectory_file_path(trace_agent, identity, trajectory_root)
    if path.is_file() and (size := path.stat().st_size) > 0:
        return path, size
    return None, None


def _list_local_agent_runs(
    trajectory_root: Path,
    trace_agent: str,
    *,
    limit: int,
) -> list[RecentAgentRun]:
    agent_dir = trajectory_root / safe_path_segment(trace_agent)
    if not agent_dir.is_dir():
        return []

    files_with_stat: list[tuple[float, int, Path]] = []
    for path in agent_dir.glob('*.jsonl'):
        if not path.is_file():
            continue
        stat = path.stat()
        if stat.st_size > 0:
            files_with_stat.append((stat.st_mtime, stat.st_size, path))

    files_with_stat.sort(key=lambda item: item[0], reverse=True)
    return [
        RecentAgentRun(
            agent_name=trace_agent,
            short_id=short_run_id(path.stem),
            checkpoint_thread_id=path.stem,
            status='local',
            project_id=None,
            updated_at=datetime.fromtimestamp(mtime, tz=UTC).isoformat(),
            trace_file=path,
            file_size_bytes=size,
        )
        for mtime, size, path in files_with_stat[:limit]
    ]


def _existing_trace_stems(trajectory_root: Path, trace_agent: str) -> set[str]:
    agent_dir = trajectory_root / safe_path_segment(trace_agent)
    if not agent_dir.is_dir():
        return set()
    return {entry.name[:-6] for entry in os.scandir(agent_dir) if entry.name.endswith('.jsonl') and entry.is_file()}


def _db_row_to_recent_run(
    row: 'AgentRun',
    trace_file: Path | None,
    file_size_bytes: int | None,
) -> RecentAgentRun:
    updated = row.update_time or row.end_time or row.start_time or row.create_time
    return RecentAgentRun(
        agent_name=row.agent_name,
        short_id=short_run_id(row.checkpoint_thread_id),
        checkpoint_thread_id=row.checkpoint_thread_id,
        status=row.status,
        project_id=row.project_id,
        updated_at=updated.isoformat() if updated is not None else None,
        trace_file=trace_file,
        file_size_bytes=file_size_bytes,
    )


def list_recent_agent_runs(
    trajectory_root: Path,
    *,
    agents: Sequence[str] = (),
    limit_per_agent: int = 3,
    existing_only: bool = False,
    session: 'Session | None' = None,
) -> list[RecentAgentRun]:
    """Return recent database and explicitly requested local agent runs with trace file status."""
    if limit_per_agent < 1:
        msg = 'limit_per_agent must be at least 1.'
        raise ValueError(msg)

    root = trajectory_root.expanduser().resolve()
    db_targets: list[tuple[str, str | None]] = []
    local_targets: list[str] = []
    seen_db_targets: set[tuple[str, str | None]] = set()
    seen_local_targets: set[str] = set()

    if not agents:
        db_targets = [(name, None) for name in TRACKED_DB_AGENTS]
    else:
        for raw_agent in agents:
            db_name, trace_filter = _normalize_agent_filter(raw_agent)
            if db_name is not None:
                target = (db_name, trace_filter)
                if target not in seen_db_targets:
                    seen_db_targets.add(target)
                    db_targets.append(target)
            elif trace_filter is not None and trace_filter not in seen_local_targets:
                seen_local_targets.add(trace_filter)
                local_targets.append(trace_filter)

        if not db_targets and not local_targets:
            db_targets = [(name, None) for name in TRACKED_DB_AGENTS]

    def _collect(db_session: 'Session') -> list[RecentAgentRun]:
        from sqlalchemy import select

        from bioflow_ai.models.agent import AgentRun

        results: list[RecentAgentRun] = []
        for db_agent_name, trace_filter in db_targets:
            trace_agent = _trace_agent_for_db_agent(db_agent_name, trace_filter)
            base_stmt = (
                select(AgentRun)
                .where(AgentRun.agent_name == db_agent_name)
                .order_by(AgentRun.update_time.desc(), AgentRun.create_time.desc(), AgentRun.uid.desc())
            )
            if not existing_only:
                for row in db_session.scalars(base_stmt.limit(limit_per_agent)).all():
                    trace_file, file_size_bytes = _inspect_trace_file(root, trace_agent, row.checkpoint_thread_id)
                    results.append(_db_row_to_recent_run(row, trace_file, file_size_bytes))
                continue

            existing_stems = _existing_trace_stems(root, trace_agent)
            if not existing_stems:
                continue

            matched = 0
            offset = 0
            batch_size = max(limit_per_agent * 20, 100)
            while matched < limit_per_agent:
                rows = db_session.scalars(base_stmt.limit(batch_size).offset(offset)).all()
                if not rows:
                    break
                for row in rows:
                    if safe_path_segment(row.checkpoint_thread_id) not in existing_stems:
                        continue
                    trace_file, file_size_bytes = _inspect_trace_file(root, trace_agent, row.checkpoint_thread_id)
                    if trace_file is None:
                        continue
                    results.append(_db_row_to_recent_run(row, trace_file, file_size_bytes))
                    matched += 1
                    if matched >= limit_per_agent:
                        break
                if len(rows) < batch_size:
                    break
                offset += batch_size
        return results

    results: list[RecentAgentRun] = []
    if db_targets:
        if session is not None:
            results.extend(_collect(session))
        else:
            from sqlalchemy.orm import Session as SqlAlchemySession

            from bioflow_ai.infrastructure.database import engine

            with SqlAlchemySession(engine) as db_session:
                results.extend(_collect(db_session))

    for trace_agent in local_targets:
        results.extend(_list_local_agent_runs(root, trace_agent, limit=limit_per_agent))

    return results


def _resolve_trace_file(
    trajectory_root: Path,
    trace_agent: str,
    identity: str,
    *,
    label: str,
) -> TrajectoryRunSummary:
    run_file = trajectory_file_path(trace_agent, identity, trajectory_root)
    if run_file.is_file():
        summary = _summarize_run_file(run_file)
        if summary is not None:
            return summary

    msg = f'No saved trajectory events found for {label} at expected path: {run_file}'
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
    """Resolve one v2 trajectory JSONL file via direct path, agent:identity, or agent_runs DB lookup."""
    root = trajectory_root.expanduser().resolve()
    if not root.is_dir():
        msg = f'Agent trajectory directory does not exist: {root}'
        raise TrajectoryNotFoundError(msg)

    db_agent_name, trace_agent_filter = _normalize_agent_filter(agent_name)

    cleaned_ref = run_ref.strip()
    if not cleaned_ref:
        msg = 'Run reference must not be empty.'
        raise ValueError(msg)

    candidate_path = Path(cleaned_ref).expanduser()
    if candidate_path.is_file():
        summary = _summarize_run_file(candidate_path)
        if summary is None:
            msg = f'No trajectory events found in file {candidate_path}.'
            raise TrajectoryNotFoundError(msg)
        if trace_agent_filter and summary.agent != trace_agent_filter:
            msg = f'File {candidate_path} belongs to agent "{summary.agent}", not "{trace_agent_filter}".'
            raise ValueError(msg)
        return summary

    if ':' in cleaned_ref:
        prefix_agent, identity = cleaned_ref.split(':', 1)
        prefix_db, prefix_trace_agent = _normalize_agent_filter(prefix_agent)
        if trace_agent_filter and prefix_trace_agent != trace_agent_filter:
            msg = f'Run reference "{cleaned_ref}" does not match --agent "{agent_name}".'
            raise ValueError(msg)
        if db_agent_name and prefix_db != db_agent_name:
            msg = f'Run reference "{cleaned_ref}" does not match --agent "{agent_name}".'
            raise ValueError(msg)
        trace_agent = prefix_trace_agent or _trace_agent_for_db_agent(prefix_db or prefix_agent)
        return _resolve_trace_file(root, trace_agent, identity, label=cleaned_ref)

    if trace_agent_filter is not None:
        direct_file = trajectory_file_path(trace_agent_filter, cleaned_ref, root)
        if direct_file.is_file():
            summary = _summarize_run_file(direct_file)
            if summary is not None:
                return summary

    db_run = _lookup_agent_run_in_db(cleaned_ref, db_agent_name=db_agent_name, session=session)
    trace_agent = _trace_agent_for_db_agent(db_run.agent_name, trace_agent_filter)
    return _resolve_trace_file(
        root,
        trace_agent,
        db_run.checkpoint_thread_id,
        label=f'{db_run.agent_name}:{db_run.checkpoint_thread_id}',
    )


def load_trajectory_events(run_path: Path) -> list[dict[str, Any]]:
    """Load all v2 JSONL events from one trajectory file."""
    resolved = run_path.expanduser().resolve()
    if not resolved.is_file():
        msg = f'Trajectory file does not exist: {resolved}'
        raise TrajectoryNotFoundError(msg)
    events = read_trajectory_file(resolved)
    if not events:
        msg = f'No trajectory events found in {resolved}.'
        raise ValueError(msg)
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
                    compact_req[req_key] = f'<{len(req_val)} delta/snapshot messages>'
                elif req_key == 'tools' and isinstance(req_val, list):
                    tool_names = [
                        str(tool.get('name')) if isinstance(tool, Mapping) and tool.get('name') else '?'
                        for tool in req_val
                    ]
                    compact_req[req_key] = f'<{len(req_val)} tool schemas: {", ".join(tool_names)}>'
                elif req_key == 'system_message' and req_val is not None:
                    compact_req[req_key] = '<system_message omitted; see Run Configuration>'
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


def _role_kind(role: str) -> str:
    kinds = {
        'human': 'human',
        'user': 'human',
        'ai': 'ai',
        'assistant': 'ai',
        'tool': 'tool',
        'system': 'system',
    }
    return kinds.get(role.lower(), 'other')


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
            role_kind='other',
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

    return _MessageView(
        role=msg_type,
        role_label=_role_label(msg_type),
        role_kind=_role_kind(msg_type),
        name=str(data['name']) if data.get('name') else None,
        message_id=str(data['id']) if data.get('id') else None,
        blocks=blocks,
        tool_calls=tool_calls,
        invalid_tool_calls=invalid_calls,
        usage_summary=_format_usage_summary(data.get('usage_metadata')),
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


def _compute_run_status(events: Sequence[Mapping[str, Any]]) -> str:
    if not events:
        return 'incomplete'
    if events[-1].get('event_type') == 'agent_end':
        return 'completed'
    if any(event.get('error') is not None for event in events):
        return 'failed'
    return 'incomplete'


def _build_cross_links(
    events: Sequence[Mapping[str, Any]],
    step_indices: Sequence[int],
) -> tuple[dict[str, tuple[int, str, str | None]], dict[str, int]]:
    """Index tool_call_id <-> step index within one span for bidirectional jumps."""
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]] = {}
    model_step_by_call_id: dict[str, int] = {}

    for step_idx, event in zip(step_indices, events, strict=True):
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


def _accumulate_usage(events: Sequence[Mapping[str, Any]]) -> _TokenTotalsView:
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


def _merge_token_totals(totals: Sequence[_TokenTotalsView]) -> _TokenTotalsView:
    max_inputs = [item.max_input_tokens for item in totals if item.max_input_tokens is not None]
    return _TokenTotalsView(
        input_tokens=sum(item.input_tokens for item in totals),
        output_tokens=sum(item.output_tokens for item in totals),
        cache_read_tokens=sum(item.cache_read_tokens for item in totals),
        reasoning_tokens=sum(item.reasoning_tokens for item in totals),
        total_tokens=sum(item.total_tokens for item in totals),
        max_input_tokens=max(max_inputs) if max_inputs else None,
        metered_calls=sum(item.metered_calls for item in totals),
        unmetered_calls=sum(item.unmetered_calls for item in totals),
    )


def _model_call_step(
    *,
    step_idx: int,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]],
    seen_message_ids: set[str],
    reconstructed_messages: list[Any],
    previous_msg_count: int | None,
    last_model_name: str | None,
    last_system_text: str | None,
    last_tools_raw: list[Any],
    has_initial_system: bool,
    has_initial_tools: bool,
    span_depth: int,
) -> tuple[_StepView, set[str], list[Any], int, str, str | None, list[Any]]:
    req = _as_mapping(payload.get('request'))
    resp = _as_mapping(payload.get('response'))
    error = _as_mapping(event.get('error')) or None

    if 'model' in req:
        model_info = _as_mapping(req.get('model'))
        model_name = str(model_info.get('name') or model_info.get('class') or last_model_name or 'unknown_model')
    else:
        model_name = last_model_name or 'unknown_model'

    raw_msgs = _as_list(req.get('messages'))
    mode = req.get('messages_mode', 'snapshot')
    if mode == 'delta':
        base_count = int(req.get('messages_base_count') or 0)
        req_messages = [*reconstructed_messages[:base_count], *raw_msgs]
    else:
        req_messages = list(raw_msgs)

    msg_count = int(req.get('messages_count') or len(req_messages))
    compacted = previous_msg_count is not None and msg_count < previous_msg_count

    new_input_messages: list[_MessageView] = []
    for raw_msg in req_messages:
        identity = _message_identity(raw_msg)
        if identity not in seen_message_ids:
            role = _message_role(raw_msg)
            if role not in {'ai', 'assistant', 'tool'}:
                new_input_messages.append(_parse_message_view(raw_msg, tool_step_index=tool_step_by_call_id))
        seen_message_ids.add(identity)

    system_prompt_changed = False
    system_prompt_text: str | None = None
    next_system_text = last_system_text
    if 'system_message' in req:
        sys_text = _extract_text_from_system_message(req.get('system_message'))
        if has_initial_system and sys_text is not None and sys_text != last_system_text:
            system_prompt_changed = True
            system_prompt_text = sys_text
        if sys_text is not None:
            next_system_text = sys_text

    tools_changed = False
    tools_changed_summary: str | None = None
    next_tools_raw = last_tools_raw
    if 'tools' in req:
        tools_raw = _as_list(req.get('tools'))
        if has_initial_tools and tools_raw != last_tools_raw:
            tools_changed = True
            tools_changed_summary = f'{len(tools_raw)} tools configured'
        next_tools_raw = tools_raw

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

    duration_ms = float(event['duration_ms']) if isinstance(event.get('duration_ms'), (int, float)) else None
    step = _StepView(
        index=step_idx,
        event_id=str(step_idx),
        event_type='model_call',
        badge_label='MODEL',
        title=model_name,
        subtitle=' · '.join(subtitle_parts),
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=_event_ended_at(event),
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
        system_prompt_text=system_prompt_text,
        tools_changed=tools_changed,
        tools_changed_summary=tools_changed_summary,
        new_input_messages=new_input_messages,
        response_messages=resp_messages,
        structured_response_json=_pretty_json(_summarize_large_opaque_fields(structured_resp))
        if structured_resp is not None
        else None,
        model_command=model_command,
        model_settings_json=_pretty_json(_summarize_large_opaque_fields(settings_obj)) if settings_obj else None,
        span_depth=span_depth,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )
    return step, seen_message_ids, req_messages, msg_count, model_name, next_system_text, next_tools_raw


def _tool_call_step(
    *,
    step_idx: int,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    model_step_by_call_id: dict[str, int],
    child_spans: list[_SpanView],
    span_depth: int,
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

    subtitle_parts: list[str] = []
    if call_id:
        subtitle_parts.append(call_id)
    if child_spans:
        names = ', '.join(sub.agent for sub in child_spans)
        subtitle_parts.append(f'{len(child_spans)} subagent{"s" if len(child_spans) != 1 else ""}: {names}')
    if tool_command_view is not None:
        subtitle_parts.append('Command')
    if has_error:
        subtitle_parts.append('error')

    return _StepView(
        index=step_idx,
        event_id=str(step_idx),
        event_type='tool_call',
        badge_label='TOOL',
        title=tool_name,
        subtitle=' · '.join(subtitle_parts) if subtitle_parts else None,
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=_event_ended_at(event),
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
        child_spans=child_spans,
        span_depth=span_depth,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )


def _lifecycle_step(
    *,
    step_idx: int,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
    raw_event_json: str,
    include_raw_events: bool,
    tool_step_by_call_id: dict[str, tuple[int, str, str | None]],
    seen_message_ids: set[str],
    span_depth: int,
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

    subtitle = (
        f'{len(messages)} message{"s" if len(messages) != 1 else ""} in state'
        if event_type == 'agent_start'
        else 'final state'
        if event_type == 'agent_end'
        else None
    )

    return _StepView(
        index=step_idx,
        event_id=str(step_idx),
        event_type=event_type,
        badge_label='START'
        if event_type == 'agent_start'
        else 'END'
        if event_type == 'agent_end'
        else event_type.upper(),
        title=f'{event.get("agent", "agent")} ({event_type})',
        subtitle=subtitle,
        started_at=str(event.get('started_at')) if event.get('started_at') else None,
        ended_at=_event_ended_at(event),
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
        span_depth=span_depth,
        raw_event_json=raw_event_json,
        raw_event_summarized=not include_raw_events,
    )


def _assign_step_indices(
    span_id: str,
    events_by_span: Mapping[str, list[dict[str, Any]]],
    children_by_parent: Mapping[str, list[str]],
    counter: Iterator[int],
    out_indices: dict[str, list[int]],
    visited: set[str],
) -> None:
    if span_id in visited:
        return
    visited.add(span_id)
    span_events = events_by_span.get(span_id, [])
    indices: list[int] = []
    for event in span_events:
        indices.append(next(counter))
        if event.get('event_type') == 'tool_call':
            req = _as_mapping(_as_mapping(event.get('payload')).get('request'))
            call_id = str(req.get('id') or '')
            if call_id:
                tool_anchor = f'{span_id}/{call_id}'
                for child_sid in children_by_parent.get(tool_anchor, ()):
                    _assign_step_indices(child_sid, events_by_span, children_by_parent, counter, out_indices, visited)
    out_indices[span_id] = indices


def _build_span_view(
    span_id: str,
    *,
    depth: int,
    events_by_span: Mapping[str, list[dict[str, Any]]],
    span_meta: Mapping[str, tuple[str | None, str]],
    children_by_parent: Mapping[str, list[str]],
    step_indices_by_span: Mapping[str, list[int]],
    include_raw_events: bool,
    tool_counts_agg: Counter[str],
    tool_errors_agg: Counter[str],
) -> _SpanView:
    span_events = events_by_span.get(span_id, [])
    step_indices = step_indices_by_span.get(span_id, [])
    parent_span_id, agent_name = span_meta.get(span_id, (None, 'unknown'))

    tool_step_by_call_id, model_step_by_call_id = _build_cross_links(span_events, step_indices)
    own_usage = _accumulate_usage(span_events)
    span_status = _compute_run_status(span_events)

    initial_system_prompt: str | None = None
    initial_tools: list[_ToolSchemaView] = []
    seen_message_ids: set[str] = set()
    reconstructed_messages: list[Any] = []
    previous_msg_count: int | None = None
    last_model_name: str | None = None
    last_system_text: str | None = None
    last_tools_raw: list[Any] = []
    last_state_json: str | None = None
    last_state_step: int | None = None

    steps: list[_StepView] = []
    models_used: list[str] = []
    own_model_calls = 0
    own_tool_calls = 0
    own_errors = 0
    child_usages: list[_TokenTotalsView] = [own_usage]
    total_subagents = 0

    for step_idx, event in zip(step_indices, span_events, strict=True):
        event_type = str(event.get('event_type') or 'unknown')
        payload = _as_mapping(event.get('payload'))
        raw_source = event if include_raw_events else _compact_raw_event(event)
        raw_event_json = _pretty_json(raw_source)

        if event_type == 'model_call':
            own_model_calls += 1
            req = _as_mapping(payload.get('request'))
            if initial_system_prompt is None and 'system_message' in req:
                initial_system_prompt = _extract_text_from_system_message(req.get('system_message'))
            if not initial_tools and isinstance(req.get('tools'), list) and req.get('tools'):
                initial_tools = _extract_tool_schemas(req.get('tools'))

            (
                step,
                seen_message_ids,
                reconstructed_messages,
                previous_msg_count,
                last_model_name,
                last_system_text,
                last_tools_raw,
            ) = _model_call_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                tool_step_by_call_id=tool_step_by_call_id,
                seen_message_ids=seen_message_ids,
                reconstructed_messages=reconstructed_messages,
                previous_msg_count=previous_msg_count,
                last_model_name=last_model_name,
                last_system_text=last_system_text,
                last_tools_raw=last_tools_raw,
                has_initial_system=initial_system_prompt is not None,
                has_initial_tools=bool(initial_tools),
                span_depth=depth,
            )
            if step.model_name and step.model_name not in models_used:
                models_used.append(step.model_name)
        elif event_type == 'tool_call':
            own_tool_calls += 1
            req = _as_mapping(payload.get('request'))
            call_id = str(req.get('id') or '')
            child_spans: list[_SpanView] = []
            if call_id:
                tool_anchor = f'{span_id}/{call_id}'
                for child_sid in children_by_parent.get(tool_anchor, ()):
                    child_view = _build_span_view(
                        child_sid,
                        depth=depth + 1,
                        events_by_span=events_by_span,
                        span_meta=span_meta,
                        children_by_parent=children_by_parent,
                        step_indices_by_span=step_indices_by_span,
                        include_raw_events=include_raw_events,
                        tool_counts_agg=tool_counts_agg,
                        tool_errors_agg=tool_errors_agg,
                    )
                    child_spans.append(child_view)
                    child_usages.append(child_view.usage)
                    total_subagents += 1 + child_view.subagent_count
                    own_model_calls += child_view.model_call_count
                    own_tool_calls += child_view.tool_call_count
                    own_errors += child_view.error_count
                    for m in child_view.models_used:
                        if m not in models_used:
                            models_used.append(m)

            step = _tool_call_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                model_step_by_call_id=model_step_by_call_id,
                child_spans=child_spans,
                span_depth=depth,
            )
            if step.tool_name:
                tool_counts_agg[step.tool_name] += 1
                if step.has_error:
                    tool_errors_agg[step.tool_name] += 1
        else:
            step = _lifecycle_step(
                step_idx=step_idx,
                event=event,
                payload=payload,
                raw_event_json=raw_event_json,
                include_raw_events=include_raw_events,
                tool_step_by_call_id=tool_step_by_call_id,
                seen_message_ids=seen_message_ids,
                span_depth=depth,
            )

        if step.state_json is not None:
            if step.state_json == last_state_json:
                step = replace(step, state_json=None, state_unchanged_since_step=last_state_step)
            else:
                last_state_json = step.state_json
                last_state_step = step_idx

        if step.has_error:
            own_errors += 1
        steps.append(step)

    started_at = str(span_events[0].get('started_at')) if span_events and span_events[0].get('started_at') else None
    ended_at = _event_ended_at(span_events[-1]) if span_events else None
    duration_display: str | None = None
    started_dt = _parse_iso_datetime(started_at)
    ended_dt = _parse_iso_datetime(ended_at)
    if started_dt is not None and ended_dt is not None:
        duration_display = _format_duration(max(0.0, (ended_dt - started_dt).total_seconds() * 1000.0))

    total_event_count = len(span_events) + sum(sub.event_count for step in steps for sub in step.child_spans)

    return _SpanView(
        span_id=span_id,
        parent_span_id=parent_span_id,
        agent=agent_name,
        depth=depth,
        status=span_status,
        started_at=started_at,
        ended_at=ended_at,
        duration_display=duration_display,
        models_used=models_used,
        model_call_count=own_model_calls,
        tool_call_count=own_tool_calls,
        subagent_count=total_subagents,
        error_count=own_errors,
        event_count=total_event_count,
        usage=_merge_token_totals(child_usages),
        initial_system_prompt=initial_system_prompt,
        initial_tools=initial_tools,
        steps=steps,
    )


def _build_template_context(
    run: TrajectoryRunSummary,
    events: list[dict[str, Any]],
    *,
    include_raw_events: bool,
) -> tuple[dict[str, Any], int, int, int, int | None]:
    events_by_span: dict[str, list[dict[str, Any]]] = {}
    span_meta: dict[str, tuple[str | None, str]] = {}
    children_by_parent: dict[str, list[str]] = {}

    for event in events:
        sid = str(event.get('span_id') or 'root')
        parent_raw = event.get('parent_span_id')
        parent_sid = str(parent_raw) if isinstance(parent_raw, str) and parent_raw else None
        agent_name = str(event.get('agent') or run.agent)
        events_by_span.setdefault(sid, []).append(event)
        if sid not in span_meta:
            span_meta[sid] = (parent_sid, agent_name)
            if parent_sid is not None:
                children_by_parent.setdefault(parent_sid, []).append(sid)

    step_counter = itertools.count(1)
    step_indices_by_span: dict[str, list[int]] = {}
    visited_spans: set[str] = set()

    if 'root' in events_by_span:
        _assign_step_indices(
            'root', events_by_span, children_by_parent, step_counter, step_indices_by_span, visited_spans
        )
    for child_sid in children_by_parent.get('root', ()):
        _assign_step_indices(
            child_sid, events_by_span, children_by_parent, step_counter, step_indices_by_span, visited_spans
        )
    for sid in events_by_span:
        if sid not in visited_spans:
            _assign_step_indices(
                sid, events_by_span, children_by_parent, step_counter, step_indices_by_span, visited_spans
            )

    tool_counts_agg: Counter[str] = Counter()
    tool_errors_agg: Counter[str] = Counter()

    root_span: _SpanView | None = None
    if 'root' in events_by_span:
        root_span = _build_span_view(
            'root',
            depth=0,
            events_by_span=events_by_span,
            span_meta=span_meta,
            children_by_parent=children_by_parent,
            step_indices_by_span=step_indices_by_span,
            include_raw_events=include_raw_events,
            tool_counts_agg=tool_counts_agg,
            tool_errors_agg=tool_errors_agg,
        )

    built_spans: set[str] = set()

    def _mark_built(span: _SpanView) -> None:
        built_spans.add(span.span_id)
        for st in span.steps:
            for sub in st.child_spans:
                _mark_built(sub)

    if root_span is not None:
        _mark_built(root_span)

    root_child_spans: list[_SpanView] = []
    for child_sid in children_by_parent.get('root', ()):
        if child_sid not in built_spans:
            view = _build_span_view(
                child_sid,
                depth=0 if root_span is None else 1,
                events_by_span=events_by_span,
                span_meta=span_meta,
                children_by_parent=children_by_parent,
                step_indices_by_span=step_indices_by_span,
                include_raw_events=include_raw_events,
                tool_counts_agg=tool_counts_agg,
                tool_errors_agg=tool_errors_agg,
            )
            root_child_spans.append(view)
            _mark_built(view)

    # Preserve any disconnected orphan spans rather than silently dropping recorded events.
    for sid in events_by_span:
        if sid not in built_spans:
            view = _build_span_view(
                sid,
                depth=0 if root_span is None else 1,
                events_by_span=events_by_span,
                span_meta=span_meta,
                children_by_parent=children_by_parent,
                step_indices_by_span=step_indices_by_span,
                include_raw_events=include_raw_events,
                tool_counts_agg=tool_counts_agg,
                tool_errors_agg=tool_errors_agg,
            )
            root_child_spans.append(view)
            _mark_built(view)

    if root_span is None and len(root_child_spans) == 1:
        root_span = root_child_spans[0]
        root_child_spans = []

    steps = root_span.steps if root_span is not None else []
    initial_system_prompt = root_span.initial_system_prompt if root_span is not None else None
    initial_tools = root_span.initial_tools if root_span is not None else []
    root_label = root_span.agent if root_span is not None else run.agent

    span_dom_ids: dict[str, str] = {}
    subagent_panels: list[_SpanPanelView] = []
    panel_counter = itertools.count(1)
    root_breadcrumb = [_BreadcrumbItem(view_id='root', label=root_label)]

    def _collect_span_children(
        span: _SpanView,
        parent_view_id: str,
        parent_breadcrumb: list[_BreadcrumbItem],
    ) -> None:
        for st in span.steps:
            step_label = f'#{st.index} {st.title}'
            for sub in st.child_spans:
                dom_id = f'span-{next(panel_counter)}'
                span_dom_ids[sub.span_id] = dom_id
                sub_breadcrumb = [
                    *parent_breadcrumb,
                    _BreadcrumbItem(view_id=parent_view_id, label=step_label, step_index=st.index),
                    _BreadcrumbItem(view_id=dom_id, label=sub.agent),
                ]
                subagent_panels.append(
                    _SpanPanelView(
                        dom_id=dom_id,
                        span=sub,
                        parent_view_id=parent_view_id,
                        parent_step_index=st.index,
                        parent_step_label=step_label,
                        breadcrumb=sub_breadcrumb,
                    )
                )
                _collect_span_children(sub, dom_id, sub_breadcrumb)

    if root_span is not None:
        span_dom_ids[root_span.span_id] = 'root'
        _collect_span_children(root_span, 'root', root_breadcrumb)

    for stage in root_child_spans:
        dom_id = f'span-{next(panel_counter)}'
        span_dom_ids[stage.span_id] = dom_id
        stage_breadcrumb = [
            *root_breadcrumb,
            _BreadcrumbItem(view_id=dom_id, label=stage.agent),
        ]
        subagent_panels.append(
            _SpanPanelView(
                dom_id=dom_id,
                span=stage,
                parent_view_id='root',
                parent_step_index=None,
                parent_step_label=None,
                breadcrumb=stage_breadcrumb,
            )
        )
        _collect_span_children(stage, dom_id, stage_breadcrumb)

    all_top_views = ([root_span] if root_span is not None else []) + root_child_spans
    usage_totals = _merge_token_totals([v.usage for v in all_top_views])
    models_used: list[str] = []
    for view in all_top_views:
        for model_name in view.models_used:
            if model_name not in models_used:
                models_used.append(model_name)

    model_call_count = sum(v.model_call_count for v in all_top_views)
    tool_call_count = sum(v.tool_call_count for v in all_top_views)
    error_count = sum(v.error_count for v in all_top_views)
    subagent_count = (root_span.subagent_count if root_span is not None else 0) + sum(
        1 + v.subagent_count for v in root_child_spans
    )

    if root_span is not None:
        exact_status = root_span.status
    elif root_child_spans and all(v.status == 'completed' for v in root_child_spans):
        exact_status = 'completed'
    elif any(v.status == 'failed' for v in root_child_spans):
        exact_status = 'failed'
    else:
        exact_status = _compute_run_status(events)

    started_at = str(events[0].get('started_at')) if events[0].get('started_at') else None
    ended_at = _event_ended_at(events[-1])
    started_dt = _parse_iso_datetime(started_at)
    ended_dt = _parse_iso_datetime(ended_at)
    total_duration: str | None = None
    if started_dt is not None and ended_dt is not None:
        total_duration = _format_duration(max(0.0, (ended_dt - started_dt).total_seconds() * 1000.0))

    tool_count_views = [
        _ToolCountView(name=name, count=count, error_count=tool_errors_agg.get(name, 0))
        for name, count in sorted(tool_counts_agg.items(), key=lambda item: (-item[1], item[0]))
    ]
    total_tokens = usage_totals.total_tokens if usage_totals.metered_calls > 0 else None

    context = {
        'run': run,
        'exact_status': exact_status,
        'started_at': started_at,
        'ended_at': ended_at,
        'total_duration': total_duration,
        'models_used': models_used,
        'model_call_count': model_call_count,
        'tool_call_count': tool_call_count,
        'subagent_count': subagent_count,
        'error_count': error_count,
        'event_count': len(events),
        'usage': usage_totals,
        'tool_counts': tool_count_views,
        'initial_system_prompt': initial_system_prompt,
        'initial_tools': initial_tools,
        'root_label': root_label,
        'steps': steps,
        'root_child_spans': root_child_spans,
        'span_dom_ids': span_dom_ids,
        'subagent_panels': subagent_panels,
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
    """Render one trajectory run's complete model, tool, and SubAgent tree to an HTML report."""
    events = load_trajectory_events(run.run_path)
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
