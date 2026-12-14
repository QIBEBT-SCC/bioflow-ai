"""Tools for interactive BioDB acquisition: local mount, unified container shell, download request, and save."""

import asyncio
import posixpath
import shutil
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from anyio import Path as AsyncPath
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, interrupt
from loguru import logger
from sqlalchemy.orm import Session

import bioflow_ai.crud.resource.bio_db as db_crud
from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.containers import (
    ContainerMount,
    inspect_command_container,
    remove_container,
    start_command_container,
    stop_command_container,
)
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.context import BioDbCreatorContext
from bioflow_ai.llm.middleware.frontend_progress import _with_task_namespace
from bioflow_ai.llm.states import BioDbAgentState, BioDbShellSession
from bioflow_ai.models.resource import BioDb
from bioflow_ai.schemas.tool_config import ImageConfig
from bioflow_ai.services.resource import bio_db as db_service
from bioflow_ai.services.tools import catalog as tool_catalog
from bioflow_ai.utils.file.paths import to_safe_path_segment
from bioflow_ai.utils.llm.artifacts import END_LOOP_ARTIFACT_KEY
from bioflow_ai.utils.llm.truncation import truncate_output

DEFAULT_DOWNLOAD_IMAGE = ImageConfig.from_str('docker.io/aye1032/biokit-download:2.0.0')
BIODB_SESSION_LABEL_KEY = 'bioflow.biodb_session'

_INSPECT_MOUNT_DIR = '/data/db_inspect'
_DOWNLOAD_MOUNT_DIR = '/data/db'
_PROBE_WORKDIR = '/tmp'  # noqa: S108 - ephemeral container workdir for remote metadata probes
_INITIAL_POLL_DELAY = 0.2
_POLL_INTERVAL = 1.0
_PROGRESS_START_DELAY = 3.0
_PROGRESS_EMIT_INTERVAL = 5.0
_PROGRESS_BYTE_STEP = 10 * 1024 * 1024  # 10 MB
_LOG_TAIL_CHARS = 4000


def _resolve_image_or_error(
    image_ref: str | None,
    *,
    fallback: ImageConfig = DEFAULT_DOWNLOAD_IMAGE,
) -> tuple[ImageConfig, str | None, str]:
    ref = (image_ref or '').strip()
    if not ref:
        return fallback, None, fallback.get_image()

    with Session(engine) as session:
        tool_image = tool_catalog.resolve_image_reference(session, ref)

    if tool_image is None:
        return (
            fallback,
            f'No local image matches `{ref}`. Call `search_local_image` and pass an exact `<image_ref>`, or omit `image_ref` to use the default download image.',
            fallback.get_image(),
        )
    return tool_image.image, None, tool_image.image.get_image()


def _under(path: str, root: str) -> bool:
    return path == root or path.startswith(f'{root}/')


def _resolve_shell_workdir(
    workdir: str | None,
    *,
    default_dir: str,
    allowed_roots: tuple[str, ...],
    has_local_mount: bool,
) -> tuple[str, str | None]:
    if not workdir:
        return default_dir, None
    if '\\' in workdir or '\x00' in workdir:
        return default_dir, f'Invalid workdir: {workdir!r}'
    normalized = posixpath.normpath(posixpath.join(default_dir, workdir))
    if not has_local_mount and _under(normalized, _INSPECT_MOUNT_DIR):
        return default_dir, f'{_INSPECT_MOUNT_DIR} is not mounted. Call `mount_local_path` first.'
    if not any(_under(normalized, root) for root in allowed_roots):
        return default_dir, f'Working directory must stay inside {" or ".join(allowed_roots)}: {workdir}'
    return normalized, None


def _format_shell_output(image_label: str, code: int, output: str) -> str:
    status = 'successfully' if code == 0 else f'with exit code {code}'
    clean = output.strip()
    if clean:
        truncated = truncate_output(clean)
        return (
            f'[Image: {image_label}]\n{truncated}'
            if code == 0
            else f'[Image: {image_label}]\nCommand finished {status}.\n\n{truncated}'
        )
    return f'[Image: {image_label}]\nCommand finished {status}. No output.'


def _tool_command(
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    content: str,
    *,
    artifact: dict[str, Any] | None = None,
    **updates: Any,
) -> Command:
    return Command(
        update={
            'messages': [ToolMessage(content=content, tool_call_id=runtime.tool_call_id, artifact=artifact)],
            **updates,
        }
    )


def validate_local_biodb_path(raw_path: str) -> Path:
    """Check that a user-supplied host path is an existing absolute file or directory."""
    path = Path(raw_path.strip()).expanduser()
    if not path.is_absolute():
        msg = f'Path must be an absolute path on the host: {raw_path}'
        raise ValueError(msg)
    if not (path.is_dir() or path.is_file()):
        msg = f'Path does not exist on the host: {raw_path}'
        raise ValueError(msg)
    return path.resolve()


async def _build_local_mount(raw_path: str) -> tuple[ContainerMount | None, str | None]:
    if not raw_path:
        return None, None
    try:
        resolved = await asyncio.to_thread(validate_local_biodb_path, raw_path)
    except ValueError as exc:
        return None, f'Mounted local path is no longer valid ({exc}). Call `mount_local_path` with a valid path.'

    if await AsyncPath(resolved).is_file():
        return ContainerMount(
            source=str(resolved), target=f'{_INSPECT_MOUNT_DIR}/{resolved.name}', read_only=True
        ), None
    return ContainerMount(source=str(resolved), target=_INSPECT_MOUNT_DIR, read_only=True), None


@tool(parse_docstring=True)
async def mount_local_path(
    host_path: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
) -> Command | str:
    """Mount a host file or directory read-only at `/data/db_inspect` for inspection via `shell`.

    Args:
        host_path: Absolute host path provided by the user.
    """
    try:
        resolved = await asyncio.to_thread(validate_local_biodb_path, host_path)
    except ValueError as exc:
        return f'Local path validation failed: {exc}'

    is_file = await AsyncPath(resolved).is_file()
    target = f'{_INSPECT_MOUNT_DIR}/{resolved.name}' if is_file else _INSPECT_MOUNT_DIR
    kind = 'file' if is_file else 'directory'
    return _tool_command(
        runtime,
        f'Mounted host {kind} `{resolved}` read-only at `{target}`. Use `shell` to inspect it.',
        local_mount_path=str(resolved),
    )


def _emit_shell_progress(
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    *,
    tool_name: str,
    command: str,
    subject: str | None,
    bytes_written: int,
    elapsed_seconds: int,
    log_tail: str,
) -> None:
    payload: dict[str, Any] = {
        'agent_tool': {
            'tool_call_id': runtime.tool_call_id,
            'status': 'running',
            'tool': tool_name,
            'command': command,
            'bytes_written': bytes_written,
            'elapsed_seconds': elapsed_seconds,
            'log_tail': log_tail[-_LOG_TAIL_CHARS:],
        }
    }
    if subject:
        payload['agent_tool']['subject'] = subject
    with suppress(Exception):
        runtime.stream_writer(_with_task_namespace(payload, runtime.config))


def _updated_sessions(
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    *,
    upsert: tuple[str, BioDbShellSession] | None = None,
    remove_id: str | None = None,
) -> dict[str, BioDbShellSession]:
    sessions = dict(runtime.state.get('shell_sessions') or {})
    if remove_id is not None:
        sessions.pop(remove_id, None)
    if upsert is not None:
        sessions[upsert[0]] = upsert[1]
    return sessions


def _yield_shell_session(
    *,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    session_id: str,
    container_id: str,
    command: str,
    image_label: str,
    started_at: float,
    reason: str,
    log_tail: str,
) -> Command:
    sessions = _updated_sessions(
        runtime,
        upsert=(
            session_id,
            BioDbShellSession(
                container_id=container_id,
                command=command,
                image=image_label,
                started_at=started_at,
            ),
        ),
    )
    tail_preview = truncate_output(log_tail) if log_tail.strip() else '(no output yet)'
    return _tool_command(
        runtime,
        f'[Image: {image_label}]\n{reason}\n\nRecent output:\n{tail_preview}',
        shell_sessions=sessions,
    )


async def _watch_container_session(
    *,
    session_id: str,
    container_id: str,
    command: str,
    image_label: str,
    started_at: float,
    staging_path: Path,
    progress_tool: str,
    progress_subject: str | None,
    progress_delay: float,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
) -> Command:
    shell_cfg = get_settings().worker.agent.shell
    stall_timeout = shell_cfg.DOWNLOAD_STALL_TIMEOUT
    no_write_timeout = shell_cfg.DOWNLOAD_NO_WRITE_TIMEOUT
    watch_start = time.monotonic()
    last_activity = watch_start
    last_write_activity = watch_start
    last_emit = 0.0
    last_emitted_bytes = -1
    last_emitted_log = ''

    last_bytes = await asyncio.to_thread(db_service.dir_byte_size, staging_path)
    last_log_tail = ''
    first_poll = True

    try:
        while True:
            sleep_for = _INITIAL_POLL_DELAY if first_poll else _POLL_INTERVAL
            first_poll = False
            await asyncio.sleep(sleep_for)

            snapshot = await asyncio.to_thread(inspect_command_container, container_id)
            bytes_written = await asyncio.to_thread(db_service.dir_byte_size, staging_path)
            now = time.monotonic()
            elapsed_seconds = max(0, int(time.time() - started_at))

            if snapshot.status == 'exited':
                await asyncio.to_thread(remove_container, container_id)
                sessions = _updated_sessions(runtime, remove_id=session_id)
                code = snapshot.exit_code if snapshot.exit_code is not None else -1
                return _tool_command(
                    runtime,
                    _format_shell_output(image_label, code, snapshot.log_tail),
                    shell_sessions=sessions,
                )

            if snapshot.status == 'missing':
                sessions = _updated_sessions(runtime, remove_id=session_id)
                return _tool_command(
                    runtime,
                    f'[Image: {image_label}]\nContainer session `{session_id}` disappeared unexpectedly.',
                    shell_sessions=sessions,
                )

            if bytes_written != last_bytes:
                last_bytes = bytes_written
                last_write_activity = now
                last_activity = now

            if snapshot.log_tail != last_log_tail:
                last_log_tail = snapshot.log_tail
                last_activity = now

            if now - last_activity >= stall_timeout:
                reason = (
                    f'Command is still running with session_id `{session_id}`, but showed no new log output or '
                    f'`/data/db` disk growth for {stall_timeout}s (elapsed: {elapsed_seconds}s, '
                    f'`/data/db` size: {db_service.format_byte_size(bytes_written)}).\n'
                    f'Call `wait_shell(session_id="{session_id}")` if it is quietly extracting/computing, '
                    f'or `stop_shell(session_id="{session_id}")` to terminate it.'
                )
                return _yield_shell_session(
                    runtime=runtime,
                    session_id=session_id,
                    container_id=container_id,
                    command=command,
                    image_label=image_label,
                    started_at=started_at,
                    reason=reason,
                    log_tail=snapshot.log_tail,
                )

            if now - last_write_activity >= no_write_timeout:
                reason = (
                    f'Command is still running with session_id `{session_id}` and printing logs, '
                    f'but `/data/db` showed no disk growth for {no_write_timeout}s (elapsed: {elapsed_seconds}s, '
                    f'`/data/db` size: {db_service.format_byte_size(bytes_written)}).\n'
                    f'Inspect the output below for retry/error loops: call `stop_shell(session_id="{session_id}")` '
                    f'to abort and switch strategy, or `wait_shell(session_id="{session_id}")` if it is legitimately verifying/listing.'
                )
                return _yield_shell_session(
                    runtime=runtime,
                    session_id=session_id,
                    container_id=container_id,
                    command=command,
                    image_label=image_label,
                    started_at=started_at,
                    reason=reason,
                    log_tail=snapshot.log_tail,
                )

            if now - watch_start >= progress_delay:
                should_emit = (
                    last_emit == 0.0
                    or (
                        bytes_written - last_emitted_bytes >= _PROGRESS_BYTE_STEP
                        and now - last_emit >= _PROGRESS_EMIT_INTERVAL
                    )
                    or (snapshot.log_tail != last_emitted_log and now - last_emit >= _PROGRESS_EMIT_INTERVAL)
                    or (now - last_emit >= _PROGRESS_EMIT_INTERVAL * 3)
                )
                if should_emit:
                    _emit_shell_progress(
                        runtime,
                        tool_name=progress_tool,
                        command=command,
                        subject=progress_subject,
                        bytes_written=bytes_written,
                        elapsed_seconds=elapsed_seconds,
                        log_tail=snapshot.log_tail,
                    )
                    last_emit = now
                    last_emitted_bytes = bytes_written
                    last_emitted_log = snapshot.log_tail
    except asyncio.CancelledError:
        with suppress(Exception):
            await asyncio.to_thread(stop_command_container, container_id)
        raise


@tool('shell', parse_docstring=True)
async def biodb_shell(
    command: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    *,
    image_ref: str | None = None,
    workdir: str | None = None,
) -> Command | str:
    """Run a POSIX command inside a container with `/data/db` mounted rw (and `/data/db_inspect` ro if mounted).

    While the command actively writes `/data/db` bytes, `shell` blocks until completion and streams live progress.
    If it stalls without logs/writes or prints logs for too long without `/data/db` growth, `shell` yields a
    `session_id` while keeping the container alive for `wait_shell` or `stop_shell`.

    Args:
        command: POSIX shell command to execute.
        image_ref: Optional exact `<image_ref>` from `search_local_image`; omit to use the default download image.
        workdir: Optional working directory (`/data/db`, `/data/db_inspect` when mounted, or `/tmp`).
    """
    staging_dir = runtime.context.staging_dir
    if not staging_dir:
        return 'Missing staging directory in runtime context.'
    staging_path = Path(staging_dir)
    await asyncio.to_thread(staging_path.mkdir, parents=True, exist_ok=True)

    local_mount, mount_err = await _build_local_mount(str(runtime.state.get('local_mount_path') or ''))
    if mount_err is not None:
        return mount_err

    approved = bool(runtime.state.get('download_approved'))
    default_dir = _INSPECT_MOUNT_DIR if local_mount is not None and not approved else _DOWNLOAD_MOUNT_DIR
    allowed_roots = (
        (_DOWNLOAD_MOUNT_DIR, _INSPECT_MOUNT_DIR, _PROBE_WORKDIR)
        if local_mount is not None
        else (_DOWNLOAD_MOUNT_DIR, _PROBE_WORKDIR)
    )
    cwd, dir_err = _resolve_shell_workdir(
        workdir,
        default_dir=default_dir,
        allowed_roots=allowed_roots,
        has_local_mount=local_mount is not None,
    )
    if dir_err is not None:
        return dir_err

    default_image = str(runtime.state.get('default_image') or '')
    fallback_image = ImageConfig.from_str(default_image) if default_image else DEFAULT_DOWNLOAD_IMAGE
    image_cfg, image_err, image_label = _resolve_image_or_error(image_ref, fallback=fallback_image)
    if image_err is not None:
        return image_err

    mounts = [ContainerMount(source=staging_dir, target=_DOWNLOAD_MOUNT_DIR, read_only=False)]
    if local_mount is not None:
        mounts.append(local_mount)

    labels = {BIODB_SESSION_LABEL_KEY: runtime.context.session_label} if runtime.context.session_label else None
    container_id = await asyncio.to_thread(
        start_command_container,
        image_cfg,
        mounts,
        command,
        cwd,
        labels=labels,
    )
    session_id = uuid.uuid4().hex[:8]
    progress_tool = 'biodb_download_command' if approved else 'container_command'
    progress_subject = (image_ref or '').strip() or None

    return await _watch_container_session(
        session_id=session_id,
        container_id=container_id,
        command=command,
        image_label=image_label,
        started_at=time.time(),
        staging_path=staging_path,
        progress_tool=progress_tool,
        progress_subject=progress_subject,
        progress_delay=_PROGRESS_START_DELAY,
        runtime=runtime,
    )


@tool(parse_docstring=True)
async def wait_shell(
    session_id: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
) -> Command | str:
    """Continue waiting for a yielded `shell` session until completion or the next stall check.

    Args:
        session_id: Active session ID returned by `shell` or shown in the status bar.
    """
    clean_id = session_id.strip()
    sessions = runtime.state.get('shell_sessions') or {}
    session = sessions.get(clean_id)
    if not session:
        return f'No active shell session matches `{clean_id}`.'

    staging_dir = runtime.context.staging_dir
    if not staging_dir:
        return 'Missing staging directory in runtime context.'
    staging_path = Path(staging_dir)

    return await _watch_container_session(
        session_id=clean_id,
        container_id=session['container_id'],
        command=session['command'],
        image_label=session['image'],
        started_at=session['started_at'],
        staging_path=staging_path,
        progress_tool='biodb_wait_shell',
        progress_subject=clean_id,
        progress_delay=0.0,
        runtime=runtime,
    )


@tool(parse_docstring=True)
async def stop_shell(
    session_id: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
) -> Command | str:
    """Force-kill and remove a running `shell` container session and return its last output.

    Args:
        session_id: Active session ID returned by `shell` or shown in the status bar.
    """
    clean_id = session_id.strip()
    sessions = runtime.state.get('shell_sessions') or {}
    session = sessions.get(clean_id)
    if not session:
        return f'No active shell session matches `{clean_id}`.'

    output = await asyncio.to_thread(stop_command_container, session['container_id'])
    updated = _updated_sessions(runtime, remove_id=clean_id)
    tail = truncate_output(output) if output.strip() else 'No output captured.'
    return _tool_command(
        runtime,
        f'[Image: {session["image"]}]\nStopped and removed shell session `{clean_id}`.\n\n{tail}',
        shell_sessions=updated,
    )


@tool(parse_docstring=True)
def request_download(
    name: str,
    description: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    estimated_download_size: str = '',
    estimated_disk_size: str = '',
    source_urls: list[str] | None = None,
    download_strategy: str = '',
    image_ref: str = '',
) -> Command:
    """Request user approval to download and prepare a new biological database into `/data/db`.

    Args:
        name: Concise, unique database name for BioDB.
        description: Clear functional description including version/release, scope/organism, and consuming tools.
        estimated_download_size: Human-readable download transfer size (e.g., "~8.2 GB").
        estimated_disk_size: Human-readable disk footprint after extraction/indexing.
        source_urls: Verified official URLs or repository identifiers.
        download_strategy: Concise step-by-step summary of download, extraction, directory layout, and verification.
        image_ref: Exact `<image_ref>` from `search_local_image`, or empty string for default `biokit-download:2.0.0`.
    """
    if active_sessions := runtime.state.get('shell_sessions'):
        return _tool_command(
            runtime,
            f'Cannot request download while shell sessions are still running ({", ".join(active_sessions)}). '
            'Finish them with `wait_shell` or terminate them with `stop_shell` first.',
        )

    clean_name = name.strip()
    if not clean_name:
        return _tool_command(runtime, 'Database name must not be empty.')

    with Session(engine) as session:
        if db_crud.get_by_name(session, clean_name) is not None:
            return _tool_command(
                runtime,
                f'A database named "{clean_name}" already exists in BioDB. Choose a unique name (e.g. include version or variant).',
            )

    if runtime.state.get('download_approved'):
        return _tool_command(
            runtime,
            'Download is already approved. `/data/db` is ready; continue downloading and call `save_biodb` when ready.',
        )

    _, image_err, image_display = _resolve_image_or_error(image_ref)
    if image_err is not None:
        return _tool_command(runtime, image_err)

    bio_db_root = Path(get_settings().persistent.storage.BIO_DB_PATH).expanduser().absolute()
    bio_db_root.mkdir(parents=True, exist_ok=True)
    disk_free = db_service.format_byte_size(shutil.disk_usage(bio_db_root).free)

    clean_desc = description.strip()
    cleaned_urls = [url.strip() for url in (source_urls or []) if url.strip()]
    clean_download_size = estimated_download_size.strip() or 'Unknown'
    clean_disk_size = estimated_disk_size.strip() or 'Unknown'
    clean_strategy = download_strategy.strip()

    if not runtime.context.auto_approve:
        approval = interrupt(
            {
                'kind': 'biodb_download_approval',
                'name': clean_name,
                'description': clean_desc,
                'estimated_download_size': clean_download_size,
                'estimated_disk_size': clean_disk_size,
                'disk_free': disk_free,
                'source_urls': cleaned_urls,
                'download_strategy': clean_strategy,
                'image': image_display,
                'target_root': str(bio_db_root),
            }
        )
        if approval is not True:
            feedback = '' if isinstance(approval, bool) else str(approval).strip()
            return _tool_command(
                runtime,
                f'User did not approve downloading "{clean_name}". Feedback: "{feedback or "(no feedback)"}"',
            )

    staging_dir = runtime.context.staging_dir
    if not staging_dir:
        msg = 'Missing staging directory in runtime context for approved BioDB download.'
        raise RuntimeError(msg)
    Path(staging_dir).mkdir(parents=True, exist_ok=True)

    return _tool_command(
        runtime,
        f'User approved downloading "{clean_name}". Writable staging directory is mounted at `/data/db` '
        f'(default image: {image_display}). Proceed with downloading, verifying, and calling `save_biodb`.',
        download_approved=True,
        planned_description=clean_desc,
        default_image=image_display,
    )


def _format_saved_db_xml(header: str, new_db: BioDb, verification_summary: str = '') -> str:
    clean_verification = verification_summary.strip()
    return (
        f'{header}\n'
        f'<db id="{new_db.id}">\n'
        f'  <name>{new_db.name}</name>\n'
        f'  <description>{new_db.description or ""}</description>\n'
        f'  <path>{new_db.path}</path>\n'
        f'  <size>{new_db.size or ""}</size>\n'
        + (f'  <verification>{clean_verification}</verification>\n' if clean_verification else '')
        + '</db>'
    )


def _commit_saved_biodb(
    session: Session,
    *,
    new_db: BioDb,
    staging_path: Path,
    bio_db_root: Path,
) -> None:
    db_crud.insert(session, new_db)
    target_dir = bio_db_root / f'{new_db.id}_{to_safe_path_segment(new_db.name)}'
    if target_dir.exists():
        if target_dir.is_dir() and not any(target_dir.iterdir()):
            target_dir.rmdir()
        else:
            msg = f'Target BioDB directory already exists and is non-empty: {target_dir}'
            raise FileExistsError(msg)
    shutil.move(str(staging_path), str(target_dir))
    new_db.path = str(target_dir)
    new_db.size = db_service.compute_path_size(target_dir)
    session.commit()
    session.refresh(new_db)


@tool(parse_docstring=True)
def save_biodb(
    name: str,
    description: str,
    runtime: ToolRuntime[BioDbCreatorContext, BioDbAgentState],
    path: str | None = None,
    last_update: str | None = None,
    verification_summary: str = '',
) -> Command:
    """Save a verified BioDB into the platform database: either an existing local `path` or the downloaded `/data/db` staging directory.

    Args:
        name: Concise, unique database name.
        description: Clear database description (version/release, scope/organism, consuming tools, file layout).
        path: Verified host path mounted and inspected via `mount_local_path` + `shell` when registering an existing database; omit or pass null when saving the downloaded `/data/db` directory.
        last_update: Optional release version or date string.
        verification_summary: Brief summary of verified files on disk or in `/data/db`.
    """
    if active_sessions := runtime.state.get('shell_sessions'):
        return _tool_command(
            runtime,
            f'Cannot save BioDB while shell sessions are still running ({", ".join(active_sessions)}). '
            'Finish them with `wait_shell` or terminate them with `stop_shell` first.',
        )

    clean_name = name.strip()
    if not clean_name:
        return _tool_command(runtime, 'Database name must not be empty.')

    with Session(engine) as session:
        if db_crud.get_by_name(session, clean_name) is not None:
            return _tool_command(
                runtime,
                f'A database named "{clean_name}" already exists in BioDB. Choose a unique name and call `save_biodb` again.',
            )

    clean_desc = description.strip()
    clean_update = (last_update.strip() or None) if last_update else None
    clean_summary = verification_summary.strip()
    clean_path = (path or '').strip()

    if clean_path:
        try:
            resolved = validate_local_biodb_path(clean_path)
        except ValueError as exc:
            return _tool_command(runtime, f'Cannot save local database: {exc}')

        size = db_service.compute_path_size(resolved) or 'Unknown'
        if not runtime.context.auto_approve:
            approval = interrupt(
                {
                    'kind': 'biodb_download_approval',
                    'name': clean_name,
                    'description': clean_desc,
                    'path': str(resolved),
                    'size': size,
                    'last_update': clean_update,
                    'verification_summary': clean_summary,
                }
            )
            if approval is not True:
                feedback = '' if isinstance(approval, bool) else str(approval).strip()
                return _tool_command(
                    runtime,
                    f'User did not approve registering "{clean_name}". Feedback: "{feedback or "(no feedback)"}"',
                )

        with Session(engine) as session:
            new_db = BioDb(
                name=clean_name,
                description=clean_desc or None,
                path=str(resolved),
                size=size,
                last_update=clean_update,
            )
            new_db = db_service.create_bio_db(session, new_db)
            content = _format_saved_db_xml(
                'Registered existing local biological database:',
                new_db,
                clean_summary,
            )
            return _tool_command(
                runtime,
                content,
                artifact={'db_id': new_db.id, 'path': new_db.path, END_LOOP_ARTIFACT_KEY: True},
            )

    if not runtime.state.get('download_approved') or not runtime.context.staging_dir:
        return _tool_command(
            runtime,
            'Cannot save downloaded BioDB before download approval. Call `request_download` first, or pass `path` for an existing local database.',
        )

    staging_path = Path(runtime.context.staging_dir)
    if not staging_path.is_dir():
        return _tool_command(runtime, 'Staging directory does not exist.')
    try:
        next(staging_path.iterdir())
    except StopIteration:
        return _tool_command(
            runtime,
            'Staging directory `/data/db` is empty. Download and verify the database before calling `save_biodb`.',
        )

    bio_db_root = Path(get_settings().persistent.storage.BIO_DB_PATH).expanduser().absolute()
    bio_db_root.mkdir(parents=True, exist_ok=True)
    effective_desc = clean_desc or str(runtime.state.get('planned_description') or '')

    with Session(engine) as session:
        if db_crud.get_by_name(session, clean_name) is not None:
            return _tool_command(
                runtime,
                f'A database named "{clean_name}" already exists in BioDB. Choose a unique name and call `save_biodb` again.',
            )

        new_db = BioDb(
            name=clean_name,
            description=effective_desc or None,
            path=str(staging_path),
            size=None,
            last_update=clean_update,
        )
        try:
            _commit_saved_biodb(session, new_db=new_db, staging_path=staging_path, bio_db_root=bio_db_root)
        except Exception as exc:
            session.rollback()
            logger.exception('Failed to save BioDB "{}"', clean_name)
            return _tool_command(runtime, f'Failed to save BioDB "{clean_name}": {exc}')

        content = _format_saved_db_xml(
            'Biological database downloaded, verified, and registered:',
            new_db,
            clean_summary,
        )
        return _tool_command(
            runtime,
            content,
            artifact={'db_id': new_db.id, 'path': new_db.path, END_LOOP_ARTIFACT_KEY: True},
        )
