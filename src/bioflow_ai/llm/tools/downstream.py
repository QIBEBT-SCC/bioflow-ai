"""Workspace-First tools for the ``downstream-builder`` coding agent."""

import asyncio
import re
import shlex
import uuid
from pathlib import Path, PurePosixPath

from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from loguru import logger
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from bioflow_ai.core.config import get_settings
from bioflow_ai.core.paths import BUILTIN_PRESETS_DIR
from bioflow_ai.downstream_runtime.fingerprint import compute_workspace_revision
from bioflow_ai.downstream_runtime.graph_io import load_graph
from bioflow_ai.infrastructure.containers import ContainerCommandTimeoutError, ContainerMount, run_command_async
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.infrastructure.object_storage.files import ObjectStorageError
from bioflow_ai.llm.context import DownstreamBuilderContext
from bioflow_ai.llm.tools.apply_patch import apply_workspace_patch
from bioflow_ai.llm.tools.container import _format_timeout_notice, _resolve_timeout
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.agents.chat_attachment import (
    MAX_SOURCE_BYTES,
    ImagePreparationError,
    image_reference_content,
    upload_image,
)
from bioflow_ai.services.downstream.events import publish_downstream_event, publish_workspace_changed
from bioflow_ai.services.downstream.execution import ingest_run_result
from bioflow_ai.services.downstream.workspace import (
    DOWNSTREAM_PYTHON_IMAGE,
    build_downstream_mounts,
    refresh_synced_hash,
)
from bioflow_ai.utils.llm.truncation import truncate_output

_PATCH_PATH_RE = re.compile(r'^\*\*\* (?:Add File|Update File|Delete File|Move to):\s*(.+?)\s*$', re.MULTILINE)
_UV_MUTATE_RE = re.compile(r'(?:^|[;&|\s])uv\s+(?:add|remove|sync)\b')
_DS_RUN_RE = re.compile(r'(?:^|[;&|\s/])(?:bioflow-ds\s+run|[^\s]*cli\.py\s+run)\b')
_PROTECTED_TOP_DIRS = frozenset({'data', '.venv', '.cache', '.logs'})
_SIGNAL_EXIT_CODE_BASE = 128


def _validate_patch_targets(patch: str) -> str | None:
    for match in _PATCH_PATH_RE.finditer(patch):
        raw_path = match.group(1).strip()
        if not raw_path or '\\' in raw_path:
            return f'Invalid patch path `{raw_path}`: must be a relative POSIX path inside `/workspace`.'
        posix = PurePosixPath(raw_path)
        if posix.is_absolute() or '..' in posix.parts:
            return f'Patch path `{raw_path}` escapes `/workspace`.'
        parts = [part for part in posix.parts if part != '.']
        if not parts:
            return f'Invalid empty patch path `{raw_path}`.'
        if parts == ['AGENTS.md'] or parts[0] in _PROTECTED_TOP_DIRS:
            return f'Patch path `{raw_path}` targets a read-only or runtime-managed location.'
    return None


@tool('apply_patch', parse_docstring=True)
async def downstream_apply_patch(
    patch: str,
    runtime: ToolRuntime[DownstreamBuilderContext],
) -> str:
    """Edit UTF-8 downstream workspace files (``graph.toml``, ``src/*.py``, ``pyproject.toml``) via Codex patch.

    Patch format and rules:
    - Start with ``*** Begin Patch`` and finish with ``*** End Patch``, each on its own line.
    - Add: ``*** Add File: path``, followed by lines prefixed with ``+``.
    - Delete: ``*** Delete File: path``, without a content block.
    - Update: ``*** Update File: path``, followed by ``@@`` context hunks.
    - Paths must be relative to ``/workspace`` (e.g. ``graph.toml``, ``src/load_quant.py``).
    - Read-only or managed paths (``AGENTS.md``, ``data/...``, ``.venv/...``, ``.cache/...``, ``.logs/...``) are forbidden.

    Args:
        patch: Complete raw Codex-format patch text without Markdown code fences.
    """
    if err := _validate_patch_targets(patch):
        return f'Patch rejected: {err}'

    workspace = runtime.context.workspace_path
    try:
        result = await apply_workspace_patch(patch, workspace)
    except (OSError, RuntimeError, ValueError) as exc:
        return f'Patch failed: {exc}\nVerify paths and context lines before retrying.'

    wf_uid = uuid.UUID(runtime.context.downstream_workflow_uid)
    revision = await asyncio.to_thread(compute_workspace_revision, workspace)
    await asyncio.to_thread(publish_workspace_changed, wf_uid, revision, reason='agent_patch')
    return result


def _prepare_container_command(
    project_id: int,
    workspace: Path,
    command: str,
    ds_run_uid: str,
    index_url: str,
) -> tuple[list[ContainerMount], str, str]:
    graph, _ = load_graph(workspace)
    with Session(engine) as session:
        mounts, _ = build_downstream_mounts(
            session,
            project_id,
            workspace,
            graph=graph,
            include_runtime=True,
            include_uv=True,
        )
    agents_md = BUILTIN_PRESETS_DIR / 'downstream' / 'AGENTS.md'
    if agents_md.is_file():
        mounts.append(ContainerMount(source=str(agents_md.resolve()), target='/workspace/AGENTS.md', read_only=True))

    logs_dir = workspace / '.logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / '_run_result.json').unlink(missing_ok=True)
    (logs_dir / '_run_events.jsonl').unlink(missing_ok=True)

    prev_revision = compute_workspace_revision(workspace)
    env_prefix = ' '.join(
        [
            'export',
            f'PATH={shlex.quote("/opt/bioflow-ds/bin:/workspace/.venv/bin")}:$PATH',
            f'BIOFLOW_DS_RUN_UID={shlex.quote(ds_run_uid)}',
            f'UV_DEFAULT_INDEX={shlex.quote(index_url)}',
            'MPLBACKEND=Agg',
        ]
    )
    wrapped = f'{env_prefix}\n{command}'
    return mounts, wrapped, prev_revision


def _post_command_sync_and_ingest(
    workspace: Path,
    wf_uid: uuid.UUID,
    ds_run_uid: uuid.UUID,
    *,
    uv_mutated: bool,
    ds_ran: bool,
    exit_code: int | None,
    output: str,
    timed_out: bool,
    prev_revision: str,
) -> None:
    if uv_mutated and exit_code == 0:
        refresh_synced_hash(workspace)

    logs_dir = workspace / '.logs'
    has_run_artifacts = (logs_dir / '_run_result.json').is_file() or (logs_dir / '_run_events.jsonl').is_file()
    crashed_or_timed_out = timed_out or exit_code is None or exit_code < 0 or exit_code >= _SIGNAL_EXIT_CODE_BASE
    if has_run_artifacts or (ds_ran and crashed_or_timed_out):
        with Session(engine) as session, committing(session):
            run = ingest_run_result(
                session,
                ds_run_uid,
                workspace,
                exit_code=exit_code,
                container_output=output,
                timed_out=timed_out,
                keep_running=True,
            )
            publish_downstream_event(
                wf_uid,
                'agent_step_updated',
                {
                    'run_uid': str(ds_run_uid),
                    'workflow_uid': str(wf_uid),
                    'status': run.status.value,
                    'error_message': run.error_message,
                },
            )

    new_revision = compute_workspace_revision(workspace)
    if uv_mutated and exit_code == 0:
        publish_workspace_changed(wf_uid, new_revision, reason='agent_env_sync')
    elif has_run_artifacts or ds_ran:
        publish_workspace_changed(wf_uid, new_revision, reason='agent_run')
    elif new_revision != prev_revision:
        publish_workspace_changed(wf_uid, new_revision, reason='agent_command')


@tool('run_command', parse_docstring=True)
async def downstream_run_command(
    command: str,
    runtime: ToolRuntime[DownstreamBuilderContext],
    workdir: str = '/workspace',
    timeout: int | None = None,
) -> str:
    """Run shell commands inside the downstream Python 3.13 ``uv`` workspace container.

    ``/workspace`` is mounted read-write, ``data/`` is mounted read-only, and ``bioflow-ds``
    is available on ``PATH`` (``bioflow-ds validate``, ``bioflow-ds run <node_id>``,
    ``bioflow-ds run --from <node_id>``, ``bioflow-ds run --all``, ``bioflow-ds inspect <node_id>``).
    Use ``uv add <pkg>`` to install packages; never use ``pip`` or ``conda``.

    Args:
        command: Shell command to execute inside ``/workspace``.
        workdir: Container working directory (defaults to ``/workspace``).
        timeout: Optional timeout in seconds. Raise only when long statistical runs genuinely require more time.
    """
    timeout_cfg = get_settings().agent_command
    resolved_timeout, timeout_error = _resolve_timeout(
        timeout,
        default=timeout_cfg.CODING_DEFAULT_TIMEOUT,
        maximum=timeout_cfg.CODING_MAX_TIMEOUT,
    )
    if timeout_error is not None:
        return timeout_error

    workspace = runtime.context.workspace_path
    wf_uid = uuid.UUID(runtime.context.downstream_workflow_uid)
    ds_run_uid = uuid.UUID(runtime.context.downstream_run_uid)
    index_url = str(get_settings().code.PYTHON_INDEX_URL)
    uv_mutated = bool(_UV_MUTATE_RE.search(command))
    ds_ran = bool(_DS_RUN_RE.search(command))

    mounts, wrapped_command, prev_revision = await asyncio.to_thread(
        _prepare_container_command,
        runtime.context.project_id,
        workspace,
        command,
        runtime.context.downstream_run_uid,
        index_url,
    )

    timed_out = False
    code: int | None = None
    output = ''
    try:
        code, output = await run_command_async(
            DOWNSTREAM_PYTHON_IMAGE,
            mounts,
            wrapped_command,
            workdir,
            timeout=resolved_timeout,
        )
    except ContainerCommandTimeoutError as exc:
        timed_out = True
        output = exc.output
        try:
            await asyncio.to_thread(
                _post_command_sync_and_ingest,
                workspace,
                wf_uid,
                ds_run_uid,
                uv_mutated=uv_mutated,
                ds_ran=ds_ran,
                exit_code=None,
                output=output,
                timed_out=True,
                prev_revision=prev_revision,
            )
        except Exception:
            logger.exception('Failed to ingest timed-out downstream run step {}', ds_run_uid)
        return _format_timeout_notice(
            timeout=exc.timeout,
            maximum=timeout_cfg.CODING_MAX_TIMEOUT,
            partial_output=exc.output,
            mode='execution',
        )

    try:
        await asyncio.to_thread(
            _post_command_sync_and_ingest,
            workspace,
            wf_uid,
            ds_run_uid,
            uv_mutated=uv_mutated,
            ds_ran=ds_ran,
            exit_code=code,
            output=output,
            timed_out=timed_out,
            prev_revision=prev_revision,
        )
    except Exception:
        logger.exception('Failed post-command downstream sync/ingest for workflow {}', wf_uid)

    msgs: list[str] = []
    if code != 0:
        msgs.append(f'Exit code: {code}')
    if output.strip():
        if 'AGENTS.md' not in command:
            output = truncate_output(output)
        msgs.append(output)
    else:
        msgs.append('(no output)')
    return '\n'.join(msgs)


def _resolve_workspace_image(workspace_path: Path, path: str) -> Path:
    workspace = workspace_path.resolve()
    candidate = Path(path)
    if candidate.is_absolute():
        msg = 'Path must be relative to /workspace (for example, `outputs/volcano_deg.png`).'
        raise ImagePreparationError(msg)
    target = (workspace / candidate).resolve(strict=True)
    if not target.is_relative_to(workspace):
        msg = 'Image path escapes the downstream workspace.'
        raise ImagePreparationError(msg)
    if not target.is_file():
        msg = 'Selected image path is not a regular file.'
        raise ImagePreparationError(msg)
    return target


@tool('view_image', parse_docstring=True)
def downstream_view_image(
    path: str,
    runtime: ToolRuntime[DownstreamBuilderContext],
    page: int = 1,
) -> list[dict]:
    """View a generated plot image (e.g. ``outputs/volcano_deg.png``) inside ``/workspace``.

    Args:
        path: Relative image path inside ``/workspace``, such as ``outputs/volcano_deg.png``.
        page: One-based page index for multi-page TIFF images (defaults to 1).
    """
    try:
        target = _resolve_workspace_image(runtime.context.workspace_path, path)
        with target.open('rb') as stream:
            image = upload_image(stream.read(MAX_SOURCE_BYTES + 1), target.name, page)
        return [
            {'type': 'text', 'text': f'Workspace image snapshot: path={path}.'},
            *image_reference_content(image),
        ]
    except (ImagePreparationError, OSError, ValueError) as error:
        return [{'type': 'text', 'text': f'Unable to view image: {error}'}]
    except (ObjectStorageError, SQLAlchemyError):
        return [{'type': 'text', 'text': 'Unable to view image: image storage is unavailable. Try reading it again.'}]
