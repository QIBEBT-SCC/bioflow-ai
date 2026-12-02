"""Workspace lifecycle, uv environment sync, and read-only data/ mounting for downstream workflows."""

import json
import shlex
import shutil
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

import bioflow_ai.crud.project_file_mapping as project_file_mapping_crud
from bioflow_ai import downstream_runtime
from bioflow_ai.core.config import get_settings
from bioflow_ai.downstream_runtime.fingerprint import atomic_write_text, compute_env_hash
from bioflow_ai.downstream_runtime.models import AvailableInputInfo, GraphSpec
from bioflow_ai.infrastructure.containers import ContainerMount, run_command
from bioflow_ai.infrastructure.containers.mount_paths import build_uv_mounts
from bioflow_ai.schemas.downstream import (
    AvailableInputsResponse,
    AvailableProjectFile,
    AvailableSampleCollection,
)
from bioflow_ai.schemas.tool_config import ImageConfig
from bioflow_ai.services.resource.collections import collection_has_entries, project_collections_root

DOWNSTREAM_PYTHON_IMAGE = ImageConfig.from_str('docker.io/aye1032/biokit-coding:3.13-1.0.0')
DEFAULT_RUNTIME_DEPENDENCIES: tuple[str, ...] = ('polars', 'matplotlib', 'pyarrow', 'loguru')
DEFAULT_DEV_DEPENDENCIES: tuple[str, ...] = ('ruff', 'ty')

_DEFAULT_PYPROJECT_TOML = """[project]
name = "downstream-workflow"
version = "0.1.0"
description = "BioFlowAI downstream analysis workflow"
requires-python = ">=3.13"
dependencies = [
    "polars",
    "matplotlib",
    "pyarrow",
    "loguru",
]

[dependency-groups]
dev = [
    "ruff",
    "ty",
]
"""


def downstream_workspace_dir(project_id: int, workflow_uid: uuid.UUID) -> Path:
    """Return the persistent host workspace directory for one downstream workflow."""
    storage_root = Path(get_settings().persistent.storage.STORAGE_PATH).absolute()
    return storage_root / 'proj' / str(project_id) / 'downstream' / str(workflow_uid)


def downstream_runtime_host_dir() -> Path:
    """Return the host directory of the zero-dependency ``downstream_runtime`` package."""
    return Path(downstream_runtime.__file__).resolve().parent


def _synced_hash_file(workspace: Path) -> Path:
    return workspace / '.venv' / '.synced_hash'


def needs_env_sync(workspace: Path) -> bool:
    """Return whether ``uv sync`` must run before executing nodes in ``workspace``."""
    venv_python = workspace / '.venv' / 'bin' / 'python'
    hash_file = _synced_hash_file(workspace)
    if not venv_python.exists() or not hash_file.is_file():
        return True
    recorded = hash_file.read_text(encoding='utf-8').strip()
    return recorded != compute_env_hash(workspace)


def refresh_synced_hash(workspace: Path) -> str:
    """Persist the current environment lock hash into ``.venv/.synced_hash``."""
    env_hash = compute_env_hash(workspace)
    hash_file = _synced_hash_file(workspace)
    if (workspace / '.venv').is_dir():
        atomic_write_text(hash_file, env_hash + '\n')
    return env_hash


def _uv_sync_command(index_url: str, *, include_init: bool = False) -> str:
    add_cmd = ['uv', 'add', '--no-sync', '--default-index', index_url]
    commands: list[str] = []
    if include_init:
        commands.extend(
            [
                'uv init --app --no-package --vcs none --python "3.13"',
                shlex.join([*add_cmd, '--', *DEFAULT_RUNTIME_DEPENDENCIES]),
                shlex.join([*add_cmd, '--dev', '--', *DEFAULT_DEV_DEPENDENCIES]),
            ]
        )
    commands.append(shlex.join(['uv', 'sync', '--default-index', index_url]))
    return ' && '.join(commands)


def init_downstream_workspace(workspace: Path, *, sync_env: bool = True) -> tuple[int, str]:
    """Initialize a standard Python 3.13 ``uv`` workspace for a downstream workflow."""
    workspace.mkdir(parents=True, exist_ok=True)
    for subdir in ('src', '.cache', 'outputs', '.logs'):
        (workspace / subdir).mkdir(parents=True, exist_ok=True)

    graph_path = workspace / 'graph.toml'
    if not graph_path.exists():
        graph_path.write_text('', encoding='utf-8')

    log_path = workspace / '.logs' / '00_env_sync.log'
    if not sync_env:
        pyproject_path = workspace / 'pyproject.toml'
        if not pyproject_path.exists():
            pyproject_path.write_text(_DEFAULT_PYPROJECT_TOML, encoding='utf-8')
        log_path.write_text('Initialized downstream workspace (deferred uv sync).\n', encoding='utf-8')
        return 0, ''

    index_url = str(get_settings().code.PYTHON_INDEX_URL)
    mounts = [
        ContainerMount(source=str(workspace.resolve()), target='/workspace', read_only=False),
        *build_uv_mounts(),
    ]
    command = _uv_sync_command(index_url, include_init=True)
    status, output = run_command(DOWNSTREAM_PYTHON_IMAGE, mounts, command, workdir='/workspace')
    log_path.write_text(output, encoding='utf-8')

    main_py = workspace / 'main.py'
    if main_py.is_file():
        main_py.unlink()

    if status != 0:
        msg = f'Downstream uv workspace initialization failed (exit {status}):\n{output}'
        raise RuntimeError(msg)

    refresh_synced_hash(workspace)
    return status, output


def sync_downstream_env(workspace: Path, *, force: bool = False) -> tuple[bool, str, str]:
    """Sync the workflow's global ``.venv`` when ``uv.lock``/``pyproject.toml`` changed."""
    (workspace / '.logs').mkdir(parents=True, exist_ok=True)
    log_path = workspace / '.logs' / '00_env_sync.log'
    if not force and not needs_env_sync(workspace):
        env_hash = compute_env_hash(workspace)
        existing_log = log_path.read_text(encoding='utf-8') if log_path.is_file() else 'Environment already in sync.\n'
        return False, env_hash, existing_log

    index_url = str(get_settings().code.PYTHON_INDEX_URL)
    mounts = [
        ContainerMount(source=str(workspace.resolve()), target='/workspace', read_only=False),
        *build_uv_mounts(),
    ]
    command = _uv_sync_command(index_url, include_init=False)
    status, output = run_command(DOWNSTREAM_PYTHON_IMAGE, mounts, command, workdir='/workspace')
    log_path.write_text(output, encoding='utf-8')
    if status != 0:
        msg = f'Downstream uv sync failed (exit {status}):\n{output}'
        raise RuntimeError(msg)

    env_hash = refresh_synced_hash(workspace)
    return True, env_hash, output


def list_available_inputs(session: Session, project_id: int) -> AvailableInputsResponse:
    """List materialized ``sample_mark`` collections, non-prefix dynamic ``project_mark``, and static files."""
    sample_collections: list[AvailableSampleCollection] = []
    collections_root = project_collections_root(project_id)
    if collections_root.is_dir():
        for entry in sorted(collections_root.iterdir(), key=lambda p: p.name):
            if not collection_has_entries(entry):
                continue
            sample_count = sum(1 for child in entry.iterdir() if child.is_dir() and any(child.iterdir()))
            sample_collections.append(
                AvailableSampleCollection(
                    mark_name=entry.name,
                    sample_count=sample_count,
                    rel_path=f'data/collections/{entry.name}',
                )
            )

    project_marks: list[AvailableProjectFile] = []
    project_files: list[AvailableProjectFile] = []
    mappings = project_file_mapping_crud.get_all_by_project(session, project_id)
    for mapping in mappings:
        host_path = Path(mapping.file_path)
        try:
            exists = host_path.exists()
        except OSError:
            exists = False
        if not exists:
            # Automatically skip dynamic prefix patterns whose literal path does not exist.
            continue
        is_dir = host_path.is_dir()
        base = 'project_marks' if mapping.is_dynamic else 'project_files'
        rel_path = f'data/{base}/{mapping.keyword}' if is_dir else f'data/{base}/{mapping.keyword}/{host_path.name}'
        item = AvailableProjectFile(
            keyword=mapping.keyword,
            description=mapping.description,
            is_dynamic=mapping.is_dynamic,
            is_dir=is_dir,
            rel_path=rel_path,
            producer_workflow_uid=mapping.producer_workflow_uid,
            producer_run_uid=mapping.producer_run_uid,
        )
        if mapping.is_dynamic:
            project_marks.append(item)
        else:
            project_files.append(item)

    return AvailableInputsResponse(
        sample_collections=sample_collections,
        project_marks=project_marks,
        project_files=project_files,
    )


def build_available_input_map(session: Session, project_id: int) -> dict[str, AvailableInputInfo]:
    """Return a lookup map keyed by ``<kind>:<name>`` for static validation."""
    available = list_available_inputs(session, project_id)
    result: dict[str, AvailableInputInfo] = {}
    for col in available.sample_collections:
        result[f'sample_collection:{col.mark_name}'] = AvailableInputInfo(
            kind='sample_collection',
            name=col.mark_name,
            rel_path=col.rel_path,
            is_dir=True,
        )
    for mark in available.project_marks:
        result[f'project_mark:{mark.keyword}'] = AvailableInputInfo(
            kind='project_mark',
            name=mark.keyword,
            rel_path=mark.rel_path,
            is_dir=mark.is_dir,
        )
    for file_item in available.project_files:
        result[f'project_file:{file_item.keyword}'] = AvailableInputInfo(
            kind='project_file',
            name=file_item.keyword,
            rel_path=file_item.rel_path,
            is_dir=file_item.is_dir,
        )
    return result


def resolve_host_entry_paths(session: Session, project_id: int, graph: GraphSpec) -> dict[str, Path]:
    """Resolve each entry node ID to its real host filesystem path for host-side fingerprinting."""
    mappings_by_kw = {
        mapping.keyword: mapping for mapping in project_file_mapping_crud.get_all_by_project(session, project_id)
    }
    collections_root = project_collections_root(project_id)
    resolved: dict[str, Path] = {}
    for node in graph.nodes:
        if node.type == 'ds_sample_collection' and node.mark_name:
            candidate = collections_root / node.mark_name
            if collection_has_entries(candidate):
                resolved[node.id] = candidate
        elif node.type == 'ds_project_file' and node.keyword:
            kw = node.keyword.removeprefix('proj:')
            mapping = mappings_by_kw.get(kw)
            if mapping is not None:
                host_path = Path(mapping.file_path)
                if host_path.exists():
                    resolved[node.id] = host_path
    return resolved


def _cleanup_stale_data_stubs(workspace: Path) -> None:
    """Remove stale host mount-point stubs created by Docker nested bind mounts under ``data/``."""
    data_dir = workspace / 'data'
    if not data_dir.is_dir() or data_dir.is_symlink():
        return
    if any(child.is_symlink() for child in data_dir.iterdir()):
        return
    shutil.rmtree(data_dir, ignore_errors=True)


def build_downstream_mounts(
    session: Session,
    project_id: int,
    workspace: Path,
    graph: GraphSpec | None = None,
    *,
    include_runtime: bool = True,
    include_uv: bool = False,
) -> tuple[list[ContainerMount], dict[str, str]]:
    """Build container mounts and write ``.cache/_inputs_manifest.json`` for relative ``data/`` access."""
    _cleanup_stale_data_stubs(workspace)
    mounts: list[ContainerMount] = [
        ContainerMount(source=str(workspace.resolve()), target='/workspace', read_only=False),
    ]
    if include_runtime:
        mounts.append(
            ContainerMount(source=str(downstream_runtime_host_dir()), target='/opt/bioflow-ds', read_only=True)
        )
    if include_uv:
        mounts.extend(build_uv_mounts())

    manifest: dict[str, str] = {}
    collections_root = project_collections_root(project_id)
    if collections_root.is_dir():
        mounts.append(
            ContainerMount(source=str(collections_root.resolve()), target='/workspace/data/collections', read_only=True)
        )
        for entry in sorted(collections_root.iterdir(), key=lambda p: p.name):
            if collection_has_entries(entry):
                manifest[f'sample_collection:{entry.name}'] = f'data/collections/{entry.name}'

    referenced_static_keywords = {
        node.keyword.removeprefix('proj:')
        for node in (graph.nodes if graph is not None else ())
        if node.type == 'ds_project_file' and node.keyword
    }

    mappings = project_file_mapping_crud.get_all_by_project(session, project_id)
    for mapping in mappings:
        host_path = Path(mapping.file_path)
        try:
            exists = host_path.exists()
        except OSError:
            exists = False
        if not exists:
            continue
        is_dir = host_path.is_dir()
        if mapping.is_dynamic:
            rel_path = (
                f'data/project_marks/{mapping.keyword}'
                if is_dir
                else f'data/project_marks/{mapping.keyword}/{host_path.name}'
            )
            mounts.append(
                ContainerMount(
                    source=str(host_path.resolve()),
                    target=f'/workspace/{rel_path}',
                    read_only=True,
                )
            )
            manifest[f'project_mark:{mapping.keyword}'] = rel_path
        elif mapping.keyword in referenced_static_keywords:
            rel_path = (
                f'data/project_files/{mapping.keyword}'
                if is_dir
                else f'data/project_files/{mapping.keyword}/{host_path.name}'
            )
            mounts.append(
                ContainerMount(
                    source=str(host_path.resolve()),
                    target=f'/workspace/{rel_path}',
                    read_only=True,
                )
            )
            manifest[f'project_file:{mapping.keyword}'] = rel_path

    atomic_write_text(
        workspace / '.cache' / '_inputs_manifest.json',
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
    )
    return mounts, manifest
