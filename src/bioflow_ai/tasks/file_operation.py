import shutil
import uuid
from glob import has_magic
from pathlib import Path

import orjson
from loguru import logger
from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.models.workflow import NodeRun, WorkflowRun
from bioflow_ai.schemas.react_flow import TaskInput
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.schemas.workflow_nodes import MARK_NAME_MAX_LENGTH, MARK_NAME_PATTERN
from bioflow_ai.schemas.workflow_run import NodeRunStatus
from bioflow_ai.services.projects import file_mapping as project_file_mapping_service
from bioflow_ai.services.resource import sample as sample_service
from bioflow_ai.services.resource.collections import (
    collection_has_entries,
    sample_collection_dir,
    sync_sample_collection_entry,
)
from bioflow_ai.services.workflow.execution_context import (
    current_node_uid,
    get_node_output,
    get_optional_node_output,
    get_prefix,
    input_requires_isolated_copy,
)
from bioflow_ai.services.workflow.output_validation import output_path_exists
from bioflow_ai.utils.file.operations import copy_or_link_to_folder
from bioflow_ai.utils.file.paths import to_safe_path_segment

TEXT_FILE_CONTENT_MAX_BYTES = 5 * 1024 * 1024


def create_text_file(
    *,
    file_name: str,
    content: str,
    output_dir: str,
) -> ToolOutput:
    """Materialize inline text as a file for downstream workflow nodes."""
    if not file_name or file_name in {'.', '..'} or Path(file_name).name != file_name or '\\' in file_name:
        msg = 'file_name must be a single, non-empty file name'
        raise ValueError(msg)

    if len(content.encode('utf-8')) > TEXT_FILE_CONTENT_MAX_BYTES:
        msg = f'text file content must not exceed {TEXT_FILE_CONTENT_MAX_BYTES} bytes'
        raise ValueError(msg)

    output_folder = Path(output_dir).absolute()
    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / file_name
    output_file.write_text(content, encoding='utf-8')
    return ToolOutput(result={'file_path': output_file})


def select_file(
    *,
    inputs: dict[str, TaskInput],
    file_name: str,
) -> ToolOutput:
    """从文件夹中提取指定文件."""
    kwarg = inputs.get('folder_path')
    if kwarg is None:
        raise ValueError
    parent_dir, sample_name = get_node_output(kwarg.source_uid, kwarg.source_k)

    parent_path = Path(parent_dir)
    if has_magic(file_name):
        matched_files = sorted(parent_path.glob(file_name))
        if not matched_files:
            raise FileNotFoundError(parent_dir)
        selected_file = matched_files[0]
    else:
        selected_file = parent_path / file_name
        if not selected_file.exists():
            raise FileNotFoundError(parent_dir)

    return ToolOutput(result={'file_path': selected_file}, sample_name=sample_name)


def read_file_content(
    *,
    inputs: dict[str, TaskInput],
    file_name: str,
) -> ToolOutput:
    """Read a UTF-8 text file from an upstream folder as a string value."""
    folder_input = inputs.get('folder_path')
    if folder_input is None:
        msg = 'read_file_content requires exactly one folder_path input'
        raise ValueError(msg)

    parent_dir, sample_name = get_node_output(folder_input.source_uid, folder_input.source_k)
    return ToolOutput(result={'value': read_text_value(parent_dir, file_name)}, sample_name=sample_name)


def read_text_value(parent_dir: str | Path, file_name: str) -> str:
    """Read the same bounded UTF-8 observation at execution and reuse time."""
    file_pattern = Path(file_name)
    if (
        not file_name
        or file_name == '.'
        or file_pattern.is_absolute()
        or '..' in file_pattern.parts
        or '\\' in file_name
    ):
        msg = 'file_name must be a non-empty relative file name or glob pattern without parent traversal'
        raise ValueError(msg)

    parent_path = Path(parent_dir)

    if has_magic(file_name):
        matched_files = sorted(path for path in parent_path.glob(file_name) if path.is_file())
        if not matched_files:
            raise FileNotFoundError(parent_path / file_name)
        selected_file = matched_files[0]
    else:
        selected_file = parent_path / file_name
        if not selected_file.is_file():
            raise FileNotFoundError(selected_file)

    with selected_file.open('rb') as file:
        content = file.read(TEXT_FILE_CONTENT_MAX_BYTES + 1)
    if len(content) > TEXT_FILE_CONTENT_MAX_BYTES:
        msg = f'file content must not exceed {TEXT_FILE_CONTENT_MAX_BYTES} bytes'
        raise ValueError(msg)

    return content.decode('utf-8')


def join_path(
    *,
    inputs: dict[str, TaskInput],
    relative_path: str,
) -> ToolOutput:
    """Append a relative path to an upstream path without checking existence."""
    input_path = inputs.get('base_path')
    if input_path is None:
        msg = 'join_path requires exactly one base_path input'
        raise ValueError(msg)

    suffix = Path(relative_path)
    if (
        not relative_path
        or relative_path == '.'
        or suffix.is_absolute()
        or '..' in suffix.parts
        or '\\' in relative_path
    ):
        msg = 'relative_path must be a non-empty relative path without parent traversal'
        raise ValueError(msg)

    base_path, sample_name = get_node_output(input_path.source_uid, input_path.source_k)
    return ToolOutput(result={'path': Path(base_path) / suffix}, sample_name=sample_name)


def rename_file(
    *,
    inputs: dict[str, TaskInput],
    new_file_name: str,
    output_dir: str,
) -> ToolOutput:
    """Expose an upstream file under a new name without modifying it."""
    input_file = inputs.get('old_file')
    if input_file is None:
        msg = 'rename_file requires exactly one old_file input'
        raise ValueError(msg)

    if (
        not new_file_name
        or new_file_name in {'.', '..'}
        or Path(new_file_name).name != new_file_name
        or '\\' in new_file_name
    ):
        msg = 'new_file_name must be a single, non-empty file name'
        raise ValueError(msg)

    source_path_str, sample_name = get_node_output(input_file.source_uid, input_file.source_k)
    source_path = Path(source_path_str).absolute()
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    if not source_path.is_file():
        raise IsADirectoryError(source_path)

    output_folder = Path(output_dir).absolute()
    output_folder.mkdir(parents=True, exist_ok=True)
    renamed_file = output_folder / new_file_name
    if renamed_file.exists() or renamed_file.is_symlink():
        renamed_file.unlink()
    shutil.copy2(source_path, renamed_file)

    return ToolOutput(result={'renamed_file': renamed_file}, sample_name=sample_name)


def optional_file(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
) -> ToolOutput:
    """Pass an optional Tool output through when present, or omit it when absent."""
    input_file = inputs.get('file')
    if input_file is None or isinstance(input_file, list):
        msg = 'optional_file requires exactly one file input'
        raise ValueError(msg)

    file_path, sample_name = get_node_output(input_file.source_uid, input_file.source_k, allow_missing=True)
    if not output_path_exists(file_path):
        logger.info(f'Optional output {input_file.source_k!r} not found at {file_path}; ignoring.')
        return ToolOutput(result={}, sample_name=sample_name)
    return ToolOutput(result={'file_path': file_path}, sample_name=sample_name)


def collect_files(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
    output_dir: str,
) -> ToolOutput:
    """Copy or hardlink upstream files and directories into one output folder."""
    input_files = inputs.get('files', [])
    kwargs = input_files if isinstance(input_files, list) else [input_files]

    output_folder = Path(output_dir).absolute()
    output_folder.mkdir(parents=True, exist_ok=True)

    for kwarg in kwargs:
        origin_str, _ = get_optional_node_output(kwarg.source_uid, kwarg.source_k)
        if origin_str is None:
            continue
        origin_path = Path(origin_str)
        if origin_path.exists():
            force_copy = kwarg.read_only or input_requires_isolated_copy(kwarg.source_uid)
            copy_or_link_to_folder(origin_path, output_folder, hardlink=not force_copy)
        else:
            logger.warning(f'path {origin_path} did not exist!')

    return ToolOutput(result={'folder_path': output_folder})


def _normalize_mark_name(mark_name: str) -> str:
    normalized = mark_name.strip()
    if not normalized:
        msg = 'mark_name must not be empty.'
        raise ValueError(msg)
    if len(normalized) > MARK_NAME_MAX_LENGTH:
        msg = f'mark_name must be no longer than {MARK_NAME_MAX_LENGTH} characters.'
        raise ValueError(msg)
    if MARK_NAME_PATTERN.fullmatch(normalized) is None:
        msg = 'mark_name must start with a lowercase letter and contain only lowercase letters, digits, or _.'
        raise ValueError(msg)
    return normalized


def _register_mark(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
    run_uid: str,
    mark_name: str,
    description: str,
    sample_scope: bool,
) -> ToolOutput:
    input_file = inputs.get('file')
    if input_file is None or isinstance(input_file, list):
        msg = 'A mark node requires exactly one file input.'
        raise ValueError(msg)

    normalized_name = _normalize_mark_name(mark_name)
    file_path, sample_name = get_optional_node_output(input_file.source_uid, input_file.source_k)
    if file_path is None:
        logger.info(f'Skipping mark {normalized_name!r} because optional input was not produced.')
        return ToolOutput(result={}, sample_name=sample_name)
    marked_path = Path(file_path).absolute()
    if not output_path_exists(marked_path):
        raise FileNotFoundError(marked_path)

    with Session(engine) as session:
        parsed_run_uid = uuid.UUID(run_uid)
        run = session.get(WorkflowRun, parsed_run_uid, with_for_update=True)
        if run is None or run.project_id is None or run.workflow_uid is None:
            msg = 'Dynamic marks require a project workflow run.'
            raise ValueError(msg)

        current = session.get(NodeRun, current_node_uid())
        if current is None or current.run_uid != run.uid or current.status != NodeRunStatus.RUNNING:
            msg = 'Mark publisher no longer belongs to this run generation'
            raise ValueError(msg)
        other = session.scalar(
            select(NodeRun.uid).where(
                NodeRun.run_uid == run.uid,
                NodeRun.uid != current.uid,
                NodeRun.node_type == current.node_type,
                NodeRun.prepared_data['kwargs']['mark_name'].as_string() == normalized_name,
                (
                    NodeRun.prepared_data['publishing'].as_boolean().is_(True)
                    | (NodeRun.status == NodeRunStatus.SUCCEEDED)
                ),
            )
        )
        if other:
            msg = f'Mark {normalized_name} already published by {other}'
            raise ValueError(msg)
        current.prepared_data = {**current.prepared_data, 'publishing': True}
        if sample_scope:
            if run.sample_uid is None:
                msg = 'sample_mark requires a sample-level workflow run.'
                raise ValueError(msg)
            sample = sample_crud.get(session, run.sample_uid)
            if sample is None:
                raise sample_service.SampleNotFoundError
            sample_service.upsert_dynamic_file(
                session,
                sample_uid=run.sample_uid,
                workflow_uid=run.workflow_uid,
                run_uid=run.uid,
                tag=normalized_name,
                file_path=str(marked_path),
                description=description,
            )
            sync_sample_collection_entry(
                run.project_id,
                normalized_name,
                sample.sample_name,
                marked_path,
                sample_uid=sample.uid,
            )
        else:
            if run.sample_uid is not None:
                msg = 'project_mark requires a project-level workflow run.'
                raise ValueError(msg)
            project_file_mapping_service.upsert_dynamic_mapping(
                session,
                project_id=run.project_id,
                workflow_uid=run.workflow_uid,
                run_uid=run.uid,
                keyword=normalized_name,
                file_path=str(marked_path),
                description=description,
            )

    return ToolOutput(result={'file_path': marked_path}, sample_name=sample_name)


def project_mark(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
    run_uid: str,
    mark_name: str,
    description: str = '',
) -> ToolOutput:
    """Register an upstream path as a dynamic project mapping."""
    return _register_mark(
        inputs=inputs,
        run_uid=run_uid,
        mark_name=mark_name,
        description=description,
        sample_scope=False,
    )


def sample_mark(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
    run_uid: str,
    mark_name: str,
    description: str = '',
) -> ToolOutput:
    """Register an upstream path as a dynamic sample-file mapping."""
    return _register_mark(
        inputs=inputs,
        run_uid=run_uid,
        mark_name=mark_name,
        description=description,
        sample_scope=True,
    )


def collect_sample_marks(
    *,
    project_id: int | None,
    sample_uid: str | None,
    mark_name: str,
) -> ToolOutput:
    """Return the materialized project collection directory for one sample mark."""
    if project_id is None:
        msg = 'Sample mark collections require a project-level workflow run.'
        raise ValueError(msg)
    if sample_uid is not None:
        msg = 'Sample mark collections cannot run inside a sample-level workflow.'
        raise ValueError(msg)

    normalized_name = _normalize_mark_name(mark_name)
    collection_dir = sample_collection_dir(project_id, normalized_name)
    if not collection_has_entries(collection_dir):
        msg = f'No sample has an existing output for mark: {normalized_name}'
        raise FileNotFoundError(msg)

    return ToolOutput(result={'folder_path': collection_dir})


def collect_mount_dirs(
    *,
    inputs: dict[str, TaskInput | list[TaskInput]],
    output_dir: str,
) -> ToolOutput:
    """Collect multiple upstream directories into a mount-list manifest.

    The returned value is intentionally not a normal path. Downstream tool
    execution can recognize the ``mountlist:`` prefix and expand the manifest
    into multiple container mounts under one logical input directory.
    """
    input_dirs = inputs.get('dirs', [])
    kwargs = input_dirs if isinstance(input_dirs, list) else [input_dirs]
    if not kwargs:
        err_msg = 'collect_mount_dirs requires at least one input directory'
        raise ValueError(err_msg)

    output_folder = Path(output_dir).absolute()
    output_folder.mkdir(parents=True, exist_ok=True)
    mount_root = output_folder / 'mount_root'
    mount_root.mkdir(parents=True, exist_ok=True)

    entries = []
    sample_names = []
    for index, kwarg in enumerate(kwargs, start=1):
        source_path_str, sample_name = get_node_output(kwarg.source_uid, kwarg.source_k)
        source_path = Path(source_path_str).absolute()
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        if not source_path.is_dir():
            raise NotADirectoryError(source_path)

        source_name = to_safe_path_segment(source_path.name, fallback='dir')
        mount_name = f'{index:03d}_{source_name}'
        entries.append(
            {
                'mount_name': mount_name,
                'source_path': str(source_path),
                'source_uid': kwarg.source_uid,
                'source_key': kwarg.source_k,
                'sample_name': sample_name,
            }
        )
        sample_names.append(sample_name)

    manifest_path = output_folder / 'mount_manifest.json'
    manifest = {
        'version': 1,
        'type': 'mount_dir_list',
        'root_dir': str(mount_root),
        'entries': entries,
    }
    manifest_path.write_bytes(orjson.dumps(manifest, option=orjson.OPT_INDENT_2))

    common_sample_name = get_prefix(sample_names)
    return ToolOutput(result={'mount_dir_list': f'mountlist:{manifest_path}'}, sample_name=common_sample_name)


def bind_param(
    *,
    inputs: dict[str, TaskInput],
    parameter: str,
) -> ToolOutput:
    """将文件绑定到指定参数名, 输出为 JSON 字符串."""
    kwarg = inputs.get('file')
    if kwarg is None:
        raise ValueError
    file_path, sample_name = get_node_output(kwarg.source_uid, kwarg.source_k)
    return ToolOutput(
        result={'file_with_param': orjson.dumps({parameter: file_path}).decode()}, sample_name=sample_name
    )
