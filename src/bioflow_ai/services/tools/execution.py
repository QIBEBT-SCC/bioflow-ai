"""Containerized tool execution independent of Celery and persistence."""

import threading
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import orjson
from loguru import logger
from pydantic import BaseModel, ConfigDict, computed_field

from bioflow_ai.infrastructure.containers import (
    ContainerCancelledError,
    ContainerMount,
    run_command,
    run_command_background,
)
from bioflow_ai.infrastructure.containers.mount_paths import resolve_mount_path
from bioflow_ai.schemas.passthrough import ToolWorkspace, find_binding, inherited_log_path
from bioflow_ai.schemas.tool_config import FileMount, ImageConfig, ParamDefine, ToolType
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.services.resource.collections import is_collection_path
from bioflow_ai.services.tools.input_format import PartialFormatter, build_command_template
from bioflow_ai.services.workflow.execution_context import get_prefix
from bioflow_ai.services.workflow.output_validation import (
    all_output_paths_exist,
    missing_output_paths,
    output_path_exists,
)
from bioflow_ai.services.workflow.validation.passthrough import (
    check_mount_conflicts,
    validate_file_mounts,
    validate_managed_paths,
    validate_workspace_inputs,
    validate_workspace_outputs,
)

MOUNTLIST_PREFIX = 'mountlist:'


class ResolvedToolInput(BaseModel):
    """A tool input already resolved to a host path or literal value."""

    model_config = ConfigDict(frozen=True)

    value: str
    read_only: bool = False
    workspace: ToolWorkspace | None = None
    source_uid: str = ''
    sample_name: str | None = None
    managed_root: str | None = None


class DockerToolExecutionConfig(BaseModel):
    """The executable subset of a generated Docker tool definition."""

    model_config = ConfigDict(frozen=True)

    image: ImageConfig
    tool_type: ToolType = ToolType.DOCKER
    command_template: str
    dynamic_params: list[ParamDefine]
    immutable_static_params: str | None
    modifiable_static_params: str | None
    file_mounts: list[FileMount]


class DockerToolExecution(BaseModel):
    """A fully prepared Docker tool invocation."""

    model_config = ConfigDict(frozen=True)

    image: ImageConfig
    command: str
    volume_binds: list[ContainerMount]
    expected_output: ToolOutput
    required_output_names: frozenset[str] | None = None
    tool_type: ToolType = ToolType.DOCKER
    output_dir: str
    managed_root: str = ''
    allowed_roots: tuple[str, ...] = ()


class DockerToolExecutionResult(BaseModel):
    """Observable result of a synchronous prepared-tool execution."""

    model_config = ConfigDict(frozen=True)

    output: ToolOutput
    exit_code: int
    console_output: str
    missing_outputs: list[Path]

    @computed_field
    @property
    def succeeded(self) -> bool:
        """Return whether the command exited cleanly and produced every required output."""
        return self.exit_code == 0 and not self.missing_outputs


class ImageCommandResult(BaseModel):
    """Result of running an ad-hoc command in a configured tool image."""

    model_config = ConfigDict(frozen=True)

    exit_code: int
    output: str

    @computed_field
    @property
    def succeeded(self) -> bool:
        """Return whether the command exited successfully."""
        return self.exit_code == 0


def execute_image_command(
    image: ImageConfig,
    command: str,
    *,
    ensure_ascii: bool = True,
) -> ImageCommandResult:
    """Execute an ad-hoc command in a tool image."""
    exit_code, output = run_command(image, [], command, ensure_ascii=ensure_ascii)
    return ImageCommandResult(exit_code=exit_code, output=output)


def _load_mountlist_manifest(manifest_ref: str) -> dict[str, Any]:
    """Load a mount-list manifest produced by a directory or artifact collection node."""
    manifest_path = Path(manifest_ref.removeprefix(MOUNTLIST_PREFIX)).absolute()
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = orjson.loads(manifest_path.read_bytes())
    if manifest.get('type') != 'mount_dir_list':
        err_msg = f'Invalid mount-list manifest type: {manifest.get("type")}'
        raise ValueError(err_msg)
    if not isinstance(manifest.get('entries'), list):
        err_msg = 'Invalid mount-list manifest: entries must be a list'
        raise TypeError(err_msg)
    if not manifest.get('root_dir'):
        err_msg = 'Invalid mount-list manifest: missing root_dir'
        raise ValueError(err_msg)

    return manifest


def _normalize_collection_mount_name(raw_name: str) -> str:
    """Validate a relative POSIX mount target, including nested sample/mark paths."""
    candidate = raw_name.strip().strip('/')
    parts = candidate.split('/')
    if not candidate or any(part in {'', '.', '..'} or '\\' in part for part in parts):
        msg = f'Invalid collection mount name: {raw_name!r}'
        raise ValueError(msg)
    return candidate


def _add_mountlist_mounts(
    manifest_ref: str,
    file: FileMount,
    mount_paths: dict[str, Path],
    read_only_mounts: set[str],
    param_inputs: dict[str, str],
    conflicted_paths: set[str],
) -> str:
    """Expand a mount-list manifest into a logical container input directory."""
    manifest = _load_mountlist_manifest(manifest_ref)
    host_root = Path(manifest['root_dir']).absolute()
    host_root.mkdir(parents=True, exist_ok=True)

    container_root = resolve_mount_path(mount_paths, param_inputs, conflicted_paths, file.mount_path, host_root)
    if container_root not in mount_paths:
        mount_paths[container_root] = host_root

    for entry in manifest['entries']:
        source_path = Path(entry['source_path']).absolute()
        if not source_path.exists():
            raise FileNotFoundError(source_path)

        # Producers guarantee unique, non-empty names; a repeat surfaces below as a target conflict.
        mount_name = _normalize_collection_mount_name(str(entry['mount_name']))
        container_path = f'{container_root}/{mount_name}'
        if container_path in mount_paths and mount_paths[container_path] != source_path:
            err_msg = f'Mount-list target conflict: {container_path}'
            raise ValueError(err_msg)

        placeholder = host_root / mount_name
        if source_path.is_dir():
            placeholder.mkdir(parents=True, exist_ok=True)
        elif source_path.is_file():
            placeholder.parent.mkdir(parents=True, exist_ok=True)
            placeholder.touch(exist_ok=True)
        else:
            msg = f'Collection source is neither a file nor a directory: {source_path}'
            raise ValueError(msg)
        mount_paths[container_path] = source_path
        read_only_mounts.add(container_path)

    return container_root


def _build_input_paths(
    file_mounts: list[FileMount],
    inputs: dict[str, ResolvedToolInput],
) -> dict[str, Path | None]:
    """Capture original path inputs before container mount names can change."""
    return {
        file.name: (
            None
            if file.file_path.startswith('value:') or inputs[file.name].value.startswith(MOUNTLIST_PREFIX)
            else Path(inputs[file.name].value)
        )
        for file in file_mounts
        if file.file_type == 'INPUT'
    }


def _passthrough_allowed_roots(
    file_mounts: list[FileMount],
    inputs: dict[str, ResolvedToolInput],
    workspace: ToolWorkspace | None = None,
) -> tuple[str, ...]:
    """Collect verified dynamic-mark origin directories referenced by pass-through inputs."""
    return tuple(
        dict.fromkeys(
            [
                *(workspace.allowed_roots if workspace else ()),
                *(root for file in file_mounts if file.is_passthrough and (root := inputs[file.name].managed_root)),
                *(
                    root
                    for file in file_mounts
                    if file.is_passthrough and (ws := inputs[file.name].workspace) is not None
                    for root in ws.allowed_roots
                ),
            ]
        )
    )


def build_tool_mounts(
    file_mounts: list[FileMount],
    host_output_dir: str,
    sample_name: str,
    inputs: dict[str, ResolvedToolInput],
    *,
    input_paths: dict[str, Path | None] | None = None,
    run_uid: str = '',
    tool_type: ToolType = ToolType.DOCKER,
    workspace: ToolWorkspace | None = None,
) -> tuple[dict[str, str], dict[str, Path], set[str], ToolOutput]:
    """Build container mounts and expected outputs from resolved tool inputs."""
    passthrough = tool_type == ToolType.DOCKER_PASSTHROUGH
    param_inputs: dict[str, str] = {}
    original_mounts = dict(workspace.mounts) if workspace else {}
    if passthrough:
        original_mounts['/data/output'] = host_output_dir
    fixed_mounts = {target: Path(source) for target, source in original_mounts.items() if source == host_output_dir}
    mount_paths: dict[str, Path] = {}
    read_only_mounts: set[str] = set()
    expected_output = ToolOutput()
    conflicted_paths: set[str] = set()
    source_sample_names: list[str | None] = []
    output_formatter = PartialFormatter(
        input_paths=_build_input_paths(file_mounts, inputs) if input_paths is None else input_paths,
        strict=True,
    )

    input_files = [file for file in file_mounts if file.file_type == 'INPUT']
    output_files = [file for file in file_mounts if file.file_type == 'OUTPUT']

    for file in input_files:
        resolved_input = inputs[file.name]
        if file.is_passthrough:
            # Paths were checked against the managed run directory by validate_workspace_inputs.
            host = Path(resolved_input.value).resolve()
            if binding := find_binding(original_mounts, host):
                target, source_path, container_path = binding
                source = Path(source_path)
            else:
                source = host if host.is_dir() else host.parent
                target = file.mount_path
                container_path = target if host.is_dir() else f'{target}/{host.name}'
            check_mount_conflicts(original_mounts, {target: source})
            fixed_mounts[target] = source
            original_mounts[target] = str(source)
            expected_output.result[file.name] = host
            param_inputs[file.name] = container_path
            source_sample_names.append(resolved_input.sample_name)
            continue
        if file.file_path.startswith('value:'):
            param_inputs[file.name] = resolved_input.value
            continue

        file_path = resolved_input.value
        if file_path.startswith(MOUNTLIST_PREFIX):
            source_sample_names.append(resolved_input.sample_name)
            param_inputs[file.name] = _add_mountlist_mounts(
                file_path,
                file,
                mount_paths,
                read_only_mounts,
                param_inputs,
                conflicted_paths,
            )
            continue

        host_file_path = Path(file_path)
        if not output_path_exists(host_file_path):
            err_msg = f'Tool input {file.name!r} does not exist: {host_file_path}'
            raise FileNotFoundError(err_msg)
        source_sample_names.append(resolved_input.sample_name)

        if host_file_path.is_dir():
            host_mount_path = host_file_path
            actual = resolve_mount_path(
                mount_paths,
                param_inputs,
                conflicted_paths,
                file.mount_path,
                host_mount_path,
            )
            container_file_path = actual
        else:
            host_mount_path = host_file_path.parent
            actual = resolve_mount_path(
                mount_paths,
                param_inputs,
                conflicted_paths,
                file.mount_path,
                host_mount_path,
            )
            container_file_path = f'{actual}/{host_file_path.name}'

        if actual not in mount_paths:
            mount_paths[actual] = host_mount_path.absolute()
        if resolved_input.read_only or is_collection_path(host_mount_path):
            read_only_mounts.add(actual)

        param_inputs[file.name] = container_file_path

    common_sample_name = get_prefix(source_sample_names)
    output_sample_name = common_sample_name or sample_name
    expected_output.sample_name = output_sample_name

    for file in output_files:
        try:
            host_file_path = Path(
                output_formatter.format(
                    file.file_path,
                    output_dir=host_output_dir,
                    sample_name=output_sample_name,
                )
            )
        except KeyError as error:
            err_msg = f'Unknown variable {error} in output path template: {file.file_path}'
            raise ValueError(err_msg) from error

        host_mount_path = Path(host_output_dir)
        if passthrough:
            if not host_file_path.absolute().is_relative_to(host_mount_path):
                err_msg = f'Pass-through output {file.name!r} must stay under {{output_dir}}: {file.file_path}'
                raise ValueError(err_msg)
            relative = host_file_path.absolute().relative_to(host_mount_path)
            # An output mounted at a pass-through binding target is written beside that writable input,
            # e.g. a BAI next to its BAM, instead of colliding with the binding at the same target.
            if (bound := original_mounts.get(file.mount_path)) and bound != host_output_dir:
                fixed_mounts[file.mount_path] = Path(bound)
                host_file_path = Path(bound) / relative
                container_file_path = str(PurePosixPath(file.mount_path) / relative.as_posix())
            else:
                actual = resolve_mount_path(
                    mount_paths, param_inputs, conflicted_paths, file.mount_path, host_mount_path
                )
                container_file_path = str(Path(actual) / relative)
                if actual not in mount_paths:
                    mount_paths[actual] = host_mount_path.absolute()
        else:
            actual = resolve_mount_path(mount_paths, param_inputs, conflicted_paths, file.mount_path, host_mount_path)
            container_file_path = f'{actual}/{host_file_path.name}'
            if actual not in mount_paths:
                mount_paths[actual] = host_mount_path.absolute()

        if file.is_log:
            expected_output.log = host_file_path.absolute()
        elif file.is_report:
            expected_output.reports[file.name] = host_file_path.absolute()
        else:
            expected_output.result[file.name] = host_file_path.absolute()

        param_inputs[file.name] = container_file_path

    check_mount_conflicts(mount_paths, fixed_mounts)
    mount_paths.update(fixed_mounts)
    if passthrough:
        # Nested bindings override their parent in the container. Check outputs at
        # that effective source, rather than the directory hidden by the bind.
        for file in output_files:
            container_path = PurePosixPath(param_inputs[file.name])
            for target, source in sorted(
                mount_paths.items(), key=lambda item: len(PurePosixPath(item[0]).parts), reverse=True
            ):
                if container_path.is_relative_to(target):
                    actual_output = source / container_path.relative_to(target)
                    if file.is_log:
                        expected_output.log = actual_output
                    elif file.is_report:
                        expected_output.reports[file.name] = actual_output
                    else:
                        expected_output.result[file.name] = actual_output
                    break
        original_mounts.update(
            {target: str(source) for target, source in mount_paths.items() if str(source) == host_output_dir}
        )
        expected_output.workspace = ToolWorkspace(
            path=host_output_dir,
            run_uid=run_uid,
            mounts=original_mounts,
            allowed_roots=_passthrough_allowed_roots(file_mounts, inputs, workspace),
        )
    return param_inputs, mount_paths, read_only_mounts, expected_output


def prepare_docker_tool_execution(
    config: DockerToolExecutionConfig,
    inputs: dict[str, ResolvedToolInput],
    output_dir: str,
    sample_name: str,
    params: str = '',
    *,
    run_uid: str = '',
    managed_root: str = '',
) -> DockerToolExecution:
    """Prepare a Docker invocation without accessing Celery or persistent state."""
    validate_file_mounts(config.file_mounts, config.tool_type)
    workspace = validate_workspace_inputs(config.file_mounts, inputs, config.tool_type, run_uid, managed_root)
    extra_roots = _passthrough_allowed_roots(config.file_mounts, inputs, workspace)
    if workspace:
        host_output_dir = Path(workspace.path)
    elif config.tool_type == ToolType.DOCKER_PASSTHROUGH:
        validate_managed_paths([], managed_root, optional=[output_dir], allowed_roots=extra_roots)
        host_output_dir = Path(output_dir).resolve()
    else:
        host_output_dir = Path(output_dir).absolute()
    host_output_dir.mkdir(parents=True, exist_ok=True)
    file_mounts = config.file_mounts
    # Successive Tools in one workspace would share the usual 11_run.log; give each node its own log file.
    # Only a log the command writes through {log} can be moved; a tool-native log keeps its own path.
    if (
        workspace
        and Path(output_dir).resolve() != Path(workspace.path).resolve()
        and '{log}' in config.command_template
    ):
        log_name = inherited_log_path(workspace.path, output_dir).name
        file_mounts = [
            file.model_copy(update={'file_path': f'{{output_dir}}/{log_name}'}) if file.is_log else file
            for file in file_mounts
        ]
    input_paths = _build_input_paths(file_mounts, inputs)

    param_inputs, mount_paths, read_only_mounts, expected_output = build_tool_mounts(
        file_mounts,
        str(host_output_dir),
        sample_name,
        inputs,
        input_paths=input_paths,
        run_uid=run_uid,
        tool_type=config.tool_type,
        workspace=workspace,
    )
    if config.tool_type == ToolType.DOCKER_PASSTHROUGH:
        # Outputs may be written beside a pass-through input rather than under /data/output,
        # so the command uses each output's resolved container path instead of its {output_dir} template.
        file_mounts = [
            file.model_copy(update={'file_path': param_inputs[file.name].replace('{', '{{').replace('}', '}}')})
            if file.file_type == 'OUTPUT'
            else file
            for file in file_mounts
        ]
    final_template = build_command_template(
        command_template=config.command_template,
        dynamic_params=config.dynamic_params,
        immutable_static_params=config.immutable_static_params,
        modifiable_static_params=params,
        file_mounts=file_mounts,
    )
    command = PartialFormatter(input_paths=input_paths).format(
        final_template,
        output_dir='/data/output',
        sample_name=expected_output.sample_name,
        **param_inputs,
    )
    volume_binds = [
        ContainerMount(
            source=str(host_path),
            target=container_path,
            read_only=container_path in read_only_mounts,
        )
        for container_path, host_path in mount_paths.items()
    ]
    return DockerToolExecution(
        image=config.image,
        command=command,
        volume_binds=volume_binds,
        expected_output=expected_output,
        tool_type=config.tool_type,
        output_dir=str(host_output_dir),
        managed_root=managed_root,
        allowed_roots=extra_roots,
        required_output_names=frozenset(
            'log' if file.is_log else file.name
            for file in file_mounts
            if (file.file_type == 'OUTPUT' and file.is_required) or file.is_passthrough
        ),
    )


def execute_docker_tool(
    execution: DockerToolExecution,
    monitor: Callable[[dict[str, Any] | None], None] | None = None,
    *,
    cancel_event: threading.Event | None = None,
) -> ToolOutput:
    """Execute a prepared Docker tool and verify its required outputs."""
    if cancel_event is not None and cancel_event.is_set():
        msg = 'Tool execution cancelled'
        raise ContainerCancelledError(msg)
    required_output_names = execution.required_output_names
    has_required_outputs = bool(
        execution.expected_output.all_files() if required_output_names is None else required_output_names
    )
    if (
        execution.tool_type == ToolType.DOCKER
        and has_required_outputs
        and all_output_paths_exist(execution.expected_output, required_output_names=required_output_names)
    ):
        return execution.expected_output

    for stats in run_command_background(
        execution.image,
        execution.command,
        execution.volume_binds,
        working_dir='/data/output',
        cancel_event=cancel_event,
    ):
        if monitor is not None:
            monitor(stats)

    missing_outputs = [
        str(path)
        for path in missing_output_paths(execution.expected_output, required_output_names=required_output_names)
    ]
    if missing_outputs:
        err_msg = f'部分输出文件未生成: {missing_outputs}'
        logger.error(err_msg)
        raise RuntimeError(err_msg)

    validate_workspace_outputs(execution.expected_output, execution.managed_root, allowed_roots=execution.allowed_roots)
    return execution.expected_output


def execute_docker_tool_with_result(execution: DockerToolExecution) -> DockerToolExecutionResult:
    """Execute a prepared tool synchronously and preserve diagnostics for validation."""
    exit_code, console_output = run_command(
        execution.image,
        execution.volume_binds,
        execution.command,
        workdir='/data/output',
        ensure_ascii=False,
    )
    missing_outputs = missing_output_paths(
        execution.expected_output, required_output_names=execution.required_output_names
    )
    if exit_code == 0:
        validate_workspace_outputs(
            execution.expected_output, execution.managed_root, allowed_roots=execution.allowed_roots
        )
    return DockerToolExecutionResult(
        output=execution.expected_output,
        exit_code=exit_code,
        console_output=console_output,
        missing_outputs=missing_outputs,
    )
