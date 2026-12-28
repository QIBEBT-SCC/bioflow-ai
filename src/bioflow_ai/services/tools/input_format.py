import os
import re
from itertools import takewhile
from pathlib import Path, PurePosixPath

from bioflow_ai.schemas.react_flow import TaskNode
from bioflow_ai.schemas.tool_config import FileMount, ParamDefine, ToolType
from bioflow_ai.services.workflow.package.runner.formatting import PartialFormatter, render_template


def build_command_template(
    command_template: str,
    dynamic_params: list[ParamDefine],
    immutable_static_params: str | None,
    modifiable_static_params: str | None,
    file_mounts: list[FileMount],
) -> str:
    """构建到最后一级的指令模板字符串."""
    return render_template(
        command_template,
        [param.model_dump() for param in dynamic_params],
        immutable_static_params,
        modifiable_static_params,
        {file.name: file.file_path for file in file_mounts},
    )


def build_container_command_preview(
    command_template: str,
    dynamic_params: list[ParamDefine],
    immutable_static_params: str | None,
    modifiable_static_params: str | None,
    file_mounts: list[FileMount],
    *,
    tool_type: ToolType,
) -> str:
    """Render declared container output mounts, retaining unresolved runtime inputs.

    Unlike the execution template, this is display-only: input paths, mount conflicts,
    and inherited workspace bindings cannot be resolved without a concrete run.
    In particular an output's mount, rather than the literal ``{output_dir}``,
    determines where a pass-through tool writes its sidecars.
    """
    formatter = PartialFormatter()
    preview_mounts = []
    for file in file_mounts:
        if file.file_type != 'OUTPUT':
            preview_mounts.append(file)
            continue
        if tool_type == ToolType.DOCKER_PASSTHROUGH:
            path = formatter.format(file.file_path, output_dir=file.mount_path)
        elif file.file_path == '{output_dir}':
            path = file.mount_path
        else:
            # Ordinary outputs are mounted by basename; pass-through outputs retain
            # their path relative to the output/workspace root (see build_tool_mounts).
            path = str(PurePosixPath(file.mount_path) / PurePosixPath(file.file_path).name)
        preview_mounts.append(file.model_copy(update={'file_path': path}))
    command = build_command_template(
        command_template,
        dynamic_params,
        immutable_static_params,
        modifiable_static_params,
        preview_mounts,
    )
    return formatter.format(command, output_dir='/data/output')


def get_path(r1: str | Path, r2: str | Path, *, output_dir: str | Path) -> tuple[Path, Path, Path, str]:
    """将输入的双端文件转换为pathlib格式.

    Args:
        r1: pair-end 文件 1
        r2: pair-end 文件 2
        output_dir: 软件输出目录
    """
    r1_file = r1 if isinstance(r1, Path) else Path(r1)
    r2_file = r2 if isinstance(r2, Path) else Path(r2)
    output_path = output_dir if isinstance(output_dir, Path) else Path(output_dir)

    sample_name = os.path.commonprefix([r1_file.name, r2_file.name]).strip('_R').strip('_')

    output_path.mkdir(parents=True, exist_ok=True)

    return r1_file, r2_file, output_path, sample_name


def get_sample_name_by_seq_input(r1: str, r2: str) -> str:
    """基于路径前缀判断样本名称."""
    n1, n2 = Path(r1).name, Path(r2).name
    common = ''.join(c[0] for c in takewhile(lambda x: x[0] == x[1], zip(n1, n2, strict=True)))
    return re.split(r'[_.]R[12]', common, flags=re.IGNORECASE)[0].rstrip('_')


def get_sample_name(first_layer: list[TaskNode]) -> str:
    """自动推断样本名称."""
    files = []
    for node in first_layer:
        if node.type == 'resource_sequence':
            return get_sample_name_by_seq_input(**node.data)
        if node.type == 'resource_file':
            files.append(node.data.get('file_path'))

    # TODO: 基于LLM的复杂处理
    return 'unknown'
