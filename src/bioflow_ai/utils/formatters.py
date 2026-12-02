"""智能体工具共用的参数 Schema 与工作流节点格式化辅助函数."""

from __future__ import annotations

import inspect
import types
from typing import TYPE_CHECKING, Any, Literal, Union, get_args, get_origin

import orjson
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langgraph.types import Command

    from bioflow_ai.llm.states import BuildNode, WorkflowDraft
    from bioflow_ai.models.project import ProjectFileMapping
    from bioflow_ai.models.resource import SampleFiles
    from bioflow_ai.models.workflow import Workflow
    from bioflow_ai.schemas.react_flow import InterfaceInput, InterfaceOutput
    from bioflow_ai.schemas.tools import Handle, ToolNodePublic
    from bioflow_ai.utils.uid_mapper import BidirectionalMapper


def _extract_nested_model(annotation: Any) -> type[BaseModel] | None:
    """Extract a BaseModel subclass from an annotation, handling generics like list[X] or Optional[X]."""
    if annotation is None:
        return None
    if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        result = _extract_nested_model(arg)
        if result is not None:
            return result
    return None


def _format_annotation(annotation: Any) -> str:
    """Format a Python annotation as a concise readable type."""
    if annotation is Any:
        return 'any'
    if annotation is None or annotation is type(None):
        return 'null'
    if inspect.isclass(annotation):
        if issubclass(annotation, BaseModel):
            return 'object'
        return annotation.__name__

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return ' | '.join(orjson.dumps(arg).decode() for arg in args)
    if origin in {Union, types.UnionType}:
        return ' | '.join(_format_annotation(arg) for arg in args)
    if origin is list:
        item_type = _format_annotation(args[0]) if args else 'any'
        return f'list[{item_type}]'
    if origin is dict:
        key_type = args[0] if args else Any
        value_type = args[1] if len(args) > 1 else Any
        return f'dict[{_format_annotation(key_type)}, {_format_annotation(value_type)}]'
    if origin is tuple:
        item_types = ', '.join('...' if arg is Ellipsis else _format_annotation(arg) for arg in args)
        return f'tuple[{item_types}]'
    if origin is set:
        item_type = _format_annotation(args[0]) if args else 'any'
        return f'set[{item_type}]'

    return str(annotation).removeprefix('typing.')


def _format_default(field_info: Any) -> str:
    """Format a field default without exposing Pydantic implementation details."""
    default_factory = field_info.default_factory
    if default_factory is not None:
        if default_factory is dict:
            return '{}'
        if default_factory in {list, set, tuple}:
            return '[]'
        return '<generated>'
    return orjson.dumps(field_info.default, default=str, option=orjson.OPT_NON_STR_KEYS).decode()


def schema_to_description(schema_cls: type[BaseModel], indent: int = 0, _visited: set | None = None) -> str:
    """将 Pydantic 模型(含嵌套子模型, 类型和默认值)转换为简洁的参数说明文档.

    由本模块内的 ``format_validation_error`` 与 ``manager_help_command`` 调用, 用于为
    ``workflow_builder``, ``subgraph_builder`` 和 ``workflow_fixer`` 中的全部 manager 工具渲染参数说明.
    """
    if _visited is None:
        _visited = set()
    if schema_cls in _visited:
        return ''
    _visited.add(schema_cls)

    pad = '  ' * indent
    lines = []
    model_description = inspect.cleandoc(schema_cls.__doc__) if schema_cls.__doc__ else ''
    if model_description:
        lines.extend(f'{pad}{line}' for line in model_description.splitlines())
        if indent == 0:
            lines.append('')
    lines.append(f'{pad}{"Parameters" if indent == 0 else "Fields"}:')

    for field_name, field_info in schema_cls.model_fields.items():
        annotation = field_info.annotation
        desc = field_info.description or ''
        type_name = _format_annotation(annotation)
        requirement = 'required' if field_info.is_required() else f'optional, default={_format_default(field_info)}'
        lines.append(f'{pad}  - {field_name} ({type_name}, {requirement}): {desc}')

        nested = _extract_nested_model(annotation)
        if nested is not None:
            nested_description = schema_to_description(nested, indent + 2, _visited)
            if nested_description:
                lines.append(nested_description)

    return '\n'.join(lines)


def format_validation_error(action: str, e: ValidationError, schema_cls: type[BaseModel]) -> str:
    """将 Pydantic ``ValidationError`` 连同 ``schema_to_description`` 正确用法格式化为 Markdown.

    使用位置: ``manager_help_command`` 以及 ``workflow_builder``, ``subgraph_builder``, ``workflow_fixer``
    所用的全部 manager 工具(``tool_node_manager``, ``resource_node_manager``,
    ``utility_node_manager``, ``workflow_manager``, ``subgraph_node_manager``,
    ``subgraph_interface_manager``).
    """
    error_lines = []
    for err in e.errors():
        field = '.'.join(str(loc) for loc in err['loc'])
        msg = err['msg']
        actual = err.get('input', '<missing>')
        error_lines.append(f'  - {field}: {msg} (got: {actual!r})')
    errors_str = '\n'.join(error_lines)
    return (
        f'## Validation errors\n'
        f'Invalid params for "{action}":\n'
        f'{errors_str}\n\n'
        f'## Correct usage\n'
        f'{schema_to_description(schema_cls)}'
    )


def format_code_inputs(inputs: list[dict[str, Any]]) -> str:
    """将 CODE 节点绑定的上游文件/文本参数与 ForEach manifest 契约格式化为可读的 Markdown 说明.

    使用位置: ``services/code/coding.py`` 中的 ``run_coding_turn``, 在 ``workflow_builder``,
    ``subgraph_builder`` 和 ``workflow_fixer`` 通过 ``utility_node_manager`` 执行
    ``add_new_code`` / ``update_code`` 时为 ``simple_coding`` 智能体构建输入契约提示词.
    """
    if not inputs:
        return 'No upstream input parameters are bound to this script.'

    def format_item(item: dict[str, Any]) -> str:
        return (
            f'- `{item["parameter"]}`: {item["description"]} '
            f'(from `{item["source_node"]}`, output `{item["source_handle"]}`).'
        )

    file_inputs = [item for item in inputs if item.get('kind', 'file') != 'value']
    value_inputs = [item for item in inputs if item.get('kind') == 'value']
    sections: list[str] = []
    if file_inputs:
        sections.append(
            'This script expects the following file or directory path parameters '
            '(mounted read-only in the container):\n\n' + '\n'.join(format_item(item) for item in file_inputs)
        )
    if value_inputs:
        sections.append(
            'This script expects the following text value parameters '
            '(passed directly as literal CLI strings, not filesystem paths):\n\n'
            + '\n'.join(format_item(item) for item in value_inputs)
        )
    for item in file_inputs:
        if not (input_format := item.get('format_contract')):
            continue
        schema = input_format['schema']
        fields = ', '.join(
            f'`{field}` ({description.replace("<", "").replace(">", "")})'
            for field, description in schema['items'][0].items()
            if field != 'outputs'
        )
        note = (
            f'The input for `{item["parameter"]}` is a ForEach results directory containing '
            f'`{input_format["manifest_file"]}`. The manifest has version `{schema["version"]}` and an `items` list. '
            f'Each item contains {fields}, and `outputs`.'
        )
        ports = '; '.join(
            f'`{port["id"]}` ({port["name"]}): {port["description"]}' for port in input_format['output_ports']
        )
        if ports:
            note += f' Exported outputs: {ports}.'
        note += ' ' + input_format['path_rule']
        sections.append(note)
    return '\n\n'.join(sections)


class HelpSchema(BaseModel):
    """各工作流 manager 工具执行 ``action="help"`` 时的入参 Schema(由 ``manager_help_command`` 使用)."""

    action: str = Field(description='The action name to get detailed schema for')


def manager_help_command(
    params: dict[str, Any],
    valid_operates: dict[str, type[BaseModel] | None],
    help_msg: str,
    tool_call_id: str | None,
) -> Command:
    """统一处理 manager 工具的 ``action="help"`` 请求, 根据 ``valid_operates`` 自动生成参数文档.

    使用位置: ``workflow_builder``, ``subgraph_builder`` 和 ``workflow_fixer`` 的全部 manager 工具
    (``tool_node_manager``, ``resource_node_manager``, ``utility_node_manager``,
    ``workflow_manager``, ``subgraph_node_manager``, ``subgraph_interface_manager``).
    """
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

    if params:
        try:
            validate_param = HelpSchema.model_validate(params)
        except ValidationError as e:
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=format_validation_error('help', e, HelpSchema),
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        action_name = validate_param.action
        if action_name not in valid_operates:
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=f'Unknown action: "{action_name}". Available: {list(valid_operates.keys())}',
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        schema_cls = valid_operates[action_name]
        content = (
            f'Action "{action_name}" takes no parameters.' if schema_cls is None else schema_to_description(schema_cls)
        )
        return Command(update={'messages': [ToolMessage(content=content, tool_call_id=tool_call_id)]})

    return Command(update={'messages': [ToolMessage(content=help_msg, tool_call_id=tool_call_id)]})


def handle_formatter(handles: Sequence[Handle], *, indent: int = 2) -> list[str]:
    """将工作流节点的 ``Handle`` 列表格式化为紧凑的 Markdown 子列表(含 ``shared_writable`` 标记).

    使用位置: 由本模块 ``node_schema_formatter``, ``node_formatter`` 与 ``search_nodes_formatter``
    内部复用, 用于统一输出 ``input_handles`` 和 ``output_handles``.
    """
    prefix = ' ' * indent
    lines: list[str] = []
    for handle in handles:
        suffix = ' [shared_writable]' if handle.shared_writable else ''
        desc = handle.description.strip()
        lines.append(f'{prefix}- `{handle.name}`{suffix}: {desc}' if desc else f'{prefix}- `{handle.name}`{suffix}')
    return lines


def _format_scalar_or_json(value: Any) -> str:
    """紧凑格式化节点 data 字段值, 避免给普通单行字符串多加 JSON 引号."""
    if isinstance(value, str):
        return f'`{value}`' if '\n' not in value else value.strip()
    if isinstance(value, (dict, list)):
        return f'`{orjson.dumps(value, option=orjson.OPT_NON_STR_KEYS).decode()}`'
    return f'`{value}`'


def node_schema_formatter(
    *,
    heading: str,
    node_type: str,
    description: str,
    input_handles: Sequence[Handle],
    output_handles: Sequence[Handle],
) -> str:
    """将静态资源节点或内置 Processor 节点的类型定义格式化为紧凑 Markdown.

    使用位置: ``workflow_builder``, ``subgraph_builder`` 和 ``workflow_fixer`` 中的
    ``resource_node_manager``(``view``) 与 ``utility_node_manager``(``view`` 查看内置 Processor).
    """
    lines = [
        f'## {heading}',
        f'- type: `{node_type}`',
    ]
    if description.strip():
        lines.append(f'- description: {description.strip()}')
    if input_handles:
        lines.append('- input_handles:')
        lines.extend(handle_formatter(input_handles))
    else:
        lines.append('- input_handles: none')
    if output_handles:
        lines.append('- output_handles:')
        lines.extend(handle_formatter(output_handles))
    else:
        lines.append('- output_handles: none')
    return '\n'.join(lines)


def node_formatter(
    node: BuildNode,
    *,
    heading: str | None = None,
    include_code: bool = True,
) -> str:
    """将已添加到工作流面板上的 ``BuildNode`` 实例格式化为紧凑 Markdown.

    按节点类型输出关键信息(Tool 命令/可改参数, CODE 摘要或围栏源码, Subgraph 摘要且不倾倒嵌套
    workflow JSON, 以及输入输出句柄). 使用位置: ``workflow_builder``, ``subgraph_builder`` 和
    ``workflow_fixer`` 中的 ``tool_node_manager``(``add``), ``resource_node_manager``(``add``),
    ``utility_node_manager``(``add_processor``, ``add_exist_code``, ``add_new_code``, ``add_note``,
    ``add_downstream_summary``) 和 ``workflow_manager``(``view_node``).
    """
    lines = [
        f'## {heading}' if heading else f'## Node `{node.id}` ({node.name})',
        f'- id: `{node.id}`',
        f'- name: {node.name}',
        f'- type: `{node.type}`',
    ]

    if node.type == 'tool':
        if node.command:
            lines.append(f'- command: `{node.command}`')
        args_editable = node.data.get('modifiable_params')
        if args_editable:
            lines.append(f'- args_editable: `{args_editable}`')
    elif node.type.startswith('code_'):
        description = str(node.data.get('description') or '').strip()
        if description:
            lines.append(f'- description: {description}')
        dependencies = node.data.get('dependencies')
        if isinstance(dependencies, list) and dependencies:
            lines.append(f'- dependencies: {", ".join(f"`{dep}`" for dep in dependencies)}')
        code = node.data.get('code')
        if include_code and isinstance(code, str) and code:
            language = {'code_bash': 'bash', 'code_python': 'python', 'code_r': 'r'}.get(node.type, '')
            lines.append('- code:')
            lines.append(f'```{language}\n{code.rstrip("\n")}\n```')
    elif node.type == 'subgraph':
        for key in ('source_uid', 'execution_scope', 'description'):
            value = node.data.get(key)
            if value not in (None, ''):
                lines.append(f'- {key}: {_format_scalar_or_json(value)}')
    else:
        for key, value in node.data.items():
            if value in (None, '', [], {}):
                continue
            lines.append(f'- {key}: {_format_scalar_or_json(value)}')

    if node.input_handles:
        lines.append('- input_handles:')
        lines.extend(handle_formatter(node.input_handles))
    if node.output_handles:
        lines.append('- output_handles:')
        lines.extend(handle_formatter(node.output_handles))

    return '\n'.join(lines)


def search_nodes_formatter(nodes: list[ToolNodePublic], mappers: BidirectionalMapper) -> str:
    """将工具库检索命中的 ``ToolNodePublic`` 候选列表格式化为紧凑 Markdown.

    通过 ``BidirectionalMapper`` 将数据库 UUID 映射为临时整数检索序号, 并输出执行模式
    ``tool_type``, 功能描述, 句柄, 完整命令预览以及可改/固定参数. 使用位置:
    ``workflow_builder`` / ``subgraph_builder`` / ``workflow_fixer`` 的 ``tool_node_manager``
    (``search``, ``create``, ``_recheck_attempted_searches``), 以及 ``tool_agent`` 体系中的
    ``search_node``(``tool_validation.py``, 供 ``config_generator`` 使用), ``search_tools``
    (``vector_store.py``, 供 ``searcher/tool_node.py`` 使用) 与 ``CreateToolAgent``(``tool_creator.py``).
    """
    sections: list[str] = []
    for t in nodes:
        try:
            tool_id = mappers.get_index_by_uid(str(t.uid))
            lines = [
                f'### [{tool_id}] {t.name}',
                f'- tool_type: {int(t.tool_type)} ({t.tool_type.name})',
                f'- description: {t.description.strip()}',
            ]
            if t.input_handles:
                lines.append('- input_handles:')
                lines.extend(handle_formatter(t.input_handles))
            if t.output_handles:
                lines.append('- output_handles:')
                lines.extend(handle_formatter(t.output_handles))
            if t.complete_command:
                lines.append(f'- command: `{t.complete_command}`')
            if t.modifiable_static_params:
                lines.append(f'- args_editable: `{t.modifiable_static_params}`')
            if t.immutable_static_params:
                lines.append(f'- args_static: `{t.immutable_static_params}`')
            sections.append('\n'.join(lines))
        except TypeError:
            logger.warning(f'Failed to build block for tool "{t.name}"({t.uid})')

    return '\n\n'.join(sections)


def format_marker_registry(
    project_marks: list[ProjectFileMapping],
    sample_marks: list[tuple[SampleFiles, str]],
    workflow_drafts: list[WorkflowDraft],
) -> str:
    """将项目内已持久化和草稿中声明的文件标记按分类格式化为 Markdown 列表.

    依次列出初始资源, 已发布工作流的 ``proj:<keyword>`` / ``sample:<tag>`` 标记以及当前未发布草稿中的标记.
    使用位置: ``workflow_builder``, ``subgraph_builder`` 和 ``workflow_fixer`` 中的
    ``resource_node_manager``(``view_marks``).
    """
    draft_markers = [
        (draft, node)
        for draft in workflow_drafts
        for node in draft.nodes
        if node.type in {'project_mark', 'sample_mark'}
    ]
    if not project_marks and not sample_marks and not draft_markers:
        return 'No project or sample markers are currently registered.'

    sample_groups: dict[tuple[bool, str], dict[str, Any]] = {}
    for mark, sample_name in sample_marks:
        group = sample_groups.setdefault(
            (mark.is_dynamic, mark.tag),
            {'sample_names': set(), 'descriptions': set()},
        )
        group['sample_names'].add(sample_name)
        if mark.description:
            group['descriptions'].add(mark.description)

    sections = [
        (False, '## Initial Resources'),
        (True, '## Published Workflow Marks'),
    ]
    output: list[str] = []
    for is_dynamic, title in sections:
        entries: list[str] = []
        for mark in project_marks:
            if mark.is_dynamic == is_dynamic:
                description = mark.description or '(no description)'
                entries.append(f'- `proj:{mark.keyword}` — {description}')

        for (dynamic, tag), group in sample_groups.items():
            if dynamic != is_dynamic:
                continue
            descriptions = '; '.join(sorted(group['descriptions'])) or '(no description)'
            sample_count = len(group['sample_names'])
            entries.append(f'- `sample:{tag}` — {descriptions} [{sample_count} sample(s)]')

        output.append(title)
        output.extend(entries or ['- (none)'])

    draft_entries = []
    for draft, node in draft_markers:
        prefix = 'proj' if node.type == 'project_mark' else 'sample'
        mark_name = str(node.data.get('mark_name', ''))
        description = str(node.data.get('description', '')) or '(no description)'
        draft_entries.append(
            f'- `{prefix}:{mark_name}` — {description} '
            f'[planned by {draft.draft_id} "{draft.name}", {draft.execution_scope}]'
        )

    output.append('## Draft Workflow Marks (Not Published Yet)')
    output.extend(draft_entries or ['- (none)'])

    return '\n'.join(output)


def format_interface_ports(ports: Sequence[InterfaceInput | InterfaceOutput]) -> list[str]:
    """将子图对外接口端口(``InterfaceInput`` / ``InterfaceOutput``)格式化为 Markdown 列表项.

    使用位置: 本模块 ``format_subgraph_info``, 以及 ``workflow_builder`` / ``subgraph_builder`` 中的
    ``subgraph_node_manager``(``add``) 与 ``subgraph_interface_manager``(``save_subgraph``).
    """
    if not ports:
        return ['- None']
    lines: list[str] = []
    for port in ports:
        desc = port.description.strip()
        line = f'- `{port.id}` ({port.name})'
        if desc:
            line += f': {desc}'
        lines.append(line)
    return lines


def format_subgraph_info(
    workflow: Workflow,
    tool_images: Sequence[str],
    *,
    heading: str,
    heading_level: str = '##',
    include_ports: bool = False,
) -> str:
    """将可复用子图 ``Workflow`` 摘要(基础信息, 容器镜像及可选输入输出端口)格式化为 Markdown.

    使用位置: ``workflow_builder`` 与 ``subgraph_builder`` 中的 ``subgraph_node_manager``
    (``search``, ``view``, ``create``).
    """
    tools_text = ', '.join(tool_images) if tool_images else 'None'
    lines = [
        f'{heading_level} {heading}',
        f'- uid: `{workflow.uid}`',
        f'- name: {workflow.name}',
        f'- description: {workflow.description}',
        f'- execution_scope: `{workflow.execution_scope.name}`',
        f'- tool_images: {tools_text}',
    ]
    if include_ports:
        interface = workflow.workflow.interface
        inputs = interface.inputs if interface else []
        outputs = interface.outputs if interface else []
        lines.extend(
            ['', '### Inputs', *format_interface_ports(inputs), '', '### Outputs', *format_interface_ports(outputs)]
        )
    return '\n'.join(lines)
