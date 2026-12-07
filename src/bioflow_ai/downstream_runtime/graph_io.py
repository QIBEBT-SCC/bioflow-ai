"""Pure-stdlib graph.toml and pyproject.toml reader, serializer, and path helpers."""

import json
import keyword
import math
import re
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

from .models import Diagnostic, EdgeSpec, GraphSpec, NodeSpec

NODE_ID_PATTERN = re.compile(r'^[a-zA-Z][a-zA-Z0-9_]*$')
_PEP508_NAME_RE = re.compile(r'^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)')
_MIN_OUTPUT_PARTS = 2


class _UnsetType:
    pass


_UNSET = _UnsetType()


def validate_node_id(node_id: str) -> str | None:
    """Validate that a node ID is a safe Python module identifier and not a keyword."""
    if not isinstance(node_id, str) or not NODE_ID_PATTERN.match(node_id):
        return f'Node id {node_id!r} must match ^[a-zA-Z][a-zA-Z0-9_]*$.'
    if keyword.iskeyword(node_id):
        return f'Node id {node_id!r} cannot be a Python keyword.'
    return None


def validate_output_rel_path(rel_path: str, *, require_png: bool = False) -> tuple[str | None, str | None]:
    """Validate and normalize a relative output path under ``outputs/``."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None, 'Output path must be a non-empty relative path under `outputs/`.'
    if '\\' in rel_path:
        return None, f'Output path {rel_path!r} must use forward slashes.'
    posix = PurePosixPath(rel_path.strip())
    if posix.is_absolute() or '..' in posix.parts:
        return None, f'Output path {rel_path!r} must be relative and cannot contain `..`.'
    parts = [part for part in posix.parts if part != '.']
    if len(parts) < _MIN_OUTPUT_PARTS or parts[0] != 'outputs':
        return None, f'Output path {rel_path!r} must live inside `outputs/` (e.g. `outputs/chart.png`).'
    normalized = '/'.join(parts)
    if require_png and not normalized.lower().endswith('.png'):
        return None, f'Plot output path {rel_path!r} must end with `.png`.'
    return normalized, None


def resolve_within_outputs(workspace: Path, candidate: Path, *, allow_root: bool = False) -> Path:
    """Resolve ``candidate`` inside ``workspace/outputs`` and reject escapes."""
    outputs_root = (workspace / 'outputs').resolve()
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()
    if not resolved.is_relative_to(outputs_root):
        msg = f'Path {candidate!s} resolves outside `outputs/`.'
        raise ValueError(msg)
    if not allow_root and resolved == outputs_root:
        msg = 'Returned path must point to a file or subdirectory inside `outputs/`, not `outputs/` itself.'
        raise ValueError(msg)
    return resolved


def _split_endpoint(raw: Any, field_name: str, edge_idx: int) -> tuple[str, str, Diagnostic | None]:
    if not isinstance(raw, str) or '.' not in raw:
        return (
            '',
            '',
            Diagnostic(
                level='error',
                code='INVALID_EDGE_FORMAT',
                message=f'Edge #{edge_idx + 1} `{field_name}` must use `<node_id>.<handle>` format, got {raw!r}.',
            ),
        )
    node_id, handle = raw.split('.', 1)
    if not node_id or not handle:
        return (
            '',
            '',
            Diagnostic(
                level='error',
                code='INVALID_EDGE_FORMAT',
                message=f'Edge #{edge_idx + 1} `{field_name}` must use `<node_id>.<handle>` format, got {raw!r}.',
            ),
        )
    return node_id, handle, None


def parse_graph_toml(text: str) -> tuple[GraphSpec | None, list[Diagnostic]]:
    """Parse ``graph.toml`` text into a ``GraphSpec`` and structural diagnostics."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        return None, [
            Diagnostic(
                level='error',
                code='INVALID_GRAPH_TOML',
                message=f'Invalid graph.toml syntax: {error}',
                line=getattr(error, 'lineno', None),
                column=getattr(error, 'colno', None),
            )
        ]

    diagnostics: list[Diagnostic] = []
    raw_nodes = raw.get('nodes', [])
    raw_edges = raw.get('edges', [])

    if not isinstance(raw_nodes, list):
        diagnostics.append(
            Diagnostic(level='error', code='INVALID_GRAPH_SCHEMA', message='`nodes` in graph.toml must be an array.')
        )
        raw_nodes = []
    if not isinstance(raw_edges, list):
        diagnostics.append(
            Diagnostic(level='error', code='INVALID_GRAPH_SCHEMA', message='`edges` in graph.toml must be an array.')
        )
        raw_edges = []

    nodes: list[NodeSpec] = []
    for idx, item in enumerate(raw_nodes):
        if not isinstance(item, dict):
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='INVALID_NODE_ENTRY',
                    message=f'Node entry #{idx + 1} must be a TOML table.',
                )
            )
            continue
        node_id = item.get('id')
        node_type = item.get('type')
        if not isinstance(node_id, str) or not node_id:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MISSING_NODE_ID',
                    message=f'Node entry #{idx + 1} is missing string field `id`.',
                )
            )
            continue
        if not isinstance(node_type, str) or not node_type:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MISSING_NODE_TYPE',
                    message=f'Node `{node_id}` is missing string field `type`.',
                    node_id=node_id,
                )
            )
            continue
        raw_params = item.get('params', {})
        if not isinstance(raw_params, dict):
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='INVALID_NODE_PARAMS',
                    message=f'Node `{node_id}` `params` must be a TOML table.',
                    node_id=node_id,
                )
            )
            raw_params = {}
        nodes.append(
            NodeSpec(
                id=node_id,
                type=node_type,
                mark_name=item.get('mark_name') if isinstance(item.get('mark_name'), str) else None,
                keyword=item.get('keyword') if isinstance(item.get('keyword'), str) else None,
                output=item.get('output') if isinstance(item.get('output'), str) else None,
                label=item.get('label') if isinstance(item.get('label'), str) else None,
                params=dict(raw_params),
            )
        )

    edges: list[EdgeSpec] = []
    for idx, item in enumerate(raw_edges):
        if not isinstance(item, dict):
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='INVALID_EDGE_ENTRY',
                    message=f'Edge entry #{idx + 1} must be a TOML table.',
                )
            )
            continue
        src_node, src_handle, src_diag = _split_endpoint(item.get('from'), 'from', idx)
        if src_diag is not None:
            diagnostics.append(src_diag)
            continue
        dst_node, dst_handle, dst_diag = _split_endpoint(item.get('to'), 'to', idx)
        if dst_diag is not None:
            diagnostics.append(dst_diag)
            continue
        edges.append(
            EdgeSpec(
                source_node=src_node,
                source_handle=src_handle,
                target_node=dst_node,
                target_handle=dst_handle,
            )
        )

    return GraphSpec(nodes=tuple(nodes), edges=tuple(edges)), diagnostics


def load_graph(workspace: Path) -> tuple[GraphSpec | None, list[Diagnostic]]:
    """Load and parse ``workspace/graph.toml``."""
    graph_path = workspace / 'graph.toml'
    if not graph_path.is_file():
        return None, [
            Diagnostic(
                level='error',
                code='MISSING_GRAPH_TOML',
                message='Missing `graph.toml` in downstream workspace.',
            )
        ]
    return parse_graph_toml(graph_path.read_text(encoding='utf-8'))


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f'Non-finite float cannot be serialized to TOML: {value!r}'
            raise ValueError(msg)
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return '[' + ', '.join(_format_toml_value(item) for item in value) + ']'
    msg = f'Unsupported TOML parameter value type: {type(value).__name__}'
    raise TypeError(msg)


def _format_toml_key(key: str) -> str:
    if re.fullmatch(r'[A-Za-z0-9_-]+', key):
        return key
    return json.dumps(key, ensure_ascii=False)


def format_node_toml_block(node: NodeSpec) -> str:
    """Serialize a single ``[[nodes]]`` entry into TOML."""
    lines = [
        '[[nodes]]',
        f'id = {_format_toml_value(node.id)}',
        f'type = {_format_toml_value(node.type)}',
    ]
    if node.label is not None:
        lines.append(f'label = {_format_toml_value(node.label)}')
    if node.mark_name is not None:
        lines.append(f'mark_name = {_format_toml_value(node.mark_name)}')
    if node.keyword is not None:
        lines.append(f'keyword = {_format_toml_value(node.keyword)}')
    if node.output is not None:
        lines.append(f'output = {_format_toml_value(node.output)}')
    if node.params:
        lines.append('[nodes.params]')
        for key, value in node.params.items():
            lines.append(f'{_format_toml_key(key)} = {_format_toml_value(value)}')
    return '\n'.join(lines) + '\n'


def dump_graph_toml(graph: GraphSpec) -> str:
    """Serialize a ``GraphSpec`` into clean deterministic ``graph.toml`` text."""
    sections = [format_node_toml_block(node) for node in graph.nodes]
    sections.extend(
        '\n'.join(
            [
                '[[edges]]',
                f'from = {_format_toml_value(f"{edge.source_node}.{edge.source_handle}")}',
                f'to = {_format_toml_value(f"{edge.target_node}.{edge.target_handle}")}',
            ]
        )
        + '\n'
        for edge in graph.edges
    )
    if not sections:
        return ''
    return '\n'.join(sections)


def patch_graph_toml_node(
    raw_text: str,
    node_id: str,
    *,
    params: dict[str, Any] | None = None,
    output: str | None | _UnsetType = _UNSET,
    label: str | None | _UnsetType = _UNSET,
    mark_name: str | None | _UnsetType = _UNSET,
    keyword: str | None | _UnsetType = _UNSET,
) -> str:
    """Update a single node block in ``graph.toml`` while preserving comments elsewhere."""
    graph, diags = parse_graph_toml(raw_text)
    if graph is None or diags:
        msg = f'Cannot patch invalid graph.toml: {diags[0].message if diags else "parse error"}'
        raise ValueError(msg)

    target_node = graph.node_map().get(node_id)
    if target_node is None:
        msg = f'Node `{node_id}` not found in graph.toml.'
        raise KeyError(msg)

    updated_node = NodeSpec(
        id=target_node.id,
        type=target_node.type,
        mark_name=target_node.mark_name if isinstance(mark_name, _UnsetType) else mark_name,
        keyword=target_node.keyword if isinstance(keyword, _UnsetType) else keyword,
        output=target_node.output if isinstance(output, _UnsetType) else output,
        label=target_node.label if isinstance(label, _UnsetType) else label,
        params=dict(params) if params is not None else dict(target_node.params),
    )

    header_matches = list(re.finditer(r'(?m)^[ \t]*\[\[(nodes|edges)\]\][ \t]*(?:#.*)?$', raw_text))
    for idx, match in enumerate(header_matches):
        if match.group(1) != 'nodes':
            continue
        start = match.start()
        next_start = header_matches[idx + 1].start() if idx + 1 < len(header_matches) else len(raw_text)
        end = next_start
        if next_start < len(raw_text):
            # Keep comment lines that sit immediately before the next section header intact.
            section_lines = raw_text[start:next_start].splitlines(keepends=True)
            while section_lines and (section_lines[-1].strip() == '' or section_lines[-1].lstrip().startswith('#')):
                end -= len(section_lines.pop())
        block_text = raw_text[start:end]
        try:
            parsed_block = tomllib.loads(block_text)
        except tomllib.TOMLDecodeError:
            continue
        block_nodes = parsed_block.get('nodes')
        if isinstance(block_nodes, list) and len(block_nodes) == 1 and block_nodes[0].get('id') == node_id:
            replacement = format_node_toml_block(updated_node)
            if end < len(raw_text) and not replacement.endswith('\n\n'):
                replacement += '\n'
            candidate = raw_text[:start] + replacement + raw_text[end:]
            reparsed, reparsed_diags = parse_graph_toml(candidate)
            if reparsed is not None and not reparsed_diags:
                return candidate
            break

    rebuilt = GraphSpec(
        nodes=tuple(updated_node if node.id == node_id else node for node in graph.nodes),
        edges=graph.edges,
    )
    return dump_graph_toml(rebuilt)


def normalize_pep508_name(requirement: str) -> str | None:
    """Extract and normalize the distribution name from a PEP 508 dependency specifier."""
    match = _PEP508_NAME_RE.match(requirement.strip())
    if not match:
        return None
    return re.sub(r'[-_.]+', '-', match.group(1)).lower()


def parse_pyproject_dependencies(workspace: Path) -> tuple[list[str], list[str], set[str]]:
    """Read raw runtime/dev dependency strings and normalized runtime package names."""
    pyproject_path = workspace / 'pyproject.toml'
    if not pyproject_path.is_file():
        return [], [], set()
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
    except tomllib.TOMLDecodeError:
        return [], [], set()

    project_table = data.get('project')
    raw_deps: list[str] = []
    if isinstance(project_table, dict) and isinstance(project_table.get('dependencies'), list):
        raw_deps = [str(item) for item in project_table['dependencies'] if isinstance(item, str)]

    dev_groups = data.get('dependency-groups')
    raw_dev_deps: list[str] = []
    if isinstance(dev_groups, dict) and isinstance(dev_groups.get('dev'), list):
        raw_dev_deps = [str(item) for item in dev_groups['dev'] if isinstance(item, str)]

    normalized = {name for dep in raw_deps if (name := normalize_pep508_name(dep)) is not None}
    return raw_deps, raw_dev_deps, normalized
