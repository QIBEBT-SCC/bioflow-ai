"""Static graph, signature, parameter, and dependency validation."""

from collections import deque
from pathlib import Path
from typing import Any

from .graph_io import (
    load_graph,
    parse_pyproject_dependencies,
    validate_node_id,
    validate_output_rel_path,
)
from .models import (
    ENTRY_NODE_TYPES,
    FUNCTION_NODE_TYPES,
    NODE_TYPES,
    AvailableInputInfo,
    Diagnostic,
    GraphSpec,
    HandleSpec,
    NodeSpec,
    ParamSpec,
    SignatureResult,
    ValidationResult,
)
from .signature import entry_node_signature, parse_node_signature


def _validate_param_value(param: ParamSpec, value: Any, node_id: str) -> Diagnostic | None:
    if param.kind == 'bool':
        if not isinstance(value, bool):
            return Diagnostic(
                level='error',
                code='INVALID_PARAM_VALUE',
                message=f'Parameter `{param.name}` on node `{node_id}` must be a boolean.',
                node_id=node_id,
            )
        return None

    if param.kind == 'int':
        if isinstance(value, bool) or not isinstance(value, int):
            return Diagnostic(
                level='error',
                code='INVALID_PARAM_VALUE',
                message=f'Parameter `{param.name}` on node `{node_id}` must be an integer.',
                node_id=node_id,
            )
        return None

    if param.kind == 'float':
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return Diagnostic(
                level='error',
                code='INVALID_PARAM_VALUE',
                message=f'Parameter `{param.name}` on node `{node_id}` must be a number.',
                node_id=node_id,
            )
        return None

    if param.kind == 'str':
        if not isinstance(value, str):
            return Diagnostic(
                level='error',
                code='INVALID_PARAM_VALUE',
                message=f'Parameter `{param.name}` on node `{node_id}` must be a string.',
                node_id=node_id,
            )
        return None

    if param.kind == 'select':
        matched = any(type(value) is type(opt) and value == opt for opt in param.options)
        if not matched:
            return Diagnostic(
                level='error',
                code='INVALID_PARAM_VALUE',
                message=(
                    f'Parameter `{param.name}` on node `{node_id}` value {value!r} '
                    f'must be one of {list(param.options)}.'
                ),
                node_id=node_id,
            )
        return None

    return None


def _validate_entry_node(
    workspace: Path,
    node: NodeSpec,
    *,
    available_inputs: dict[str, AvailableInputInfo] | None,
    check_data_paths: bool,
    inputs_manifest: dict[str, str] | None,
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    if node.type == 'ds_sample_collection':
        if not node.mark_name:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MISSING_ENTRY_MARK',
                    message=f'Entry node `{node.id}` (`ds_sample_collection`) requires `mark_name`.',
                    node_id=node.id,
                )
            )
            return diagnostics
        if available_inputs is not None:
            if f'sample_collection:{node.mark_name}' not in available_inputs:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='UNKNOWN_ENTRY_RESOURCE',
                        message=f'Sample collection `{node.mark_name}` is not available in this project.',
                        node_id=node.id,
                    )
                )
        elif check_data_paths:
            key = f'sample_collection:{node.mark_name}'
            rel_path = (inputs_manifest or {}).get(key) or f'data/collections/{node.mark_name}'
            if not (workspace / rel_path).is_dir():
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='MISSING_DATA_PATH',
                        message=f'Sample collection directory `{rel_path}` does not exist.',
                        node_id=node.id,
                    )
                )
        return diagnostics

    if node.type == 'ds_project_file':
        if not node.keyword:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MISSING_ENTRY_KEYWORD',
                    message=f'Entry node `{node.id}` (`ds_project_file`) requires `keyword`.',
                    node_id=node.id,
                )
            )
            return diagnostics
        kw = node.keyword.removeprefix('proj:')
        if available_inputs is not None:
            if f'project_mark:{kw}' not in available_inputs and f'project_file:{kw}' not in available_inputs:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='UNKNOWN_ENTRY_RESOURCE',
                        message=f'Project resource `proj:{kw}` is not available (or is an unmaterialized prefix).',
                        node_id=node.id,
                    )
                )
        elif check_data_paths:
            manifest = inputs_manifest or {}
            rel_path = manifest.get(f'project_mark:{kw}') or manifest.get(f'project_file:{kw}')
            if rel_path is not None:
                exists = (workspace / rel_path).exists()
            else:
                exists = (workspace / 'data' / 'project_marks' / kw).exists() or (
                    workspace / 'data' / 'project_files' / kw
                ).exists()
            if not exists:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='MISSING_DATA_PATH',
                        message=f'Project resource `proj:{kw}` was not found under `data/`.',
                        node_id=node.id,
                    )
                )
    return diagnostics


def validate_workspace(
    workspace: Path,
    *,
    available_inputs: dict[str, AvailableInputInfo] | None = None,
    check_data_paths: bool = True,
    inputs_manifest: dict[str, str] | None = None,
    graph_override: GraphSpec | None = None,
    source_overrides: dict[str, str] | None = None,
    pyproject_override: Path | None = None,
) -> ValidationResult:
    """Validate ``graph.toml``, node AST signatures, edges, DAG acyclicity, and dependencies."""
    if graph_override is None:
        graph, parse_diags = load_graph(workspace)
    else:
        graph, parse_diags = graph_override, []

    if graph is None:
        return ValidationResult(graph=None, diagnostics=tuple(parse_diags))

    diagnostics: list[Diagnostic] = list(parse_diags)
    signatures: dict[str, SignatureResult] = {}
    seen_ids: set[str] = set()
    plot_outputs: dict[str, str] = {}
    nodes_by_id: dict[str, NodeSpec] = {}
    has_transform = False
    has_plot = False

    for node in graph.nodes:
        id_err = validate_node_id(node.id)
        if id_err is not None:
            diagnostics.append(Diagnostic(level='error', code='INVALID_NODE_ID', message=id_err, node_id=node.id))
        if node.id in seen_ids:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='DUPLICATE_NODE_ID',
                    message=f'Duplicate node id `{node.id}` in graph.toml.',
                    node_id=node.id,
                )
            )
            continue
        seen_ids.add(node.id)
        nodes_by_id[node.id] = node

        if node.type not in NODE_TYPES:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_NODE_TYPE',
                    message=f'Unsupported node type {node.type!r} on `{node.id}`.',
                    node_id=node.id,
                )
            )
            continue

        if node.type in ENTRY_NODE_TYPES:
            signatures[node.id] = entry_node_signature(node.type)
            diagnostics.extend(
                _validate_entry_node(
                    workspace,
                    node,
                    available_inputs=available_inputs,
                    check_data_paths=check_data_paths,
                    inputs_manifest=inputs_manifest,
                )
            )
            continue

        if node.type == 'ds_transform':
            has_transform = True
        elif node.type == 'ds_plot':
            has_plot = True

        if source_overrides is not None and node.id in source_overrides:
            source_text = source_overrides[node.id]
        else:
            src_file = workspace / 'src' / f'{node.id}.py'
            if not src_file.is_file():
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='MISSING_NODE_SOURCE',
                        message=f'Missing source file `src/{node.id}.py` for node `{node.id}`.',
                        node_id=node.id,
                    )
                )
                continue
            source_text = src_file.read_text(encoding='utf-8')

        sig = parse_node_signature(node.type, source_text, node_id=node.id)
        signatures[node.id] = sig
        diagnostics.extend(sig.diagnostics)

        param_map = {param.name: param for param in sig.params}
        for key, value in node.params.items():
            if key not in param_map:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='UNKNOWN_PARAM',
                        message=f'Unknown parameter `{key}` configured on node `{node.id}`.',
                        node_id=node.id,
                    )
                )
                continue
            val_diag = _validate_param_value(param_map[key], value, node.id)
            if val_diag is not None:
                diagnostics.append(val_diag)

        if sig.is_valid:
            diagnostics.extend(
                Diagnostic(
                    level='error',
                    code='MISSING_REQUIRED_PARAM',
                    message=f'Required parameter `{param.name}` on node `{node.id}` has no default or override.',
                    node_id=node.id,
                )
                for param in sig.params
                if param.required and param.name not in node.params
            )

        if node.type == 'ds_plot':
            target_output = node.output or f'outputs/{node.id}.png'
            normalized_out, out_err = validate_output_rel_path(target_output, require_png=True)
            if out_err is not None or normalized_out is None:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='INVALID_PLOT_OUTPUT',
                        message=out_err or 'Invalid plot output path.',
                        node_id=node.id,
                    )
                )
            elif normalized_out in plot_outputs:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='DUPLICATE_PLOT_OUTPUT',
                        message=(
                            f'Plot output `{normalized_out}` on `{node.id}` conflicts with `{plot_outputs[normalized_out]}`.'
                        ),
                        node_id=node.id,
                    )
                )
            else:
                plot_outputs[normalized_out] = node.id
        elif node.output is not None:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNSUPPORTED_NODE_OUTPUT_FIELD',
                    message=f'Only `ds_plot` nodes may declare `output` in graph.toml (found on `{node.id}`).',
                    node_id=node.id,
                )
            )

    incoming_edges: dict[tuple[str, str], int] = {}
    adjacency: dict[str, list[str]] = {node.id: [] for node in graph.nodes if node.id in nodes_by_id}
    in_degree: dict[str, int] = dict.fromkeys(adjacency, 0)

    for edge in graph.edges:
        if edge.source_node not in nodes_by_id:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_EDGE_NODE',
                    message=f'Edge source node `{edge.source_node}` does not exist.',
                )
            )
            continue
        if edge.target_node not in nodes_by_id:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_EDGE_NODE',
                    message=f'Edge target node `{edge.target_node}` does not exist.',
                )
            )
            continue
        if edge.source_node == edge.target_node:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='SELF_LOOP',
                    message=f'Self-loop edge on node `{edge.source_node}` is not allowed.',
                    node_id=edge.target_node,
                )
            )
            continue

        src_sig = signatures.get(edge.source_node)
        dst_sig = signatures.get(edge.target_node)
        src_handle: HandleSpec | None = (
            next((h for h in src_sig.output_handles if h.name == edge.source_handle), None)
            if src_sig is not None
            else None
        )
        dst_handle: HandleSpec | None = (
            next((h for h in dst_sig.input_handles if h.name == edge.target_handle), None)
            if dst_sig is not None
            else None
        )

        if src_sig is not None and src_sig.is_valid and src_handle is None:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_SOURCE_HANDLE',
                    message=f'Node `{edge.source_node}` has no output handle `{edge.source_handle}`.',
                    node_id=edge.source_node,
                )
            )
        if dst_sig is not None and dst_sig.is_valid and dst_handle is None:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='UNKNOWN_TARGET_HANDLE',
                    message=f'Node `{edge.target_node}` has no input handle `{edge.target_handle}`.',
                    node_id=edge.target_node,
                )
            )

        if src_handle is not None and dst_handle is not None:
            if src_handle.kind == 'image':
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='HANDLE_KIND_MISMATCH',
                        message=f'Image output `{edge.source_node}.{edge.source_handle}` cannot be wired into a node input.',
                        node_id=edge.target_node,
                    )
                )
            elif src_handle.kind != dst_handle.kind:
                diagnostics.append(
                    Diagnostic(
                        level='error',
                        code='HANDLE_KIND_MISMATCH',
                        message=(
                            f'Handle kind mismatch: `{edge.source_node}.{edge.source_handle}` ({src_handle.kind}) '
                            f'cannot connect to `{edge.target_node}.{edge.target_handle}` ({dst_handle.kind}).'
                        ),
                        node_id=edge.target_node,
                    )
                )

        target_key = (edge.target_node, edge.target_handle)
        incoming_edges[target_key] = incoming_edges.get(target_key, 0) + 1
        if incoming_edges[target_key] > 1:
            diagnostics.append(
                Diagnostic(
                    level='error',
                    code='MULTIPLE_INCOMING_EDGES',
                    message=f'Input handle `{edge.target_node}.{edge.target_handle}` accepts at most one incoming edge.',
                    node_id=edge.target_node,
                )
            )

        adjacency[edge.source_node].append(edge.target_node)
        in_degree[edge.target_node] += 1

    for node_id, node in nodes_by_id.items():
        if node.type not in FUNCTION_NODE_TYPES:
            continue
        sig = signatures.get(node_id)
        if sig is None or not sig.is_valid:
            continue
        diagnostics.extend(
            Diagnostic(
                level='error',
                code='MISSING_REQUIRED_INPUT',
                message=f'Required input handle `{node_id}.{handle.name}` ({handle.kind}) is not connected.',
                node_id=node_id,
            )
            for handle in sig.input_handles
            if handle.required and incoming_edges.get((node_id, handle.name), 0) == 0
        )

    queue: deque[str] = deque(node_id for node_id, deg in in_degree.items() if deg == 0)
    topo_order: list[str] = []
    while queue:
        current = queue.popleft()
        topo_order.append(current)
        for nxt in adjacency[current]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo_order) != len(adjacency):
        diagnostics.append(
            Diagnostic(
                level='error',
                code='GRAPH_CYCLE',
                message='Downstream workflow graph contains a cycle.',
            )
        )
        topo_order = []

    _, _, normalized_deps = parse_pyproject_dependencies(pyproject_override or workspace)
    if has_transform and 'polars' not in normalized_deps:
        diagnostics.append(
            Diagnostic(
                level='error',
                code='MISSING_DEPENDENCY',
                message='Workflow has `ds_transform` nodes, but `polars` is not declared in pyproject.toml. Run `uv add polars`.',
            )
        )
    if has_plot and 'matplotlib' not in normalized_deps:
        diagnostics.append(
            Diagnostic(
                level='error',
                code='MISSING_DEPENDENCY',
                message='Workflow has `ds_plot` nodes, but `matplotlib` is not declared in pyproject.toml. Run `uv add matplotlib`.',
            )
        )

    return ValidationResult(
        graph=graph,
        signatures=signatures,
        topo_order=tuple(topo_order),
        diagnostics=tuple(diagnostics),
    )
