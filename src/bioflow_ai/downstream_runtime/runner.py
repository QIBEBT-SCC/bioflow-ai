"""Single-process in-memory topological runner for downstream workflows."""

import contextlib
import importlib
import importlib.util
import io
import json
import os
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .fingerprint import (
    atomic_write_text,
    compute_env_hash,
    compute_node_fingerprint,
    compute_shared_code_hash,
    effective_node_params,
    load_cache_index,
    load_inputs_manifest,
    node_artifact_exists,
    resolve_entry_rel_path,
    resolve_node_output_target,
    save_cache_index,
)
from .graph_io import resolve_within_outputs
from .models import ENTRY_NODE_TYPES, GraphSpec, NodeSpec, SignatureResult
from .validation import validate_workspace


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


def _append_event(events_path: Path, event_type: str, payload: dict[str, Any]) -> None:
    record = {'timestamp': _utc_iso(), 'event': event_type, **payload}
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()


def _collect_ancestors(start_id: str, parents_map: dict[str, list[str]]) -> set[str]:
    visited: set[str] = {start_id}
    stack = [start_id]
    while stack:
        current = stack.pop()
        for parent in parents_map.get(current, []):
            if parent not in visited:
                visited.add(parent)
                stack.append(parent)
    return visited


def _collect_descendants(start_id: str, children_map: dict[str, list[str]]) -> set[str]:
    visited: set[str] = {start_id}
    stack = [start_id]
    while stack:
        current = stack.pop()
        for child in children_map.get(current, []):
            if child not in visited:
                visited.add(child)
                stack.append(child)
    return visited


def _evict_workspace_src_modules(src_dir: Path) -> None:
    resolved_src = src_dir.resolve()
    to_remove: list[str] = []
    for name, mod in list(sys.modules.items()):
        mod_file = getattr(mod, '__file__', None)
        if not mod_file:
            continue
        with contextlib.suppress(OSError, ValueError):
            if Path(mod_file).resolve().is_relative_to(resolved_src):
                to_remove.append(name)
    for name in to_remove:
        sys.modules.pop(name, None)


def _load_node_module(node_id: str, src_path: Path, nonce: str) -> tuple[str, Any]:
    module_name = f'_ds_node_{node_id}_{nonce}'
    spec = importlib.util.spec_from_file_location(module_name, src_path)
    if spec is None or spec.loader is None:
        msg = f'Unable to load Python module for node `{node_id}` from {src_path}.'
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module_name, module


def _coerce_param(kind: str, value: Any) -> Any:
    if kind == 'bool':
        return bool(value)
    if kind == 'int':
        return int(value)
    if kind == 'float':
        return float(value)
    if kind == 'str':
        return str(value)
    return value


def _format_transform_summary(node_id: str, df: Any) -> str:
    shape_line = f'[{node_id}] shape=({df.height}, {df.width})'
    schema_str = ', '.join(f'{col}: {dtype}' for col, dtype in df.schema.items())
    nulls = {col: int(df[col].null_count()) for col in df.columns}
    null_str = ', '.join(f'{col}={cnt}' for col, cnt in nulls.items())
    head_text = str(df.head(5))
    return f'{shape_line}\nschema: {schema_str}\nnull_counts: {null_str}\nhead(5):\n{head_text}'


def _build_subgraph_plan(
    graph: GraphSpec,
    topo_order: tuple[str, ...],
    mode: Literal['full', 'single_node', 'from_node'],
    target_node_id: str | None,
) -> tuple[list[str], set[str]]:
    nodes_by_id = graph.node_map()
    if mode == 'full':
        return list(topo_order), set()

    if not target_node_id or target_node_id not in nodes_by_id:
        msg = f'Target node `{target_node_id}` was not found in graph.toml.'
        raise ValueError(msg)

    parents_map: dict[str, list[str]] = {node.id: [] for node in graph.nodes}
    children_map: dict[str, list[str]] = {node.id: [] for node in graph.nodes}
    for edge in graph.edges:
        parents_map[edge.target_node].append(edge.source_node)
        children_map[edge.source_node].append(edge.target_node)

    ancestors = _collect_ancestors(target_node_id, parents_map)
    if mode == 'single_node':
        selected = ancestors
        forced = {target_node_id}
    else:
        descendants = _collect_descendants(target_node_id, children_map)
        selected = ancestors | descendants
        forced = descendants

    ordered = [node_id for node_id in topo_order if node_id in selected]
    return ordered, forced


def _restore_matplotlib_state(rc_snapshot: Any) -> None:
    mpl = sys.modules.get('matplotlib')
    if mpl is None:
        return
    pyplot = sys.modules.get('matplotlib.pyplot')
    if pyplot is not None:
        with contextlib.suppress(Exception):
            pyplot.close('all')
    target_rc = rc_snapshot if rc_snapshot is not None else getattr(mpl, 'rcParamsDefault', None)
    if target_rc is not None:
        with contextlib.suppress(Exception):
            mpl.rcParams.update(target_rc)
    with contextlib.suppress(Exception):
        mpl.rcParams['backend'] = 'Agg'


def run_pipeline(
    workspace: Path,
    *,
    mode: Literal['full', 'single_node', 'from_node'] = 'full',
    target_node_id: str | None = None,
    run_uid: str | None = None,
    print_summary: bool = True,
) -> dict[str, Any]:
    """Validate and execute a downstream workflow in one Python process with in-memory handoff."""
    os.environ['MPLBACKEND'] = 'Agg'
    ws = workspace.resolve()
    resolved_run_uid = run_uid or os.environ.get('BIOFLOW_DS_RUN_UID') or str(uuid.uuid4())

    (ws / '.cache').mkdir(parents=True, exist_ok=True)
    (ws / 'outputs').mkdir(parents=True, exist_ok=True)
    logs_root = ws / '.logs'
    run_logs_dir = logs_root / resolved_run_uid
    run_logs_dir.mkdir(parents=True, exist_ok=True)
    events_path = logs_root / '_run_events.jsonl'
    result_path = logs_root / '_run_result.json'
    events_path.write_text('', encoding='utf-8')

    started_at = _utc_iso()
    env_hash = compute_env_hash(ws)
    _append_event(
        events_path,
        'run_started',
        {'run_uid': resolved_run_uid, 'mode': mode, 'target_node_id': target_node_id, 'env_hash': env_hash},
    )

    inputs_manifest = load_inputs_manifest(ws)
    validation = validate_workspace(ws, check_data_paths=True, inputs_manifest=inputs_manifest)
    if not validation.is_valid or validation.graph is None:
        error_text = '; '.join(d.message for d in validation.diagnostics if d.level == 'error')
        result_payload: dict[str, Any] = {
            'run_uid': resolved_run_uid,
            'mode': mode,
            'target_node_id': target_node_id,
            'status': 'failed',
            'env_hash': env_hash,
            'started_at': started_at,
            'finished_at': _utc_iso(),
            'error_message': error_text or 'Workflow validation failed.',
            'diagnostics': [d.to_dict() for d in validation.diagnostics],
            'nodes': {},
        }
        _append_event(
            events_path, 'run_finished', {'run_uid': resolved_run_uid, 'status': 'failed', 'error_message': error_text}
        )
        atomic_write_text(result_path, json.dumps(result_payload, indent=2, ensure_ascii=False) + '\n')
        return result_payload

    graph = validation.graph
    nodes_by_id = graph.node_map()
    signatures = validation.signatures

    try:
        exec_order, forced_nodes = _build_subgraph_plan(graph, validation.topo_order, mode, target_node_id)
    except ValueError as error:
        error_text = str(error)
        result_payload = {
            'run_uid': resolved_run_uid,
            'mode': mode,
            'target_node_id': target_node_id,
            'status': 'failed',
            'env_hash': env_hash,
            'started_at': started_at,
            'finished_at': _utc_iso(),
            'error_message': error_text,
            'diagnostics': [],
            'nodes': {},
        }
        _append_event(
            events_path, 'run_finished', {'run_uid': resolved_run_uid, 'status': 'failed', 'error_message': error_text}
        )
        atomic_write_text(result_path, json.dumps(result_payload, indent=2, ensure_ascii=False) + '\n')
        return result_payload

    cache_index = load_cache_index(ws)
    cached_nodes_map: dict[str, Any] = cache_index.setdefault('nodes', {})
    reg_fn_ids = {node.id for node in graph.nodes if node.type not in ENTRY_NODE_TYPES}
    shared_code_hash = compute_shared_code_hash(ws, reg_fn_ids)

    upstream_map: dict[str, list[tuple[str, str, str]]] = {node.id: [] for node in graph.nodes}
    for edge in graph.edges:
        upstream_map[edge.target_node].append((edge.source_node, edge.source_handle, edge.target_handle))

    # Pre-plan which nodes are likely to run for accurate ref_count memory release.
    prelim_fps: dict[str, str] = {}
    planned_to_run: set[str] = set()
    for node_id in exec_order:
        node = nodes_by_id[node_id]
        fp = compute_node_fingerprint(
            ws,
            node,
            signatures.get(node_id),
            env_hash=env_hash,
            shared_code_hash=shared_code_hash,
            upstream_edges=[(src_id, dst_h) for src_id, _, dst_h in upstream_map[node_id]],
            upstream_fingerprints=prelim_fps,
            nodes_by_id=nodes_by_id,
            inputs_manifest=inputs_manifest,
            cache_index=cache_index,
        )
        prelim_fps[node_id] = fp
        if node.type in ENTRY_NODE_TYPES:
            continue
        entry_rec = cached_nodes_map.get(node_id)
        is_hit = (
            node_id not in forced_nodes
            and isinstance(entry_rec, dict)
            and entry_rec.get('status') == 'succeeded'
            and entry_rec.get('fingerprint') == fp
            and node_artifact_exists(ws, node, entry_rec)
            and not any(
                src_id in planned_to_run and nodes_by_id[src_id].type in {'ds_export', 'ds_code'}
                for src_id, _, _ in upstream_map[node_id]
            )
        )
        if not is_hit:
            planned_to_run.add(node_id)

    ref_count: dict[str, int] = {}
    for dst_id in planned_to_run:
        for src_id, _, _ in upstream_map[dst_id]:
            if nodes_by_id[src_id].type == 'ds_transform':
                ref_count[src_id] = ref_count.get(src_id, 0) + 1

    mem_tables: dict[str, Any] = {}
    path_outputs: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    node_results: dict[str, dict[str, Any]] = {}
    overall_status: Literal['succeeded', 'failed'] = 'succeeded'
    overall_error: str | None = None
    nonce = uuid.uuid4().hex[:8]
    real_stdout = sys.stdout
    real_stderr = sys.stderr

    src_dir_str = str(ws / 'src')
    if src_dir_str not in sys.path:
        sys.path.insert(0, src_dir_str)
    _evict_workspace_src_modules(ws / 'src')
    importlib.invalidate_caches()
    prev_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True

    try:
        for idx, node_id in enumerate(exec_order):
            node = nodes_by_id[node_id]
            sig = signatures[node_id]
            fp = compute_node_fingerprint(
                ws,
                node,
                sig,
                env_hash=env_hash,
                shared_code_hash=shared_code_hash,
                upstream_edges=[(src_id, dst_h) for src_id, _, dst_h in upstream_map[node_id]],
                upstream_fingerprints=fingerprints,
                nodes_by_id=nodes_by_id,
                inputs_manifest=inputs_manifest,
                cache_index=cache_index,
            )
            fingerprints[node_id] = fp

            if node.type in ENTRY_NODE_TYPES:
                rel_entry = resolve_entry_rel_path(ws, node, inputs_manifest) or ''
                path_outputs[node_id] = rel_entry
                node_results[node_id] = {
                    'node_id': node_id,
                    'node_type': node.type,
                    'status': 'succeeded',
                    'fingerprint': fp,
                    'output_kind': 'path',
                    'output_path': rel_entry,
                    'extra_outputs': {},
                    'log_path': None,
                    'error_message': None,
                    'duration_ms': 0,
                }
                _append_event(
                    events_path,
                    'node_succeeded',
                    {
                        'run_uid': resolved_run_uid,
                        'node_id': node_id,
                        'node_type': node.type,
                        'fingerprint': fp,
                        'output_kind': 'path',
                        'output_path': rel_entry,
                        'duration_ms': 0,
                    },
                )
                continue

            cached_entry = cached_nodes_map.get(node_id)
            can_reuse = (
                node_id not in forced_nodes
                and isinstance(cached_entry, dict)
                and cached_entry.get('status') == 'succeeded'
                and cached_entry.get('fingerprint') == fp
                and node_artifact_exists(ws, node, cached_entry)
            )
            if can_reuse and isinstance(cached_entry, dict):
                out_kind = cached_entry.get('output_kind', 'none')
                out_path = cached_entry.get('output_path')
                extra_out = cached_entry.get('extra_outputs') or {}
                if node.type in {'ds_export', 'ds_code'} and isinstance(out_path, str):
                    path_outputs[node_id] = out_path
                node_results[node_id] = {
                    'node_id': node_id,
                    'node_type': node.type,
                    'status': 'cached',
                    'fingerprint': fp,
                    'output_kind': out_kind,
                    'output_path': out_path,
                    'extra_outputs': extra_out,
                    'log_path': None,
                    'error_message': None,
                    'duration_ms': 0,
                }
                _append_event(
                    events_path,
                    'node_cached',
                    {
                        'run_uid': resolved_run_uid,
                        'node_id': node_id,
                        'node_type': node.type,
                        'fingerprint': fp,
                        'output_kind': out_kind,
                        'output_path': out_path,
                        'extra_outputs': extra_out,
                    },
                )
                if node_id in planned_to_run:
                    for src_id, _, _ in upstream_map[node_id]:
                        if nodes_by_id[src_id].type == 'ds_transform' and src_id in ref_count:
                            ref_count[src_id] -= 1
                            if ref_count[src_id] <= 0:
                                mem_tables.pop(src_id, None)
                continue

            # Execute function node
            rel_log_path = f'.logs/{resolved_run_uid}/{node_id}.log'
            log_file = ws / rel_log_path
            _append_event(
                events_path,
                'node_started',
                {
                    'run_uid': resolved_run_uid,
                    'node_id': node_id,
                    'node_type': node.type,
                    'fingerprint': fp,
                    'log_path': rel_log_path,
                },
            )

            t0 = time.monotonic()
            capture_buf = io.StringIO()
            loaded_module_name: str | None = None
            rc_snapshot: Any = None
            consumed_table_sources: list[str] = []

            try:
                os.chdir(ws)
                if 'matplotlib' in sys.modules:
                    rc_snapshot = sys.modules['matplotlib'].rcParams.copy()

                kwargs = _build_node_kwargs(
                    ws,
                    node,
                    sig,
                    upstream_map[node_id],
                    nodes_by_id,
                    mem_tables,
                    path_outputs,
                    cached_nodes_map,
                    consumed_table_sources,
                )

                src_path = ws / 'src' / f'{node_id}.py'
                with contextlib.redirect_stdout(capture_buf), contextlib.redirect_stderr(capture_buf):
                    loaded_module_name, module = _load_node_module(node_id, src_path, nonce)
                    raw_result = module.run(**kwargs)

                if Path.cwd().resolve() != ws:
                    os.chdir(ws)

                out_kind, out_rel_path, extra_outputs, summary_msg = _persist_node_output(
                    ws,
                    node,
                    sig,
                    raw_result,
                    ref_count=ref_count,
                    mem_tables=mem_tables,
                    path_outputs=path_outputs,
                )

                log_file.write_text(capture_buf.getvalue(), encoding='utf-8')
                duration_ms = int((time.monotonic() - t0) * 1000)

                cached_nodes_map[node_id] = {
                    'node_type': node.type,
                    'status': 'succeeded',
                    'fingerprint': fp,
                    'output_kind': out_kind,
                    'output_path': out_rel_path,
                    'extra_outputs': extra_outputs,
                    'updated_at': _utc_iso(),
                }
                save_cache_index(ws, cache_index)

                node_results[node_id] = {
                    'node_id': node_id,
                    'node_type': node.type,
                    'status': 'succeeded',
                    'fingerprint': fp,
                    'output_kind': out_kind,
                    'output_path': out_rel_path,
                    'extra_outputs': extra_outputs,
                    'log_path': rel_log_path,
                    'error_message': None,
                    'duration_ms': duration_ms,
                }
                _append_event(
                    events_path,
                    'node_succeeded',
                    {
                        'run_uid': resolved_run_uid,
                        'node_id': node_id,
                        'node_type': node.type,
                        'fingerprint': fp,
                        'output_kind': out_kind,
                        'output_path': out_rel_path,
                        'extra_outputs': extra_outputs,
                        'log_path': rel_log_path,
                        'duration_ms': duration_ms,
                    },
                )
                if print_summary and summary_msg:
                    real_stdout.write(summary_msg + '\n')
                    real_stdout.flush()

            except Exception as error:
                duration_ms = int((time.monotonic() - t0) * 1000)
                tb_text = traceback.format_exc()
                captured = capture_buf.getvalue()
                full_log = f'{captured}\n{tb_text}'.lstrip() if captured else tb_text
                log_file.write_text(full_log, encoding='utf-8')

                err_msg = f'{type(error).__name__}: {error}'
                prev_entry = cached_nodes_map.get(node_id)
                if isinstance(prev_entry, dict):
                    prev_entry['last_failed_fingerprint'] = fp
                    prev_entry['last_error'] = err_msg
                else:
                    cached_nodes_map[node_id] = {
                        'node_type': node.type,
                        'status': 'failed',
                        'last_failed_fingerprint': fp,
                        'last_error': err_msg,
                        'updated_at': _utc_iso(),
                    }
                save_cache_index(ws, cache_index)

                node_results[node_id] = {
                    'node_id': node_id,
                    'node_type': node.type,
                    'status': 'failed',
                    'fingerprint': fp,
                    'output_kind': 'none',
                    'output_path': None,
                    'extra_outputs': {},
                    'log_path': rel_log_path,
                    'error_message': err_msg,
                    'duration_ms': duration_ms,
                }
                _append_event(
                    events_path,
                    'node_failed',
                    {
                        'run_uid': resolved_run_uid,
                        'node_id': node_id,
                        'node_type': node.type,
                        'fingerprint': fp,
                        'log_path': rel_log_path,
                        'error_message': err_msg,
                        'duration_ms': duration_ms,
                    },
                )
                if print_summary:
                    real_stderr.write(f'[{node_id}] FAILED: {err_msg}\n{tb_text}')
                    real_stderr.flush()

                for rem_id in exec_order[idx + 1 :]:
                    rem_node = nodes_by_id[rem_id]
                    node_results[rem_id] = {
                        'node_id': rem_id,
                        'node_type': rem_node.type,
                        'status': 'cancelled',
                        'fingerprint': prelim_fps.get(rem_id),
                        'output_kind': 'none',
                        'output_path': None,
                        'extra_outputs': {},
                        'log_path': None,
                        'error_message': None,
                        'duration_ms': 0,
                    }
                    _append_event(
                        events_path,
                        'node_cancelled',
                        {'run_uid': resolved_run_uid, 'node_id': rem_id, 'node_type': rem_node.type},
                    )
                overall_status = 'failed'
                overall_error = f'Node `{node_id}` failed: {err_msg}'
                break

            finally:
                for src_id in consumed_table_sources:
                    if src_id in ref_count:
                        ref_count[src_id] -= 1
                        if ref_count[src_id] <= 0:
                            mem_tables.pop(src_id, None)
                if loaded_module_name is not None:
                    sys.modules.pop(loaded_module_name, None)
                _restore_matplotlib_state(rc_snapshot)
                os.chdir(ws)

    finally:
        sys.dont_write_bytecode = prev_dont_write_bytecode
        mem_tables.clear()
        _evict_workspace_src_modules(ws / 'src')

    result_payload = {
        'run_uid': resolved_run_uid,
        'mode': mode,
        'target_node_id': target_node_id,
        'status': overall_status,
        'env_hash': env_hash,
        'started_at': started_at,
        'finished_at': _utc_iso(),
        'error_message': overall_error,
        'diagnostics': [],
        'nodes': node_results,
    }
    _append_event(
        events_path,
        'run_finished',
        {
            'run_uid': resolved_run_uid,
            'status': overall_status,
            'error_message': overall_error,
        },
    )
    atomic_write_text(result_path, json.dumps(result_payload, indent=2, ensure_ascii=False) + '\n')
    return result_payload


def _build_node_kwargs(
    workspace: Path,
    node: NodeSpec,
    sig: SignatureResult,
    incoming_edges: list[tuple[str, str, str]],
    nodes_by_id: dict[str, NodeSpec],
    mem_tables: dict[str, Any],
    path_outputs: dict[str, str],
    cached_nodes_map: dict[str, Any],
    consumed_table_sources: list[str],
) -> dict[str, Any]:
    edge_by_target = {dst_handle: src_id for src_id, _, dst_handle in incoming_edges}
    kwargs: dict[str, Any] = {}

    for handle in sig.input_handles:
        src_id = edge_by_target.get(handle.name)
        if src_id is None:
            kwargs[handle.name] = None
            continue
        if handle.kind == 'table':
            if src_id not in mem_tables:
                import polars as pl

                cache_file = workspace / '.cache' / f'{src_id}.parquet'
                mem_tables[src_id] = pl.read_parquet(cache_file)
            kwargs[handle.name] = mem_tables[src_id]
            consumed_table_sources.append(src_id)
        elif handle.kind == 'path':
            rel_out = path_outputs.get(src_id)
            if rel_out is None:
                src_cached = cached_nodes_map.get(src_id, {})
                if isinstance(src_cached, dict) and isinstance(src_cached.get('output_path'), str):
                    rel_out = src_cached['output_path']
            if rel_out is None:
                src_node = nodes_by_id[src_id]
                msg = f'Missing resolved path output from upstream `{src_id}` ({src_node.type}).'
                raise FileNotFoundError(msg)
            kwargs[handle.name] = Path(rel_out)

    merged_params = effective_node_params(node, sig)
    for param in sig.params:
        kwargs[param.name] = _coerce_param(param.kind, merged_params[param.name])

    if sig.has_output_dir:
        kwargs['output_dir'] = Path('outputs')

    return kwargs


def _persist_node_output(
    workspace: Path,
    node: NodeSpec,
    sig: SignatureResult,
    raw_result: Any,
    *,
    ref_count: dict[str, int],
    mem_tables: dict[str, Any],
    path_outputs: dict[str, str],
) -> tuple[str, str | None, dict[str, Any], str]:
    if node.type == 'ds_transform':
        import polars as pl

        if not isinstance(raw_result, pl.DataFrame):
            msg = f'Node `{node.id}` (`ds_transform`) must return a polars.DataFrame, got {type(raw_result).__name__}.'
            raise TypeError(msg)
        rel_parquet = f'.cache/{node.id}.parquet'
        parquet_path = workspace / rel_parquet
        tmp_parquet = parquet_path.with_name(f'.{node.id}.{os.getpid()}.parquet.tmp')
        raw_result.write_parquet(tmp_parquet)
        tmp_parquet.replace(parquet_path)
        if ref_count.get(node.id, 0) > 0:
            mem_tables[node.id] = raw_result
        columns = [{'name': col, 'dtype': str(dtype)} for col, dtype in raw_result.schema.items()]
        extra = {'shape': [raw_result.height, raw_result.width], 'columns': columns}
        return 'table', rel_parquet, extra, _format_transform_summary(node.id, raw_result)

    if node.type == 'ds_plot':
        from matplotlib.figure import Figure  # ty: ignore[unresolved-import]

        if not isinstance(raw_result, Figure):
            msg = (
                f'Node `{node.id}` (`ds_plot`) must return a matplotlib.figure.Figure, got {type(raw_result).__name__}.'
            )
            raise TypeError(msg)
        target_png_rel = resolve_node_output_target(node) or f'outputs/{node.id}.png'
        png_path = resolve_within_outputs(workspace, Path(target_png_rel))
        svg_path = png_path.with_suffix('.svg')
        png_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_png = png_path.with_name(f'.{png_path.name}.{os.getpid()}.tmp')
        tmp_svg = svg_path.with_name(f'.{svg_path.name}.{os.getpid()}.tmp')
        raw_result.savefig(tmp_png, dpi=300, bbox_inches='tight', format='png')
        raw_result.savefig(tmp_svg, bbox_inches='tight', format='svg')
        tmp_png.replace(png_path)
        tmp_svg.replace(svg_path)
        svg_rel = svg_path.relative_to(workspace).as_posix()
        return 'image', target_png_rel, {'svg': svg_rel}, f'[{node.id}] saved {target_png_rel} (+ {svg_rel})'

    if node.type == 'ds_export':
        if not isinstance(raw_result, Path):
            msg = f'Node `{node.id}` (`ds_export`) must return a pathlib.Path, got {type(raw_result).__name__}.'
            raise TypeError(msg)
        resolved = resolve_within_outputs(workspace, raw_result, allow_root=False)
        if not resolved.is_file():
            msg = f'Node `{node.id}` (`ds_export`) returned `{raw_result}`, which does not exist as a file.'
            raise FileNotFoundError(msg)
        rel_out = resolved.relative_to(workspace).as_posix()
        path_outputs[node.id] = rel_out
        return 'path', rel_out, {}, f'[{node.id}] exported {rel_out} ({resolved.stat().st_size} bytes)'

    if node.type == 'ds_code':
        if raw_result is None and sig.return_kind == 'none':
            rel_out = 'outputs'
        elif isinstance(raw_result, Path):
            resolved = resolve_within_outputs(workspace, raw_result, allow_root=True)
            if not resolved.exists():
                msg = f'Node `{node.id}` (`ds_code`) returned `{raw_result}`, which does not exist.'
                raise FileNotFoundError(msg)
            rel_out = resolved.relative_to(workspace).as_posix()
        else:
            msg = f'Node `{node.id}` (`ds_code`) returned unexpected type {type(raw_result).__name__}.'
            raise TypeError(msg)
        path_outputs[node.id] = rel_out
        return 'path', rel_out, {}, f'[{node.id}] completed -> {rel_out}'

    return 'none', None, {}, ''
