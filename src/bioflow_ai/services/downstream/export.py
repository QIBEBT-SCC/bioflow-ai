"""Standalone reproducible Python project ZIP exporter for downstream workflows."""

from __future__ import annotations

import contextlib
import json
import os
import pprint
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from bioflow_ai.downstream_runtime.fingerprint import resolve_node_output_target
from bioflow_ai.downstream_runtime.models import ENTRY_NODE_TYPES
from bioflow_ai.downstream_runtime.validation import validate_workspace
from bioflow_ai.services.downstream.workflow import DownstreamValidationError, _require_workflow
from bioflow_ai.services.downstream.workspace import (
    build_available_input_map,
    list_available_inputs,
    resolve_host_entry_paths,
)
from bioflow_ai.utils.file.paths import to_safe_path_segment

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.orm import Session

    from bioflow_ai.downstream_runtime.models import GraphSpec, SignatureResult

DEFAULT_MAX_DATA_MB = 50
_BYTES_PER_MB = 1024 * 1024
_ASCII_FILENAME_RE = re.compile(r'[^a-zA-Z0-9._-]+')


@dataclass(frozen=True)
class DownstreamExportPackage:
    """Temporary ZIP export bundle on disk and safe download filename."""

    filename: str
    ascii_filename: str
    archive_path: Path


def cleanup_export_archive(archive_path: Path) -> None:
    """Delete a temporary export ZIP archive after response streaming completes."""
    with contextlib.suppress(OSError):
        archive_path.unlink(missing_ok=True)


def build_content_disposition(pkg: DownstreamExportPackage) -> str:
    """Return an RFC 6266 Content-Disposition header safe for both ASCII and UTF-8 filenames."""
    encoded = quote(pkg.filename, safe='')
    return f'attachment; filename="{pkg.ascii_filename}"; filename*=UTF-8\'\'{encoded}'


def _measure_path(path: Path) -> tuple[int, int, list[tuple[Path, Path]]]:
    """Return ``(total_bytes, file_count, [(host_file, rel_to_root)])`` safely without escaping symlinks."""
    resolved_root = path.resolve()
    if resolved_root.is_file():
        return resolved_root.stat().st_size, 1, [(resolved_root, Path())]

    if not resolved_root.is_dir():
        return 0, 0, []

    total_bytes = 0
    files: list[tuple[Path, Path]] = []
    for root, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        root_path = Path(root)
        for fname in filenames:
            candidate = root_path / fname
            if candidate.is_symlink():
                try:
                    target = candidate.resolve(strict=True)
                except OSError:
                    continue
                if not target.is_relative_to(resolved_root):
                    continue
                if not target.is_file():
                    continue
                total_bytes += target.stat().st_size
                files.append((target, candidate.relative_to(resolved_root)))
            elif candidate.is_file():
                total_bytes += candidate.stat().st_size
                files.append((candidate, candidate.relative_to(resolved_root)))
    return total_bytes, len(files), files


def _build_entry_rel_paths(graph: GraphSpec, available_inputs: dict[str, Any]) -> dict[str, str]:
    rel_paths: dict[str, str] = {}
    for node in graph.nodes:
        if node.type == 'ds_sample_collection' and node.mark_name:
            info = available_inputs.get(f'sample_collection:{node.mark_name}')
            rel_paths[node.id] = info.rel_path if info is not None else f'data/collections/{node.mark_name}'
        elif node.type == 'ds_project_file' and node.keyword:
            kw = node.keyword.removeprefix('proj:')
            info = available_inputs.get(f'project_mark:{kw}') or available_inputs.get(f'project_file:{kw}')
            rel_paths[node.id] = info.rel_path if info is not None else f'data/project_files/{kw}'
    return rel_paths


def generate_run_pipeline_script(
    workflow_name: str,
    graph: GraphSpec,
    signatures: dict[str, SignatureResult],
    topo_order: tuple[str, ...],
    entry_rel_paths: dict[str, str],
) -> str:
    """Generate a standalone, pure in-memory Python 3.13 ``run_pipeline.py`` script."""
    nodes_by_id = graph.node_map()
    ref_count: dict[str, int] = {node.id: 0 for node in graph.nodes if node.type == 'ds_transform'}
    bindings_by_target: dict[str, dict[str, str]] = {node.id: {} for node in graph.nodes}
    for edge in graph.edges:
        bindings_by_target.setdefault(edge.target_node, {})[edge.target_handle] = edge.source_node
        if edge.source_node in ref_count:
            ref_count[edge.source_node] += 1

    plan_steps: list[dict[str, Any]] = []
    for node_id in topo_order:
        node = nodes_by_id[node_id]
        sig = signatures[node_id]
        output_target = resolve_node_output_target(node) if node.type == 'ds_plot' else node.output
        plan_steps.append(
            {
                'id': node.id,
                'type': node.type,
                'label': node.label or node.id,
                'entry_rel_path': entry_rel_paths.get(node.id),
                'output': output_target,
                'has_output_dir': sig.has_output_dir,
                'inputs': {
                    handle.name: {
                        'source_node': bindings_by_target.get(node.id, {}).get(handle.name),
                        'kind': handle.kind,
                        'required': handle.required,
                    }
                    for handle in sig.input_handles
                },
                'params': [
                    {
                        'name': param.name,
                        'kind': param.kind,
                        'required': param.required,
                        'default': param.default,
                    }
                    for param in sig.params
                ],
                'static_params': dict(node.params),
            }
        )

    plan_literal = pprint.pformat(plan_steps, indent=4, width=110, sort_dicts=False)
    ref_count_literal = pprint.pformat(ref_count, indent=4, width=110, sort_dicts=False)

    return f'''"""Standalone reproducible downstream pipeline exported from BioFlowAI ({workflow_name})."""

from __future__ import annotations

import importlib.util
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

os.environ.setdefault('MPLBACKEND', 'Agg')

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / 'src'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'

PIPELINE_STEPS: list[dict[str, Any]] = {plan_literal}

INITIAL_TABLE_REF_COUNT: dict[str, int] = {ref_count_literal}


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


def _load_graph_overrides() -> tuple[bool, dict[str, dict[str, Any]], dict[str, str]]:
    graph_path = PROJECT_ROOT / 'graph.toml'
    if not graph_path.is_file():
        return False, {{}}, {{}}
    raw = tomllib.loads(graph_path.read_text(encoding='utf-8'))
    params_by_id: dict[str, dict[str, Any]] = {{}}
    outputs_by_id: dict[str, str] = {{}}
    for item in raw.get('nodes') or []:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str):
            continue
        node_id = item['id']
        if isinstance(item.get('params'), dict):
            params_by_id[node_id] = dict(item['params'])
        if isinstance(item.get('output'), str) and item['output'].strip():
            outputs_by_id[node_id] = item['output'].strip()
    return True, params_by_id, outputs_by_id


def _load_node_run(node_id: str):
    src_path = SRC_DIR / f'{{node_id}}.py'
    module_name = f'_exported_ds_{{node_id}}'
    spec = importlib.util.spec_from_file_location(module_name, src_path)
    if spec is None or spec.loader is None:
        msg = f'Unable to load node module: {{src_path}}'
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.run


def _resolve_within_outputs(rel_target: str) -> Path:
    resolved_outputs = OUTPUTS_DIR.resolve()
    target = (PROJECT_ROOT / rel_target).resolve()
    if not target.is_relative_to(resolved_outputs) or target == resolved_outputs:
        msg = f'Plot output path escapes outputs/: {{rel_target}}'
        raise ValueError(msg)
    return target


def _capture_mpl_rc(node_type: str) -> Any | None:
    if node_type != 'ds_plot' and 'matplotlib' not in sys.modules:
        return None
    import matplotlib as mpl

    return mpl.rcParams.copy()


def _restore_mpl_state(node_type: str, baseline_rc: Any | None) -> None:
    if node_type == 'ds_plot' or 'matplotlib.pyplot' in sys.modules:
        import matplotlib.pyplot as plt

        plt.close('all')
    if baseline_rc is not None:
        import matplotlib as mpl

        mpl.rcParams.update(baseline_rc)
    elif 'matplotlib' in sys.modules:
        import matplotlib as mpl

        mpl.rcdefaults()


def main() -> None:
    """Execute the full downstream DAG in topological order with in-memory handoff."""
    os.chdir(PROJECT_ROOT)
    for path_entry in (str(PROJECT_ROOT), str(SRC_DIR)):
        if path_entry not in sys.path:
            sys.path.insert(0, path_entry)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    has_graph_toml, param_overrides, output_overrides = _load_graph_overrides()

    tables: dict[str, Any] = {{}}
    paths: dict[str, Path] = {{}}
    ref_count = dict(INITIAL_TABLE_REF_COUNT)

    for step in PIPELINE_STEPS:
        node_id = step['id']
        node_type = step['type']

        if node_type in ('ds_sample_collection', 'ds_project_file'):
            rel_entry = step['entry_rel_path']
            if not rel_entry:
                msg = f'Entry node `{{node_id}}` has no mapped path. Check data/MANIFEST.json.'
                raise FileNotFoundError(msg)
            resolved_entry = PROJECT_ROOT / rel_entry
            if not resolved_entry.exists():
                msg = (
                    f'Missing input for `{{node_id}}` at {{resolved_entry}}. '
                    'Check data/MANIFEST.json to download or link external files.'
                )
                raise FileNotFoundError(msg)
            paths[node_id] = resolved_entry
            print(f'[{{node_id}}] input -> {{rel_entry}}')
            continue

        kwargs: dict[str, Any] = {{}}
        consumed_tables: list[str] = []
        for handle_name, binding in step['inputs'].items():
            src_node = binding['source_node']
            if src_node is None:
                if binding['required']:
                    msg = f'Missing required input `{{handle_name}}` for node `{{node_id}}`.'
                    raise RuntimeError(msg)
                kwargs[handle_name] = None
                continue
            if binding['kind'] == 'table':
                kwargs[handle_name] = tables[src_node]
                consumed_tables.append(src_node)
            else:
                kwargs[handle_name] = paths[src_node]

        node_params = param_overrides.get(node_id, {{}}) if has_graph_toml else dict(step['static_params'])
        for param_meta in step['params']:
            pname = param_meta['name']
            if pname in node_params:
                kwargs[pname] = _coerce_param(param_meta['kind'], node_params[pname])
            elif param_meta['required']:
                msg = f'Missing required parameter `{{pname}}` for node `{{node_id}}`.'
                raise ValueError(msg)
            else:
                kwargs[pname] = param_meta['default']

        if step['has_output_dir']:
            kwargs['output_dir'] = OUTPUTS_DIR

        run_fn = _load_node_run(node_id)
        baseline_rc = _capture_mpl_rc(node_type)
        try:
            if node_type == 'ds_plot':
                fig = run_fn(**kwargs)
                rel_png = output_overrides.get(node_id) or step['output'] or f'outputs/{{node_id}}.png'
                png_path = _resolve_within_outputs(rel_png)
                png_path.parent.mkdir(parents=True, exist_ok=True)
                svg_path = png_path.with_suffix('.svg')
                fig.savefig(png_path, dpi=300, bbox_inches='tight')
                fig.savefig(svg_path, bbox_inches='tight')
                print(f'[{{node_id}}] plot -> {{png_path.relative_to(PROJECT_ROOT)}}')
            else:
                result = run_fn(**kwargs)
                if node_type == 'ds_transform':
                    if ref_count.get(node_id, 0) > 0:
                        tables[node_id] = result
                    print(f'[{{node_id}}] shape=({{result.height}}, {{result.width}})')
                elif node_type in ('ds_export', 'ds_code'):
                    resolved_outputs = OUTPUTS_DIR.resolve()
                    if result is None:
                        if node_type == 'ds_export':
                            msg = f'ds_export node `{{node_id}}` returned None instead of an output path.'
                            raise ValueError(msg)
                        paths[node_id] = OUTPUTS_DIR
                        print(f'[{{node_id}}] output_dir -> outputs/')
                    else:
                        out_path = Path(result)
                        if not out_path.is_absolute():
                            out_path = (PROJECT_ROOT / out_path).resolve()
                        else:
                            out_path = out_path.resolve()
                        if not out_path.is_relative_to(resolved_outputs):
                            msg = f'Node `{{node_id}}` returned path outside outputs/: {{result}}'
                            raise ValueError(msg)
                        if node_type == 'ds_export' and not out_path.exists():
                            msg = f'ds_export node `{{node_id}}` returned missing output path: {{out_path}}'
                            raise FileNotFoundError(msg)
                        paths[node_id] = out_path
                        print(f'[{{node_id}}] output -> {{out_path.relative_to(PROJECT_ROOT)}}')
        finally:
            _restore_mpl_state(node_type, baseline_rc)
            os.chdir(PROJECT_ROOT)

        for src_id in consumed_tables:
            remaining = ref_count.get(src_id, 0) - 1
            ref_count[src_id] = remaining
            if remaining <= 0:
                tables.pop(src_id, None)


if __name__ == '__main__':
    main()
'''


def _generate_readme(
    workflow_name: str,
    workflow_description: str,
    manifest_inputs: list[dict[str, Any]],
) -> str:
    desc_block = f'\n{workflow_description.strip()}\n' if workflow_description.strip() else '\n'
    input_lines: list[str] = []
    for item in manifest_inputs:
        ident = item.get('mark_name') or item.get('keyword') or item['node_id']
        status_note = 'bundled in ZIP' if item['bundled'] else f'NOT bundled ({item.get("note") or "external"})'
        input_lines.append(f'- `{item["node_id"]}` (`{ident}`): `{item["rel_path"]}` — {status_note}')
    inputs_section = '\n'.join(input_lines) if input_lines else '- (no external data inputs)'

    return (
        f'# {workflow_name}\n'
        f'{desc_block}\n'
        'Standalone reproducible downstream analysis workflow exported from **BioFlowAI**.\n\n'
        '## Reproduce Locally\n\n'
        '```bash\n'
        'uv sync\n'
        'uv run python run_pipeline.py\n'
        '```\n\n'
        'Generated plots and exported files are written under `outputs/`.\n'
        'Scalar parameter overrides can be adjusted directly inside `graph.toml` under `[nodes.params]` '
        'without editing `src/*.py`.\n\n'
        '## Inputs (`data/MANIFEST.json`)\n\n'
        f'{inputs_section}\n'
    )


def preflight_downstream_export(session: Session, project_id: int, wf_uid: uuid.UUID) -> None:
    """Validate that a downstream workflow is exportable without creating a ZIP archive."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    available_map = build_available_input_map(session, project_id)
    validation = validate_workspace(workspace, available_inputs=available_map, check_data_paths=False)
    if validation.graph is None or not validation.is_valid:
        errors = '; '.join(d.message for d in validation.diagnostics if d.level == 'error')
        raise DownstreamValidationError(errors or 'Cannot export invalid downstream workflow.')


def build_downstream_export_zip(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    *,
    include_data: bool = True,
    max_data_mb: int = DEFAULT_MAX_DATA_MB,
) -> DownstreamExportPackage:
    """Validate and bundle a downstream workflow into a standalone reproducible ZIP archive."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)

    available_map = build_available_input_map(session, project_id)
    validation = validate_workspace(workspace, available_inputs=available_map, check_data_paths=False)
    if validation.graph is None or not validation.is_valid:
        errors = '; '.join(d.message for d in validation.diagnostics if d.level == 'error')
        raise DownstreamValidationError(errors or 'Cannot export invalid downstream workflow.')

    graph = validation.graph
    entry_rel_paths = _build_entry_rel_paths(graph, available_map)
    host_entry_paths = resolve_host_entry_paths(session, project_id, graph)
    available_list = list_available_inputs(session, project_id)

    collections_by_name = {col.mark_name: col for col in available_list.sample_collections}
    project_files_by_kw = {
        item.keyword: item for item in [*available_list.project_marks, *available_list.project_files]
    }

    slug = to_safe_path_segment(workflow.name, fallback='downstream_workflow')
    ascii_slug = _ASCII_FILENAME_RE.sub('-', slug).strip('._-') or 'downstream-workflow'
    budget_bytes = max(0, max_data_mb) * _BYTES_PER_MB

    manifest_inputs: list[dict[str, Any]] = []
    data_files_to_write: list[tuple[Path, str]] = []
    bundled_rel_paths: set[str] = set()
    seen_arcnames: set[str] = set()
    used_data_bytes = 0

    for node in graph.nodes:
        if node.type not in ENTRY_NODE_TYPES:
            continue
        rel_path = entry_rel_paths.get(node.id, '')
        host_path = host_entry_paths.get(node.id)
        entry_meta: dict[str, Any] = {
            'node_id': node.id,
            'node_type': node.type,
            'rel_path': rel_path,
            'bundled': False,
            'size_bytes': 0,
            'file_count': 0,
        }
        if node.type == 'ds_sample_collection' and node.mark_name:
            entry_meta['mark_name'] = node.mark_name
            col = collections_by_name.get(node.mark_name)
            if col is not None:
                entry_meta['sample_count'] = col.sample_count
        elif node.type == 'ds_project_file' and node.keyword:
            kw = node.keyword.removeprefix('proj:')
            entry_meta['keyword'] = node.keyword
            pf = project_files_by_kw.get(kw)
            if pf is not None:
                entry_meta['description'] = pf.description
                entry_meta['is_dynamic'] = pf.is_dynamic
                entry_meta['is_dir'] = pf.is_dir
                entry_meta['producer_workflow_uid'] = (
                    str(pf.producer_workflow_uid) if pf.producer_workflow_uid else None
                )
                entry_meta['producer_run_uid'] = str(pf.producer_run_uid) if pf.producer_run_uid else None

        if host_path is None:
            entry_meta['note'] = 'Input source does not exist on host storage.'
            manifest_inputs.append(entry_meta)
            continue

        total_bytes, file_count, rel_files = _measure_path(host_path)
        entry_meta['size_bytes'] = total_bytes
        entry_meta['file_count'] = file_count

        if not include_data:
            entry_meta['note'] = 'Skipped because include_data=false.'
        elif rel_path in bundled_rel_paths:
            entry_meta['bundled'] = True
            entry_meta['note'] = 'Already bundled via another entry node referencing the same path.'
        elif budget_bytes <= 0 or used_data_bytes + total_bytes > budget_bytes:
            entry_meta['note'] = (
                f'Skipped because size ({total_bytes} bytes) exceeds remaining export budget ({max_data_mb} MiB).'
            )
        else:
            used_data_bytes += total_bytes
            bundled_rel_paths.add(rel_path)
            entry_meta['bundled'] = True
            for src_file, inner_rel in rel_files:
                arc_rel = f'{rel_path}/{inner_rel.as_posix()}' if str(inner_rel) != '.' else rel_path
                arcname = f'{slug}/{arc_rel}'
                if arcname not in seen_arcnames:
                    seen_arcnames.add(arcname)
                    data_files_to_write.append((src_file, arcname))

        manifest_inputs.append(entry_meta)

    manifest_obj = {
        'workflow_uid': str(workflow.uid),
        'workflow_name': workflow.name,
        'project_id': project_id,
        'include_data': include_data,
        'max_data_mb': max_data_mb,
        'bundled_data_bytes': used_data_bytes,
        'inputs': manifest_inputs,
    }

    run_pipeline_code = generate_run_pipeline_script(
        workflow.name,
        graph,
        validation.signatures,
        validation.topo_order,
        entry_rel_paths,
    )
    readme_text = _generate_readme(workflow.name, workflow.description, manifest_inputs)

    with tempfile.NamedTemporaryFile(prefix='bioflow_ds_export_', suffix='.zip', delete=False) as tmp_file:
        archive_path = Path(tmp_file.name)
    try:
        with zipfile.ZipFile(archive_path, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
            pyproject_path = workspace / 'pyproject.toml'
            if pyproject_path.is_file():
                zf.write(pyproject_path, f'{slug}/pyproject.toml')

            uv_lock_path = workspace / 'uv.lock'
            if uv_lock_path.is_file():
                zf.write(uv_lock_path, f'{slug}/uv.lock')

            graph_path = workspace / 'graph.toml'
            if graph_path.is_file():
                zf.write(graph_path, f'{slug}/graph.toml')

            src_dir = workspace / 'src'
            if src_dir.is_dir():
                for py_file in sorted(src_dir.rglob('*')):
                    if not py_file.is_file() or py_file.name.startswith('.'):
                        continue
                    if '__pycache__' in py_file.parts or py_file.suffix == '.pyc':
                        continue
                    if py_file.is_symlink():
                        try:
                            resolved_src_file = py_file.resolve(strict=True)
                        except OSError:
                            continue
                        if not resolved_src_file.is_relative_to(src_dir.resolve()):
                            continue
                    rel_in_src = py_file.relative_to(src_dir).as_posix()
                    zf.write(py_file, f'{slug}/src/{rel_in_src}')

            for host_file, arcname in data_files_to_write:
                zf.write(host_file, arcname)

            zf.writestr(f'{slug}/data/MANIFEST.json', json.dumps(manifest_obj, indent=2, ensure_ascii=False) + '\n')
            zf.writestr(f'{slug}/run_pipeline.py', run_pipeline_code)
            zf.writestr(f'{slug}/README.md', readme_text)
            zf.writestr(f'{slug}/outputs/.gitkeep', '')
    except BaseException:
        cleanup_export_archive(archive_path)
        raise

    return DownstreamExportPackage(
        filename=f'{slug}-export.zip',
        ascii_filename=f'{ascii_slug}-export.zip',
        archive_path=archive_path,
    )
