"""Fingerprinting, workspace revision hashing, and cache freshness evaluation."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .graph_io import validate_output_rel_path
from .models import (
    ENTRY_NODE_TYPES,
    FreshnessStatus,
    GraphSpec,
    NodeSpec,
    SignatureResult,
)


def compute_env_hash(workspace: Path) -> str:
    """Hash both ``pyproject.toml`` and ``uv.lock`` so edits to either trigger env sync."""
    digest = hashlib.sha256()
    for rel in ('pyproject.toml', 'uv.lock'):
        candidate = workspace / rel
        digest.update(rel.encode())
        digest.update(b'\x00')
        if candidate.is_file():
            digest.update(candidate.read_bytes())
        digest.update(b'\x00')
    return digest.hexdigest()


def _iter_python_files(src_dir: Path) -> list[tuple[str, Path]]:
    if not src_dir.is_dir():
        return []
    files: list[tuple[str, Path]] = []
    for path in src_dir.rglob('*.py'):
        if '__pycache__' in path.parts:
            continue
        if path.is_file():
            files.append((path.relative_to(src_dir).as_posix(), path))
    files.sort(key=lambda item: item[0])
    return files


def compute_workspace_revision(workspace: Path) -> str:
    """Compute optimistic-locking revision across ``pyproject.toml``, ``graph.toml``, and ``src/**/*.py``."""
    digest = hashlib.sha256()
    for rel in ('pyproject.toml', 'graph.toml'):
        candidate = workspace / rel
        digest.update(rel.encode('utf-8'))
        digest.update(b'\x00')
        if candidate.is_file():
            digest.update(candidate.read_bytes())
        digest.update(b'\x00')

    for rel_posix, path in _iter_python_files(workspace / 'src'):
        digest.update(f'src/{rel_posix}'.encode())
        digest.update(b'\x00')
        digest.update(path.read_bytes())
        digest.update(b'\x00')
    return digest.hexdigest()


def compute_shared_code_hash(workspace: Path, registered_function_node_ids: set[str]) -> str:
    """Hash all non-node helper Python modules under ``src/``."""
    registered_files = {f'{node_id}.py' for node_id in registered_function_node_ids}
    digest = hashlib.sha256()
    for rel_posix, path in _iter_python_files(workspace / 'src'):
        if rel_posix in registered_files:
            continue
        digest.update(rel_posix.encode('utf-8'))
        digest.update(b'\x00')
        digest.update(path.read_bytes())
        digest.update(b'\x00')
    return digest.hexdigest()


def compute_path_fingerprint(path: Path) -> str:
    """Fingerprint a file or directory recursively using ``(rel_path, size, mtime_ns)``."""
    if not path.exists():
        return 'missing'
    if path.is_file():
        stat = path.stat()
        return hashlib.sha256(f'file:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()
    if path.is_dir():
        entries: list[tuple[str, int, int]] = []
        for root, _, files in os.walk(path, followlinks=True):
            root_path = Path(root)
            for name in files:
                file_path = root_path / name
                try:
                    stat = file_path.stat()
                except OSError:
                    continue
                entries.append((file_path.relative_to(path).as_posix(), stat.st_size, stat.st_mtime_ns))
        entries.sort(key=lambda item: item[0])
        digest = hashlib.sha256()
        for rel_posix, size, mtime_ns in entries:
            digest.update(f'{rel_posix}:{size}:{mtime_ns}\n'.encode())
        return digest.hexdigest()
    return 'missing'


def load_cache_index(workspace: Path) -> dict[str, Any]:
    """Load ``.cache/index.json`` safely, returning an empty mapping if missing or corrupt."""
    index_path = workspace / '.cache' / 'index.json'
    if not index_path.is_file():
        return {'nodes': {}}
    try:
        data = json.loads(index_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {'nodes': {}}
    if not isinstance(data, dict) or not isinstance(data.get('nodes'), dict):
        return {'nodes': {}}
    return data


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp_path.write_text(text, encoding='utf-8')
    tmp_path.replace(path)


def save_cache_index(workspace: Path, index_data: dict[str, Any]) -> None:
    """Atomically persist ``.cache/index.json``."""
    atomic_write_text(
        workspace / '.cache' / 'index.json',
        json.dumps(index_data, indent=2, ensure_ascii=False) + '\n',
    )


def load_inputs_manifest(workspace: Path) -> dict[str, str]:
    """Load optional container input-path manifest written by the host."""
    manifest_path = workspace / '.cache' / '_inputs_manifest.json'
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def resolve_entry_rel_path(
    workspace: Path,
    node: NodeSpec,
    inputs_manifest: dict[str, str] | None = None,
) -> str | None:
    """Resolve the project-relative ``data/...`` path for an entry node."""
    manifest = inputs_manifest or {}
    if node.type == 'ds_sample_collection' and node.mark_name:
        key = f'sample_collection:{node.mark_name}'
        return manifest.get(key) or f'data/collections/{node.mark_name}'

    if node.type == 'ds_project_file' and node.keyword:
        kw = node.keyword.removeprefix('proj:')
        for key in (f'project_mark:{kw}', f'project_file:{kw}'):
            if key in manifest:
                return manifest[key]
        for base in (workspace / 'data' / 'project_marks' / kw, workspace / 'data' / 'project_files' / kw):
            if base.is_dir():
                children = [p for p in sorted(base.iterdir()) if p.is_file()]
                if len(children) == 1:
                    return children[0].relative_to(workspace).as_posix()
                return base.relative_to(workspace).as_posix()
            if base.exists():
                return base.relative_to(workspace).as_posix()
    return None


def effective_node_params(node: NodeSpec, sig: SignatureResult | None) -> dict[str, Any]:
    """Merge AST signature defaults with explicit ``graph.toml`` parameter overrides."""
    merged: dict[str, Any] = {}
    if sig is not None:
        for param in sig.params:
            if not param.required:
                merged[param.name] = param.default
    merged.update(node.params)
    return merged


def resolve_node_output_target(node: NodeSpec) -> str | None:
    """Return the normalized relative PNG output path for a ``ds_plot`` node."""
    if node.type != 'ds_plot':
        return None
    raw = node.output or f'outputs/{node.id}.png'
    normalized, err = validate_output_rel_path(raw, require_png=True)
    return normalized if err is None else raw


def compute_node_fingerprint(
    workspace: Path,
    node: NodeSpec,
    sig: SignatureResult | None,
    *,
    env_hash: str,
    shared_code_hash: str,
    upstream_edges: list[tuple[str, str]],
    upstream_fingerprints: dict[str, str],
    nodes_by_id: dict[str, NodeSpec],
    resolved_entry_paths: dict[str, Path] | None = None,
    inputs_manifest: dict[str, str] | None = None,
    cache_index: dict[str, Any] | None = None,
) -> str:
    """Compute the deterministic fingerprint for a single node given upstream fingerprints."""
    if node.type in ENTRY_NODE_TYPES:
        entry_path = (resolved_entry_paths or {}).get(node.id)
        if entry_path is None:
            rel_path = resolve_entry_rel_path(workspace, node, inputs_manifest)
            entry_path = (workspace / rel_path) if rel_path is not None else (workspace / '__missing__')
        identifier = (
            node.mark_name if node.type == 'ds_sample_collection' else (node.keyword or '').removeprefix('proj:')
        )
        payload = {
            'node_type': node.type,
            'identifier': identifier or '',
            'path_fp': compute_path_fingerprint(entry_path),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()

    src_path = workspace / 'src' / f'{node.id}.py'
    source_bytes = src_path.read_text(encoding='utf-8') if src_path.is_file() else ''
    params = effective_node_params(node, sig)
    output_target = resolve_node_output_target(node) or ''

    cached_nodes = (cache_index or {}).get('nodes', {})
    upstream_items: list[dict[str, str]] = []
    for src_id, dst_handle in sorted(upstream_edges, key=lambda item: (item[1], item[0])):
        item: dict[str, str] = {
            'handle': dst_handle,
            'source_node': src_id,
            'fingerprint': upstream_fingerprints.get(src_id, ''),
        }
        src_node = nodes_by_id.get(src_id)
        if src_node is not None and src_node.type in {'ds_export', 'ds_code'}:
            src_cached = cached_nodes.get(src_id, {})
            out_rel = src_cached.get('output_path') if isinstance(src_cached, dict) else None
            if isinstance(out_rel, str) and out_rel:
                item['output_fp'] = compute_path_fingerprint(workspace / out_rel)
        upstream_items.append(item)

    payload = {
        'env_hash': env_hash,
        'shared_code_hash': shared_code_hash,
        'node_type': node.type,
        'source': source_bytes,
        'params': params,
        'output_target': output_target,
        'upstreams': upstream_items,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def compute_graph_fingerprints(
    workspace: Path,
    graph: GraphSpec,
    signatures: dict[str, SignatureResult],
    topo_order: tuple[str, ...],
    *,
    resolved_entry_paths: dict[str, Path] | None = None,
    inputs_manifest: dict[str, str] | None = None,
    cache_index: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Compute fingerprints for all nodes in topological order."""
    nodes_by_id = graph.node_map()
    reg_fn_ids = {node.id for node in graph.nodes if node.type not in ENTRY_NODE_TYPES}
    env_hash = compute_env_hash(workspace)
    shared_hash = compute_shared_code_hash(workspace, reg_fn_ids)

    upstream_map: dict[str, list[tuple[str, str]]] = {node.id: [] for node in graph.nodes}
    for edge in graph.edges:
        if edge.target_node in upstream_map:
            upstream_map[edge.target_node].append((edge.source_node, edge.target_handle))

    order = topo_order or tuple(node.id for node in graph.nodes)
    fingerprints: dict[str, str] = {}
    for node_id in order:
        node = nodes_by_id.get(node_id)
        if node is None:
            continue
        fingerprints[node_id] = compute_node_fingerprint(
            workspace,
            node,
            signatures.get(node_id),
            env_hash=env_hash,
            shared_code_hash=shared_hash,
            upstream_edges=upstream_map.get(node_id, []),
            upstream_fingerprints=fingerprints,
            nodes_by_id=nodes_by_id,
            resolved_entry_paths=resolved_entry_paths,
            inputs_manifest=inputs_manifest,
            cache_index=cache_index,
        )
    return fingerprints


def node_artifact_exists(workspace: Path, node: NodeSpec, cache_entry: dict[str, Any] | None) -> bool:
    """Check whether a node's expected cached or output artifact currently exists on disk."""
    if node.type == 'ds_transform':
        return (workspace / '.cache' / f'{node.id}.parquet').is_file()
    if node.type == 'ds_plot':
        target_png = resolve_node_output_target(node)
        if not target_png:
            return False
        png_path = workspace / target_png
        svg_path = png_path.with_suffix('.svg')
        return png_path.is_file() and svg_path.is_file()
    if node.type in {'ds_export', 'ds_code'}:
        out_rel = (cache_entry or {}).get('output_path') if isinstance(cache_entry, dict) else None
        if isinstance(out_rel, str) and out_rel:
            return (workspace / out_rel).exists()
        return False
    return False


def compute_node_freshness(
    workspace: Path,
    graph: GraphSpec,
    fingerprints: dict[str, str],
    cache_index: dict[str, Any],
    *,
    resolved_entry_paths: dict[str, Path] | None = None,
    inputs_manifest: dict[str, str] | None = None,
    latest_db_node_runs: dict[str, tuple[str, str | None]] | None = None,
) -> dict[str, FreshnessStatus]:
    """Evaluate real-time freshness status (``fresh``, ``stale``, ``missing``, ``failed``) per node."""
    cached_nodes = cache_index.get('nodes', {}) if isinstance(cache_index, dict) else {}
    freshness: dict[str, FreshnessStatus] = {}

    for node in graph.nodes:
        if node.type in ENTRY_NODE_TYPES:
            entry_path = (resolved_entry_paths or {}).get(node.id)
            if entry_path is None:
                rel = resolve_entry_rel_path(workspace, node, inputs_manifest)
                entry_path = (workspace / rel) if rel is not None else None
            freshness[node.id] = 'fresh' if (entry_path is not None and entry_path.exists()) else 'missing'
            continue

        fp = fingerprints.get(node.id)
        entry = cached_nodes.get(node.id) if isinstance(cached_nodes, dict) else None
        entry_dict = entry if isinstance(entry, dict) else None

        db_status, db_fp = (latest_db_node_runs or {}).get(node.id, (None, None))
        failed_fp = entry_dict.get('last_failed_fingerprint') if entry_dict else None
        if fp is not None and (
            (failed_fp is not None and failed_fp == fp) or (db_status == 'failed' and (db_fp is None or db_fp == fp))
        ):
            freshness[node.id] = 'failed'
            continue

        artifact_ok = node_artifact_exists(workspace, node, entry_dict)
        if (
            fp is not None
            and entry_dict is not None
            and entry_dict.get('status') == 'succeeded'
            and entry_dict.get('fingerprint') == fp
            and artifact_ok
        ):
            freshness[node.id] = 'fresh'
        elif entry_dict is not None or artifact_ok:
            freshness[node.id] = 'stale'
        else:
            freshness[node.id] = 'missing'

    return freshness
