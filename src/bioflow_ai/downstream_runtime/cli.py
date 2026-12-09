"""Container-mountable CLI entrypoint ``bioflow-ds`` (pure Python stdlib)."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Literal

if __package__ in {None, ''}:
    _pkg_dir = Path(__file__).resolve().parent
    _init_file = _pkg_dir / '__init__.py'
    _spec = importlib.util.spec_from_file_location(
        'downstream_runtime',
        _init_file,
        submodule_search_locations=[str(_pkg_dir)],
    )
    if _spec is not None and _spec.loader is not None:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules['downstream_runtime'] = _mod
        _spec.loader.exec_module(_mod)
        __package__ = 'downstream_runtime'

from .fingerprint import load_inputs_manifest
from .runner import run_pipeline
from .validation import validate_workspace


def _cmd_validate(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    manifest = load_inputs_manifest(workspace)
    result = validate_workspace(workspace, check_data_paths=True, inputs_manifest=manifest)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif result.is_valid:
        print(f'Valid downstream workflow ({len(result.topo_order)} nodes): {", ".join(result.topo_order)}')
    else:
        for diag in result.diagnostics:
            loc = f':{diag.line}' if diag.line is not None else ''
            prefix = f'[{diag.node_id}{loc}] ' if diag.node_id else ''
            print(f'{diag.level.upper()} {diag.code}: {prefix}{diag.message}', file=sys.stderr)
    return 0 if result.is_valid else 1


def _cmd_run(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    if args.all:
        mode: Literal['full', 'single_node', 'from_node'] = 'full'
        target = None
    elif args.from_node:
        mode = 'from_node'
        target = args.from_node
    elif args.node_id:
        mode = 'single_node'
        target = args.node_id
    else:
        print('Specify `<node_id>`, `--from <node_id>`, or `--all`.', file=sys.stderr)
        return 2

    result = run_pipeline(workspace, mode=mode, target_node_id=target, run_uid=args.run_uid, print_summary=True)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get('status') == 'succeeded' else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    import polars as pl

    workspace = Path(args.workspace).resolve()
    parquet_path = workspace / '.cache' / f'{args.node_id}.parquet'
    if not parquet_path.is_file():
        print(f'Cached table not found: {parquet_path}', file=sys.stderr)
        return 1

    df = pl.read_parquet(parquet_path)
    print(f'node={args.node_id} shape=({df.height}, {df.width})')
    print('schema:')
    for col, dtype in df.schema.items():
        print(f'  {col}: {dtype} (nulls={df[col].null_count()})')
    print(f'head({args.head}):')
    print(df.head(args.head))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the ``bioflow-ds`` CLI argument parser."""
    parser = argparse.ArgumentParser(prog='bioflow-ds', description='BioFlowAI downstream runtime CLI')
    subparsers = parser.add_subparsers(dest='command', required=True)

    p_val = subparsers.add_parser('validate', help='Validate graph.toml, node signatures, and dependencies')
    p_val.add_argument('--workspace', default='.', help='Downstream workflow workspace directory')
    p_val.add_argument('--json', action='store_true', help='Output validation result as JSON')
    p_val.set_defaults(func=_cmd_validate)

    p_run = subparsers.add_parser('run', help='Execute downstream workflow nodes in memory')
    p_run.add_argument('node_id', nargs='?', help='Execute a single target node (auto-running missing ancestors)')
    p_run.add_argument('--from', dest='from_node', help='Execute target node and all downstream nodes')
    p_run.add_argument('--all', action='store_true', help='Execute the full workflow incrementally')
    p_run.add_argument('--run-uid', default=None, help='Run UID assigned by host')
    p_run.add_argument('--workspace', default='.', help='Downstream workflow workspace directory')
    p_run.add_argument('--json', action='store_true', help='Print final JSON run result')
    p_run.set_defaults(func=_cmd_run)

    p_ins = subparsers.add_parser('inspect', help='Inspect cached Parquet table for a ds_transform node')
    p_ins.add_argument('node_id', help='Target ds_transform node ID')
    p_ins.add_argument('--head', type=int, default=20, help='Number of leading rows to display')
    p_ins.add_argument('--workspace', default='.', help='Downstream workflow workspace directory')
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ``bioflow-ds`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
