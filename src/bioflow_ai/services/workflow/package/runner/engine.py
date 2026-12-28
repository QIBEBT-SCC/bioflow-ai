"""Command-line execution of standalone multi-stage projects."""

import argparse
import csv
import json
import logging
from hashlib import sha256
from pathlib import Path

import yaml

from . import files  # noqa: TID252
from .graph import Plan  # noqa: TID252
from .nodes import Project, Run, genome  # noqa: TID252

logger = logging.getLogger(__name__)


def _samples(path: Path) -> dict[str, dict[str, str]]:
    samples = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            name = row['sample_name']
            if not name or name in samples or name in {'.', '..'} or Path(name).name != name or '\\' in name:
                msg = f'Invalid or duplicate sample name: {name!r}'
                raise ValueError(msg)
            samples[name] = row
    return samples


def _workflows(bundle: Path, selected: str | None) -> list[dict]:
    for line in (bundle / 'checksums.sha256').read_text(encoding='utf-8').splitlines():
        digest, filename = line.split('  ', 1)
        if sha256((bundle / files.relative(filename)).read_bytes()).hexdigest() != digest:
            msg = f'Bundle checksum mismatch: {filename}'
            raise ValueError(msg)
    manifest = json.loads((bundle / 'manifest.json').read_bytes())
    rows = [json.loads((bundle / 'workflows' / f'{uid}.json').read_bytes()) for uid in manifest['execution_order']]
    if not selected:
        return rows
    needed = {row['uid'] for row in rows if selected in {row['uid'], row['name']}}
    if len(needed) != 1:
        msg = f'Expected one workflow named {selected!r}'
        raise ValueError(msg)
    for row in reversed(rows):
        if row['uid'] in needed:
            needed.update(manifest['mark_dependencies'][row['uid']])
    return [row for row in rows if row['uid'] in needed]


def _preflight(project: Project, plans: list[tuple[dict, Plan]], *, dry: bool) -> None:
    """Validate selected external bindings, deferring runtime-dependent values."""
    requirements = json.loads((project.bundle / 'dependencies/resources.json').read_bytes())['input_requirements']
    external = {(r['kind'], r['ref']) for r in requirements}
    collections = set()
    for row, plan in plans:
        if not row['execution_scope'] and not project.samples:
            msg = f'Workflow {row["name"]} needs at least one sample'
            raise ValueError(msg)
        pending = [plan]
        for graph in pending:
            pending.extend(graph.children.values())
            for step in graph.steps.values():
                kind, data = step.kind, step.data
                if kind in {'resource_file', 'resource_sequence'}:
                    for ref in data.values():
                        if ('sample_file', ref) in external:
                            for sample in project.samples:
                                project.external(ref, sample)
                        if ('project_file', ref) in external:
                            project.external(ref, '')
                elif kind == 'resource_db':
                    project.local(project.resources['databases'][data['resource_ref']])
                elif kind in {'resource_GRCh38', 'resource_GRCm39'}:
                    genome(project, kind.removeprefix('resource_'), step.handles.union(data.get('required_index', [])))
                elif kind == 'resource_sample_mark_collection':
                    key = data['mark_name']
                    if ('sample_mark_collection', f'sample:{key}') in external:
                        collections.add(key)
                elif kind == 'value_string' and data['value'].startswith('sample:'):
                    key = data['value'].removeprefix('sample:')
                    for name in project.samples:
                        project.metadata(name, key)
    for mark in collections:
        valid = 0
        for name, row in project.samples.items():
            if row.get(f'sample:{mark}' if mark == 'sample_name' else mark):
                path = project.external(f'sample:{mark}', name)
                if not dry:
                    files.publish(path, project.output / 'collections' / mark / name, isolate=True)
                valid += 1
        if not valid:
            msg = f'No sample input provided for collection {mark}'
            raise ValueError(msg)


def _run(args: argparse.Namespace) -> None:
    bundle = Path(__file__).resolve().parents[1] / 'bundle'
    rows = _workflows(bundle, args.workflow)
    deps = bundle / 'dependencies'
    tools = {tool['uid']: tool for tool in json.loads((deps / 'tools.json').read_bytes())}
    images = {
        row['uid']: '{registry}/{namespace}/{repository}:{tag}'.format(**row['image'])
        for row in json.loads((deps / 'images.json').read_bytes())
    }
    plans = [(row, Plan(row['workflow'], tools)) for row in rows]
    output = args.output.resolve()
    resources = yaml.safe_load(args.resources.read_text(encoding='utf-8')) if args.resources.exists() else {}
    project = Project(
        bundle,
        output,
        args.runtime,
        tools,
        images,
        resources or {},
        args.resources.resolve().parent,
        args.samples.resolve().parent,
        _samples(args.samples) if args.samples.exists() else {},
    )
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            msg = f'Use an empty output directory: {output}'
            raise ValueError(msg)
    _preflight(project, plans, dry=args.dry_run)
    for i, (row, plan) in enumerate(plans, 1):
        stage = f'{i:03d}_{files.segment(row["name"])}'
        for sample in [''] if row['execution_scope'] else project.samples:
            logger.info('%s %s [%s]', 'Plan' if args.dry_run else 'Run', stage, sample or 'project')
            if not args.dry_run:
                root = output / 'runs' / stage / (sample or 'project')
                plan.execute(Run(project, root, sample))
    if not args.dry_run:
        marks = {key: str(value.path) for (sample, key), value in project.marks.items() if not sample}
        (output / 'project_marks.json').write_text(json.dumps(marks, indent=2), encoding='utf-8')


def main() -> None:
    """Run all workflows or one workflow and its prerequisite stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, default=Path('samples.tsv'))
    parser.add_argument('--resources', type=Path, default=Path('resources.yaml'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--runtime', choices=['auto', 'docker', 'podman'], default='auto')
    parser.add_argument('--dry-run', action='store_true', help='Check static inputs and print the execution plan')
    parser.add_argument('--workflow', help='Workflow UID or unique name, including dependencies')
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        _run(parser.parse_args())
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, yaml.YAMLError) as error:
        parser.exit(1, f'Workflow failed: {error}\n')
