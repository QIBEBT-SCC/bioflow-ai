"""Structural project dependencies and scoped resource bindings."""

import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from graphlib import CycleError, TopologicalSorter
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from bioflow_ai.crud import project_file_mapping as mapping_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.schemas.workflow_package import ImportOptions, InputRequirement, PackageWorkflow
from bioflow_ai.services.workflow.subgraphs import MAX_SUBGRAPH_DEPTH

_MARKS = {'sample_mark': 'sample', 'project_mark': 'proj'}
_FILES = {'resource_file': ('file_path',), 'resource_sequence': ('r1', 'r2')}
GENOMES = frozenset({'resource_GRCh38', 'resource_GRCm39', 'resource_ncbi_genome'})
_FILE_REF = re.compile(r'(?:sample|proj):[^/\\:\x00-\x1f]+')


def check_file_reference(ref: str) -> None:
    """Accept logical file bindings only, both in the archive and after remapping."""
    if not _FILE_REF.fullmatch(ref):
        msg = 'File inputs must use logical sample: or proj: references, without host paths.'
        raise ValueError(msg)


def nodes(graph: dict[str, Any], depth: int = 0) -> Iterator[tuple[str, dict[str, Any]]]:
    """Visit mutable data in a detached, schema-normalized graph."""
    if depth > MAX_SUBGRAPH_DEPTH:
        msg = 'Embedded workflow nesting exceeds the supported depth.'
        raise ValueError(msg)
    for node in graph['nodes']:
        kind, data = node['type'], node['data']
        yield kind, data
        if kind in {'subgraph', 'foreach'}:
            yield from nodes(data['workflow'], depth + 1)


def producers(workflows: Sequence[PackageWorkflow]) -> dict[str, list[UUID]]:
    """Identify distinct producer workflows after validating branch exclusivity."""
    result = defaultdict(list)
    for row in workflows:
        for kind, data in nodes(row.workflow):
            if kind in _MARKS:
                owners = result[f'{_MARKS[kind]}:{data["mark_name"]}']
                if row.uid not in owners:
                    owners.append(row.uid)
    return dict(result)


def references(row: PackageWorkflow) -> Iterator[str]:
    """Yield file inputs, excluding similarly spelled sample metadata."""
    for kind, data in nodes(row.workflow):
        for field in _FILES.get(kind, ()):
            yield data[field]
        if kind == 'resource_sample_mark_collection':
            yield f'sample:{data["mark_name"]}'


def mark_dependencies(rows: Sequence[PackageWorkflow]) -> dict[UUID, dict[str, UUID]]:
    """Map each consumer's internal input references to their producer workflow UIDs."""
    sources = producers(rows)
    return {
        row.uid: {ref: sources[ref][0] for ref in references(row) if ref in sources and len(sources[ref]) == 1}
        for row in rows
    }


def order_workflows(
    rows: Sequence[PackageWorkflow], selected: set[UUID], *, include_upstream: bool
) -> list[PackageWorkflow]:
    """Close the selection over producers and topologically sort the induced graph."""
    by_uid = {row.uid: row for row in rows}
    sources = producers(rows)
    pending = [row.uid for row in rows if row.uid in selected]
    dependencies = {}
    for uid in pending:
        if uid in dependencies:
            continue
        parents = []
        for ref in references(by_uid[uid]):
            candidates = [p for p in sources.get(ref, ()) if include_upstream or p in selected]
            if len(candidates) > 1:
                msg = f'Multiple workflows produce {ref}.'
                raise ValueError(msg)
            parents.extend(candidates)
        dependencies[uid] = list(dict.fromkeys(parents))
        pending.extend(dependencies[uid])
    try:
        return [by_uid[uid] for uid in TopologicalSorter(dependencies).static_order()]
    except CycleError as error:
        msg = f'Workflow dependency cycle: {error.args[1]}'
        raise ValueError(msg) from error


def input_requirements(rows: Sequence[PackageWorkflow]) -> list[InputRequirement]:
    """Describe external inputs, including metadata and required reference indexes."""
    internal = producers(rows)
    inputs = {}
    for row in rows:
        for kind, data in nodes(row.workflow):
            for field in _FILES.get(kind, ()):
                ref = data[field]
                if ref not in internal:
                    inputs[ref] = InputRequirement(
                        kind='sample_file' if ref.startswith('sample:') else 'project_file', ref=ref
                    )
            if kind == 'resource_sample_mark_collection':
                ref = f'sample:{data["mark_name"]}'
                if ref not in internal:
                    inputs[f'collection:{ref}'] = InputRequirement(kind='sample_mark_collection', ref=ref)
            elif kind == 'value_string' and data['value'].startswith('sample:'):
                ref = 'metadata:' + data['value'].removeprefix('sample:')
                inputs[ref] = InputRequirement(kind='sample_metadata', ref=ref)
            elif kind in GENOMES:
                genome = inputs.setdefault(kind, InputRequirement(kind='genome', ref=kind))
                genome.required_index = sorted(set(genome.required_index).union(data.get('required_index', [])))
    return list(inputs.values())


def mark_conflicts(
    session: Session, project_id: int | None, rows: Sequence[PackageWorkflow], saved: set[str]
) -> dict[str, list[str]]:
    """Check batch declarations against saved graphs and all persisted resource types."""
    batch = producers(rows)
    conflicts = defaultdict(set)
    for ref, owners in batch.items():
        if len(owners) > 1:
            conflicts[ref].add('duplicate_producer')
        if ref in saved:
            conflicts[ref].add('saved_workflow')
    if project_id is not None and batch:
        for mapping in mapping_crud.get_all_by_project(session, project_id):
            ref = f'proj:{mapping.keyword}'
            if ref in batch:
                conflicts[ref].add('dynamic' if mapping.is_dynamic else 'static')
        for sample_file, _ in sample_crud.get_files_by_project(session, project_id):
            ref = f'sample:{sample_file.tag}'
            if ref in batch:
                conflicts[ref].add('dynamic' if sample_file.is_dynamic else 'static')
    return {ref: sorted(reasons) for ref, reasons in conflicts.items()}


def _binding(ref: str, mapping: dict[str, str]) -> str:
    target = mapping.get(ref, ref)
    prefix = ref.partition(':')[0]
    if ':' not in target:
        target = f'{prefix}:{target}'
    if not target.startswith(f'{prefix}:') or not target.partition(':')[2].strip():
        msg = f'Binding for {ref} must retain its scope.'
        raise ValueError(msg)
    return target


def rebind(rows: Sequence[PackageWorkflow], options: ImportOptions) -> None:
    """Apply simultaneous substitutions only at the matching semantic fields."""
    marks = producers(rows)
    external = {item.ref for item in input_requirements(rows) if item.kind != 'genome'}
    if options.mark_renames.keys() - marks.keys() or options.input_bindings.keys() - external:
        msg = 'Unknown mark or external input binding.'
        raise ValueError(msg)
    files = options.input_bindings | options.mark_renames
    for row in rows:
        for kind, data in nodes(row.workflow):
            if kind in _MARKS or kind == 'resource_sample_mark_collection':
                prefix = _MARKS.get(kind, 'sample')
                data['mark_name'] = _binding(f'{prefix}:{data["mark_name"]}', files).partition(':')[2]
            elif kind == 'value_string' and data['value'].startswith('sample:'):
                ref = 'metadata:' + data['value'].removeprefix('sample:')
                data['value'] = 'sample:' + _binding(ref, options.input_bindings).removeprefix('metadata:')
            elif kind == 'resource_db':
                data['db_id'] = options.database_bindings[data.pop('resource_ref')]
            for field in _FILES.get(kind, ()):
                data[field] = _binding(data[field], files)
                check_file_reference(data[field])
