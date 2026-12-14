"""Durable, bounded child-run coordination for dynamic file collections."""

import errno
import os
import re
import shutil
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.schemas.react_flow import Edge, Node, WorkflowDefinition
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.schemas.workflow_run import NodeRunStatus, RunStatus
from bioflow_ai.services.workflow.collection import freeze_file_collection, read_collection
from bioflow_ai.services.workflow.compiler import compile_run
from bioflow_ai.services.workflow.execution_context import get_node_output
from bioflow_ai.services.workflow.ports import assign_output_folders, output_folder_segment
from bioflow_ai.services.workflow.runtime import (
    mark_node_cancelled,
    mark_node_failed,
    mark_node_succeeded,
    settle_run_if_complete,
)
from bioflow_ai.services.workflow.subgraphs import definition_id
from bioflow_ai.utils.file.paths import to_safe_path_segment
from bioflow_ai.utils.system import random_uid, utc_now

__all__ = [
    'advance_foreach',
    'assign_item_subfolders',
    'assign_output_folders',
    'output_folder_segment',
]

_COMPRESSED_SUFFIXES = frozenset({'.gz', '.bz2', '.xz', '.zst'})
_MIN_COMPOUND_SUFFIXES = 2
_COMPOUND_INNER_SUFFIXES = frozenset(
    {
        '.fa',
        '.fasta',
        '.fna',
        '.faa',
        '.fq',
        '.fastq',
        '.gff',
        '.gff3',
        '.gtf',
        '.gbk',
        '.gbff',
        '.tsv',
        '.csv',
        '.txt',
        '.bed',
        '.vcf',
        '.sam',
        '.json',
        '.xml',
        '.tar',
    }
)


@dataclass(frozen=True)
class _ChildSnapshot:
    uid: uuid.UUID
    item_key: str
    item_name: str
    status: RunStatus
    subfolder: str
    node_outputs: dict[str, tuple[dict[str, str], str | None]]


@dataclass(frozen=True)
class _PublishSnapshot:
    graph: WorkflowDefinition
    results_dir: Path
    children: tuple[_ChildSnapshot, ...]


def _item_stem(filename: str) -> str:
    """Strip extension (plus one compression suffix on compound bio/text names)."""
    path = Path(filename)
    suffixes = path.suffixes
    if (
        len(suffixes) >= _MIN_COMPOUND_SUFFIXES
        and suffixes[-1].lower() in _COMPRESSED_SUFFIXES
        and suffixes[-2].lower() in _COMPOUND_INNER_SUFFIXES
    ):
        return filename[: -len(suffixes[-2] + suffixes[-1])]
    return path.stem


def assign_item_subfolders(items: Sequence[Mapping[str, str]]) -> list[str]:
    """Derive deterministic, collision-free subfolder names from matched item filenames."""
    bases = [
        to_safe_path_segment(_item_stem(item['name']), fallback=f'item_{index + 1}') for index, item in enumerate(items)
    ]
    counts = Counter(bases)
    used: set[str] = {base for base, count in counts.items() if count == 1}
    disambiguated: dict[int, str] = {}
    candidate_parents: dict[int, str] = {}
    for index, (item, base) in enumerate(zip(items, bases, strict=True)):
        if counts[base] == 1:
            disambiguated[index] = base
            continue
        parent = Path(item.get('relative_path') or item['name']).parent
        if parent != Path():
            candidate_parents[index] = to_safe_path_segment(f'{parent.as_posix()}_{base}', fallback=base)

    parent_counts = Counter(candidate_parents.values())
    for index, combined in candidate_parents.items():
        if parent_counts[combined] == 1 and combined not in used:
            disambiguated[index] = combined
            used.add(combined)

    result: list[str] = []
    for index, base in enumerate(bases):
        if index in disambiguated:
            result.append(disambiguated[index])
            continue
        suffix = 1
        while f'{base}_{suffix}' in used:
            suffix += 1
        unique = f'{base}_{suffix}'
        used.add(unique)
        result.append(unique)
    return result


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    real_src = src.resolve(strict=True)
    try:
        os.link(real_src, dst)
    except OSError as error:
        if error.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOTSUP}:
            raise
        shutil.copy2(real_src, dst)


def _materialize_output(origin: Path, target_dir: Path) -> None:
    """Materialize one item's exported file or directory into ``target_dir``."""
    if origin.is_dir():
        if target_dir.resolve().is_relative_to(origin):
            message = 'ForEach output directory contains its own result destination'
            raise ValueError(message)
        _remove_path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for root, _, files in os.walk(origin, followlinks=True):
            rel_root = Path(root).relative_to(origin)
            dest_root = target_dir / rel_root
            dest_root.mkdir(parents=True, exist_ok=True)
            for file_name in files:
                _link_or_copy_file(Path(root) / file_name, dest_root / file_name)
        return
    if origin.is_file():
        _remove_path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        _link_or_copy_file(origin, target_dir / origin.name)
        return
    message = f'ForEach output is not a file or directory: {origin}'
    raise ValueError(message)


def _child_sample_name(base_name: str | None, item_name: str, index: int) -> str:
    """Give one file a stable name based on its upstream sample and filename."""
    stem = re.sub(r'[^A-Za-z0-9._-]', '_', Path(item_name).stem).strip('._-') or f'item_{index + 1}'
    if not base_name:
        return stem
    if stem == base_name or stem.startswith(tuple(f'{base_name}{separator}' for separator in '._-')):
        return stem
    return f'{base_name}.{stem}'


def _child_graph(graph: WorkflowDefinition, paths: dict[str, str], sample_name: str) -> WorkflowDefinition:
    """Bind each exposed child input to a persisted, ordinary DAG source."""
    child = graph.model_copy(deep=True)
    if child.interface is None:
        raise ValueError
    for index, port in enumerate(child.interface.inputs):
        source_id = f'@foreach/input/{index}'
        child.nodes.append(
            Node(
                id=source_id,
                type='resource_frozen_path',
                data={'path': paths[port.id], 'sample_name': sample_name},
                dragHandle='',
                zIndex=0,
            )
        )
        for target_index, target in enumerate(port.targets):
            child.edges.append(
                Edge(
                    id=f'@foreach/edge/{index}/{target_index}',
                    source=source_id,
                    sourceHandle=f'{source_id}-out-file_path',
                    target=target.node_id,
                    targetHandle=f'{target.node_id}-in-{target.handle}',
                )
            )
    child.interface.inputs = []
    return child


def _initialize_ready_foreach(node_uid: uuid.UUID) -> None:
    """Resolve upstream collection files outside any lock, then persist waiting child runs."""
    with Session(engine) as session:
        node = node_run_crud.get(session, node_uid)
        if node is None or node.status != NodeRunStatus.READY:
            return
        parent = run_crud.get(session, node.run_uid)
        if parent is None:
            raise ValueError
        if parent.cancel_requested:
            with session.begin():
                locked_parent = run_crud.get(session, parent.uid, lock=True)
                locked_node = node_run_crud.get(session, node_uid, lock=True)
                if locked_parent is not None and locked_node is not None and locked_node.status == NodeRunStatus.READY:
                    locked_node.status = NodeRunStatus.CANCELLED
                    locked_node.error_message = 'Cancelled by user'
                    locked_node.end_time = utc_now()
                    settle_run_if_complete(session, locked_parent)
            return
        plan: dict[str, Any] = dict(node.prepared_data)
        parent_run_uid = parent.uid
        parent_sample_uid = parent.sample_uid

    kwargs = plan['kwargs']
    refs = kwargs['inputs']
    sources = {key: get_node_output(ref['source_uid'], ref['source_k']) for key, ref in refs.items()}
    folder_path, base_sample_name = sources.pop(kwargs['item_port_id'])
    collection_path = freeze_file_collection(
        folder_value=folder_path,
        pattern=kwargs['pattern'],
        output_dir=kwargs['output_dir'],
    )
    items = read_collection(str(collection_path))
    subfolders = assign_item_subfolders(items)
    items_with_subfolders = [
        {**item, 'subfolder': subfolder} for item, subfolder in zip(items, subfolders, strict=True)
    ]
    paths = {key: path for key, (path, _) in sources.items()}
    if not base_sample_name:
        base_sample_name = next((name for _, name in sources.values() if name), None)
    if not base_sample_name and parent_sample_uid is not None:
        with Session(engine) as session:
            sample = sample_crud.get(session, parent_sample_uid)
            base_sample_name = sample.sample_name if sample else None
    graph = WorkflowDefinition.model_validate(kwargs['workflow'])

    with Session(engine) as session, session.begin():
        parent = run_crud.get(session, parent_run_uid, lock=True)
        if parent is None:
            raise ValueError
        node = node_run_crud.get(session, node_uid, lock=True)
        if node is None or node.status != NodeRunStatus.READY:
            return
        if parent.cancel_requested:
            node.status = NodeRunStatus.CANCELLED
            node.error_message = 'Cancelled by user'
            node.end_time = utc_now()
            settle_run_if_complete(session, parent)
            return
        node.prepared_data = {
            **plan,
            'items': items_with_subfolders,
            'shared_paths': paths,
            'base_sample_name': base_sample_name,
        }
        node.status = NodeRunStatus.RUNNING
        node.start_time = utc_now()
        if parent.status == RunStatus.PENDING:
            parent.status = RunStatus.RUNNING
        parent.settled = False
        if parent.start_time is None:
            parent.start_time = utc_now()
        for index, item in enumerate(items_with_subfolders):
            subfolder = item['subfolder']
            child = WorkflowRun(
                uid=random_uid(),
                generation=1,
                name=f'{parent.name} / {item["name"]}',
                owner_id=parent.owner_id,
                project_id=parent.project_id,
                sample_uid=parent.sample_uid,
                workflow_uid=None,
                parent_node_uid=node.uid,
                item_key=item['key'],
                item_index=index,
                item_name=item['name'],
                base_dir=str(Path(kwargs['output_dir']) / 'children' / subfolder),
                workflow=graph.model_copy(deep=True),
                status=RunStatus.PENDING,
                settled=False,
            )
            run_crud.insert(session, child)


def _output_source(graph: WorkflowDefinition, node_id: str, handle: str, path: tuple[str, ...] = ()) -> tuple[str, str]:
    node = next(candidate for candidate in graph.nodes if candidate.id == node_id)
    if node.type != 'subgraph':
        return definition_id((*path, node_id)), handle
    child = WorkflowDefinition.model_validate(node.data['workflow'])
    if child.interface is None:
        raise ValueError
    port = next(candidate for candidate in child.interface.outputs if candidate.id == handle)
    return _output_source(child, port.source.node_id, port.source.handle, (*path, node_id))


def _publish_results(snapshot: _PublishSnapshot) -> ToolOutput:
    """Materialize each output handle as ``<results>/<handle>/<item>/<file_or_dir>``."""
    graph = snapshot.graph
    if graph.interface is None:
        raise ValueError
    results = snapshot.results_dir
    results.mkdir(parents=True, exist_ok=True)
    port_folders = assign_output_folders(graph.interface.outputs)
    for folder_name in port_folders.values():
        (results / folder_name).mkdir(parents=True, exist_ok=True)

    for child in snapshot.children:
        if child.status != RunStatus.SUCCEEDED:
            continue
        for port in graph.interface.outputs:
            source_id, handle = _output_source(graph, port.source.node_id, port.source.handle)
            recorded = child.node_outputs.get(source_id)
            if recorded is None:
                message = f'ForEach item {child.item_key} lacks output {port.name}'
                raise ValueError(message)
            all_files, base_dir = recorded
            value = all_files.get(handle)
            if value is None and handle == 'workdir':
                value = base_dir
            if value is None:
                message = f'ForEach item {child.item_key} lacks output {port.name}'
                raise ValueError(message)
            origin = Path(value).resolve(strict=True)
            target_dir = results / port_folders[port.id] / child.subfolder
            _materialize_output(origin, target_dir)

    return ToolOutput(result={port.id: results / port_folders[port.id] for port in graph.interface.outputs})


def _start_waiting_children(node_uid: uuid.UUID) -> bool:
    """Start waiting items up to concurrency capacity without locking started children."""
    with Session(engine) as session, session.begin():
        run_uid = node_run_crud.get_run_uid(session, node_uid)
        if run_uid is None:
            return False
        parent = run_crud.get(session, run_uid, lock=True)
        node = node_run_crud.get(session, node_uid, lock=True, skip_locked=True)
        if node is None or node.status != NodeRunStatus.RUNNING:
            return False
        if parent is not None and parent.cancel_requested:
            run_crud.update_unstarted_children(
                session,
                node.uid,
                {
                    'status': RunStatus.CANCELLED,
                    'cancel_requested': True,
                    'settled': True,
                    'end_time': utc_now(),
                },
            )
            return run_crud.count_unsettled_children_for_node(session, node.uid) == 0
        active = run_crud.count_active_children(session, node.uid)
        capacity = get_settings().worker.execution.MAX_PARALLEL_ITEMS - active
        if capacity > 0:
            waiting = run_crud.lock_unstarted_children(session, node.uid, capacity)
            for child in waiting:
                if child.item_index is None:
                    raise ValueError
                index = child.item_index
                item = node.prepared_data['items'][index]
                sample_name = _child_sample_name(node.prepared_data['base_sample_name'], item['name'], index)
                paths = {
                    **node.prepared_data['shared_paths'],
                    node.prepared_data['kwargs']['item_port_id']: item['path'],
                }
                child.workflow = _child_graph(child.workflow, paths, sample_name)
                child.start_time = utc_now()
                # Clear premature settlement left on waiting items by older dispatchers.
                child.status = RunStatus.PENDING
                child.settled = False
                child.end_time = None
                compile_run(session, child, sample_name=sample_name)
        return run_crud.count_unsettled_children_for_node(session, node.uid) == 0


def _finalize_settled_foreach(node_uid: uuid.UUID) -> tuple[ToolOutput | None, str | None, bool]:
    """Snapshot settled child outputs, close DB session, then publish results on disk."""
    with Session(engine) as session:
        node = node_run_crud.get(session, node_uid)
        if node is None or node.status != NodeRunStatus.RUNNING:
            return None, None, False
        parent = run_crud.get(session, node.run_uid)
        children = run_crud.list_children(session, node.uid)
        if any(not child.settled for child in children):
            return None, None, False
        if parent is not None and parent.cancel_requested:
            return None, None, True
        nodes_by_run: dict[uuid.UUID, dict[str, tuple[dict[str, str], str | None]]] = {
            child.uid: {} for child in children
        }
        for child_node in node_run_crud.list_for_runs(session, list(nodes_by_run)):
            if child_node.tool_output is None:
                continue
            nodes_by_run[child_node.run_uid][child_node.definition_node_id] = (
                {key: str(val) for key, val in child_node.tool_output.all_files().items()},
                child_node.base_dir,
            )
        kwargs = node.prepared_data['kwargs']
        items = node.prepared_data['items']
        fallback_subfolders = assign_item_subfolders(items)
        child_snapshots = tuple(
            _ChildSnapshot(
                uid=child.uid,
                item_key=child.item_key or '',
                item_name=child.item_name or '',
                status=child.status,
                subfolder=items[index].get('subfolder') or fallback_subfolders[index],
                node_outputs=nodes_by_run[child.uid],
            )
            for index, child in enumerate(children)
        )
        snapshot = _PublishSnapshot(
            graph=WorkflowDefinition.model_validate(kwargs['workflow']),
            results_dir=Path(kwargs['output_dir']) / 'results',
            children=child_snapshots,
        )

    output = _publish_results(snapshot)
    if any(child.status == RunStatus.FAILED for child in snapshot.children):
        return output, 'One or more ForEach items failed', False
    return output, None, False


def advance_foreach() -> int:
    """Advance ready and running control nodes without occupying Celery workers."""
    with Session(engine) as session:
        candidates = node_run_crud.list_uids_by_status(
            session, [NodeRunStatus.READY, NodeRunStatus.RUNNING], node_type='foreach'
        )
    for uid in candidates:
        try:
            _initialize_ready_foreach(uid)
            if not _start_waiting_children(uid):
                continue
            output, error, cancelled = _finalize_settled_foreach(uid)
        except OperationalError:
            logger.exception(f'Transient ForEach database failure for {uid}; recovery will retry')
            continue
        except Exception as exc:
            logger.exception(f'ForEach coordination failed for {uid}')
            mark_node_failed(uid, exc)
        else:
            if cancelled:
                mark_node_cancelled(uid, 'Cancelled by user')
            elif error:
                mark_node_failed(uid, error, output=output)
            elif output is not None:
                mark_node_succeeded(uid, output)
    return len(candidates)
