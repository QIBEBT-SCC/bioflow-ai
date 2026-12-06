"""Durable, bounded child-run coordination for dynamic file collections."""

import hashlib
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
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
from bioflow_ai.services.workflow.collection import read_collection
from bioflow_ai.services.workflow.compiler import compile_run
from bioflow_ai.services.workflow.execution_context import get_node_output
from bioflow_ai.services.workflow.runtime import mark_node_failed, mark_node_succeeded
from bioflow_ai.services.workflow.subgraphs import definition_id
from bioflow_ai.utils.system import random_uid, utc_now


@dataclass(frozen=True)
class _ChildSnapshot:
    uid: uuid.UUID
    item_key: str
    item_name: str
    status: RunStatus
    relative_path: str
    subfolder: str
    node_outputs: dict[str, tuple[dict[str, str], str | None]]


@dataclass(frozen=True)
class _PublishSnapshot:
    graph: WorkflowDefinition
    results_dir: Path
    children: tuple[_ChildSnapshot, ...]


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
        plan: dict[str, Any] = dict(node.prepared_data)
        parent_run_uid = parent.uid
        parent_sample_uid = parent.sample_uid

    kwargs = plan['kwargs']
    refs = kwargs['inputs']
    sources = {key: get_node_output(ref['source_uid'], ref['source_k']) for key, ref in refs.items()}
    collection_path, base_sample_name = sources.pop('collection')
    items = read_collection(collection_path)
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
        node.prepared_data = {**plan, 'items': items, 'shared_paths': paths, 'base_sample_name': base_sample_name}
        node.status = NodeRunStatus.RUNNING
        node.start_time = utc_now()
        if parent.status == RunStatus.PENDING:
            parent.status = RunStatus.RUNNING
        parent.settled = False
        if parent.start_time is None:
            parent.start_time = utc_now()
        for index, item in enumerate(items):
            subfolder = f'{kwargs["subfolder_prefix"]}_{index + 1}'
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
    """Copy succeeded item outputs into ``results`` and atomically write ``manifest.json``."""
    graph = snapshot.graph
    if graph.interface is None:
        raise ValueError
    results = snapshot.results_dir
    results.mkdir(parents=True, exist_ok=True)
    manifest_items = []
    for child in snapshot.children:
        outputs: dict[str, str] = {}
        for port in graph.interface.outputs if child.status == RunStatus.SUCCEEDED else []:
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
            target_root = results / child.subfolder / hashlib.sha256(port.id.encode()).hexdigest()[:24]
            target_root.parent.mkdir(parents=True, exist_ok=True)
            if origin.is_dir():
                if target_root.is_relative_to(origin):
                    message = 'ForEach output directory contains its own result destination'
                    raise ValueError(message)
                shutil.copytree(origin, target_root, dirs_exist_ok=True)
                target = target_root
            elif origin.is_file():
                target_root.mkdir(parents=True, exist_ok=True)
                target = target_root / origin.name
                shutil.copy2(origin, target)
            else:
                message = f'ForEach output is not a file or directory: {origin}'
                raise ValueError(message)
            outputs[port.id] = target.relative_to(results).as_posix()
        manifest_items.append(
            {
                'key': child.item_key,
                'name': child.item_name,
                'relative_path': child.relative_path,
                'subfolder': child.subfolder,
                'status': child.status.value,
                'run_uid': str(child.uid),
                'outputs': outputs,
            }
        )
    manifest = results / 'manifest.json'
    temporary = results / f'.manifest.{uuid.uuid4().hex}.tmp'
    temporary.write_bytes(orjson.dumps({'version': 1, 'items': manifest_items}))
    temporary.replace(manifest)
    return ToolOutput(result={'results_folder': results})


def _start_waiting_children(node_uid: uuid.UUID) -> bool:
    """Start waiting items up to concurrency capacity without locking started children."""
    with Session(engine) as session, session.begin():
        node = node_run_crud.get(session, node_uid, lock=True, skip_locked=True)
        if node is None or node.status != NodeRunStatus.RUNNING:
            return False
        active = run_crud.count_active_children(session, node.uid)
        capacity = get_settings().workflow.MAX_PARALLEL_ITEMS - active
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


def _finalize_settled_foreach(node_uid: uuid.UUID) -> tuple[ToolOutput | None, str | None]:
    """Snapshot settled child outputs, close DB session, then publish results on disk."""
    with Session(engine) as session:
        node = node_run_crud.get(session, node_uid)
        if node is None or node.status != NodeRunStatus.RUNNING:
            return None, None
        children = run_crud.list_children(session, node.uid)
        if any(not child.settled for child in children):
            return None, None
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
        child_snapshots = tuple(
            _ChildSnapshot(
                uid=child.uid,
                item_key=child.item_key or '',
                item_name=child.item_name or '',
                status=child.status,
                relative_path=items[index]['relative_path'],
                subfolder=f'{kwargs["subfolder_prefix"]}_{index + 1}',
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
        return output, 'One or more ForEach items failed'
    return output, None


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
            output, error = _finalize_settled_foreach(uid)
        except OperationalError:
            logger.exception(f'Transient ForEach database failure for {uid}; recovery will retry')
            continue
        except Exception as exc:
            logger.exception(f'ForEach coordination failed for {uid}')
            mark_node_failed(uid, exc)
        else:
            if error:
                mark_node_failed(uid, error, output=output)
            elif output is not None:
                mark_node_succeeded(uid, output)
    return len(candidates)
