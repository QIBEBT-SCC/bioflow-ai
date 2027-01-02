"""Creation, rerun and read models for durable workflow runs."""

import contextlib
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import ValidationError
from sqlalchemy.orm import Session

from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import project_file_mapping as project_file_mapping_crud
from bioflow_ai.crud import project_workflow as project_workflow_crud
from bioflow_ai.crud import user as user_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.crud.tools import tool as tool_crud
from bioflow_ai.models.resource import Sample
from bioflow_ai.models.workflow import NodeRun, ProjectWorkflow, WorkflowRun
from bioflow_ai.schemas.project_workflow import WorkflowRunCancelResult, WorkflowRunResult
from bioflow_ai.schemas.user import CurrentUser
from bioflow_ai.schemas.workflow_config import SwitchDecision
from bioflow_ai.schemas.workflow_run import (
    ACTIVE_NODE_STATUSES,
    NodeRunData,
    NodeRunPublic,
    NodeRunRecord,
    NodeRunStatistics,
    NodeRunStatus,
    PaginatedNodeRuns,
    PaginatedWorkflowRuns,
    RunStatus,
    TaskTimeline,
    WorkflowRunPatch,
    WorkflowRunPublic,
    WorkflowRunRecord,
    WorkflowRunStatistics,
    WorkflowRunSummary,
)
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.resource.collections import remove_sample_collection_entries
from bioflow_ai.services.workflow.batch_graph import lower_batch_subgraphs
from bioflow_ai.services.workflow.compiler import compile_run
from bioflow_ai.services.workflow.runtime import cancel_run_in_session, signal_nodes_cancelled
from bioflow_ai.services.workflow.subgraphs import (
    SubgraphError,
    flatten_workflow,
    inject_run_data,
    project_run_graph_state,
)
from bioflow_ai.utils.file.paths import to_safe_path_segment
from bioflow_ai.utils.system import random_uid, utc_now

STORAGE_PATH = get_settings().persistent.storage.STORAGE_PATH
_NO_RUN = 'No run exists for this workflow'


class WorkflowRunConflictError(RuntimeError):
    """Run history cannot be changed until its active generation settles."""


class WorkflowRunNotFoundError(RuntimeError):
    """The requested workflow run or project workflow does not exist."""


class WorkflowRunCancelNotAllowedError(RuntimeError):
    """Child runs cannot be cancelled independently of their parent run."""


def _project_runs_root(project_id: int) -> Path:
    return Path(STORAGE_PATH).absolute() / 'proj' / str(project_id) / 'runs'


def _project_output_root(project_id: int, workflow: ProjectWorkflow, sample: Sample | None) -> Path:
    segment = f'{to_safe_path_segment(workflow.name)}-{workflow.storage_uid}'
    root = _project_runs_root(project_id) / segment
    if sample is None:
        return root / 'project'
    sample_segment = f'{to_safe_path_segment(sample.sample_name)}-{sample.uid}'
    return root / sample_segment


def _cleanup_stale_outputs(
    run_base_dir: str,
    stale_dirs: Sequence[Path],
    stale_files: Sequence[Path],
) -> None:
    """Remove only non-reused node outputs strictly inside the run's base directory."""
    root = Path(run_base_dir).resolve()
    for stale_dir in stale_dirs:
        resolved = stale_dir.resolve()
        if resolved == root or not resolved.is_relative_to(root):
            continue
        if resolved.is_symlink() or resolved.is_file():
            resolved.unlink(missing_ok=True)
        elif resolved.exists():
            shutil.rmtree(resolved)

    for stale_file in stale_files:
        resolved = stale_file.resolve()
        if not resolved.parent.is_relative_to(root):
            continue
        if resolved.is_file() or resolved.is_symlink():
            resolved.unlink(missing_ok=True)


def _create_or_rerun_project_run(
    session: Session,
    *,
    project_id: int,
    project_name: str,
    workflow: ProjectWorkflow,
    current_user: CurrentUser,
    sample: Sample | None,
    run_name_prefix: str | None,
) -> WorkflowRun:
    sample_uid = sample.uid if sample else None
    sample_name = sample.sample_name if sample else None
    existing = run_crud.find_project_run(session, project_id, workflow.uid, sample_uid)
    output_root = _project_output_root(project_id, workflow, sample)

    if existing is not None:
        if not existing.settled:
            label = sample_name or project_name
            message = f'{label} already has an unsettled workflow run'
            raise WorkflowRunConflictError(message)
        previous_workflow = existing.workflow
        previous_nodes = node_run_crud.list_for_runs(session, [existing.uid])
        existing.generation += 1
        existing.workflow = workflow.workflow.model_copy(deep=True)
        existing.status = RunStatus.PENDING
        existing.settled = False
        existing.cancel_requested = False
        existing.start_time = None
        existing.end_time = None
        compile_result = compile_run(
            session,
            existing,
            sample_name=sample_name,
            previous_workflow=previous_workflow,
            previous_nodes=previous_nodes,
        )
        if sample is None:
            project_file_mapping_crud.delete_dynamic_for_workflow(
                session,
                project_id=project_id,
                workflow_uid=workflow.uid,
                exclude_keywords=compile_result.reused_project_marks,
            )
        else:
            removed = sample_crud.delete_dynamic_files_for_workflow(
                session,
                sample_uid=sample.uid,
                workflow_uid=workflow.uid,
                exclude_tags=compile_result.reused_sample_marks,
            )
            remove_sample_collection_entries(removed)
        _cleanup_stale_outputs(existing.base_dir, compile_result.stale_dirs, compile_result.stale_files)
        return existing

    run_uid = random_uid()
    label = sample_name or project_name
    run_name = f'{run_name_prefix}-{label}' if run_name_prefix else f'{project_name}-{workflow.name}-{label}'
    run = WorkflowRun(
        uid=run_uid,
        generation=1,
        name=run_name,
        owner_id=current_user.id,
        project_id=project_id,
        workflow_uid=workflow.uid,
        sample_uid=sample_uid,
        base_dir=str(output_root / 'generation-1'),
        workflow=workflow.workflow.model_copy(deep=True),
    )
    run_crud.insert(session, run)
    session.flush()

    if sample is None:
        project_file_mapping_crud.delete_dynamic_for_workflow(
            session,
            project_id=project_id,
            workflow_uid=workflow.uid,
        )
    else:
        removed = sample_crud.delete_dynamic_files_for_workflow(
            session,
            sample_uid=sample.uid,
            workflow_uid=workflow.uid,
        )
        remove_sample_collection_entries(removed)
    compile_run(session, run, sample_name=sample_name)
    return run


def create_project_runs_in_session(
    session: Session,
    *,
    project_id: int,
    project_name: str,
    workflow: ProjectWorkflow,
    samples: Sequence[Sample | None],
    current_user: CurrentUser,
    run_name_prefix: str | None,
) -> list[WorkflowRun]:
    """Compile the requested generations without committing the caller's transaction."""
    workflow_uid = workflow.uid
    revision = workflow.revision
    runs: list[WorkflowRun] = []
    locked = project_workflow_crud.get(session, project_id, workflow_uid, lock=True)
    if locked is None:
        message = 'Workflow not found in this project'
        raise WorkflowRunNotFoundError(message)
    if not locked.enabled or locked.revision != revision:
        message = 'Workflow is disabled or changed. Refresh before running.'
        raise WorkflowRunConflictError(message)
    for sample in samples:
        run = _create_or_rerun_project_run(
            session,
            project_id=project_id,
            project_name=project_name,
            workflow=locked,
            current_user=current_user,
            sample=sample,
            run_name_prefix=run_name_prefix,
        )
        runs.append(run)
    return runs


def create_project_runs(
    session: Session,
    *,
    project_id: int,
    project_name: str,
    workflow: ProjectWorkflow,
    samples: Sequence[Sample | None],
    current_user: CurrentUser,
    run_name_prefix: str | None,
) -> WorkflowRunResult:
    """Atomically create or rerun all requested sample/project generations."""
    with committing(session):
        runs = create_project_runs_in_session(
            session,
            project_id=project_id,
            project_name=project_name,
            workflow=workflow,
            samples=samples,
            current_user=current_user,
            run_name_prefix=run_name_prefix,
        )
        run_uids = [run.uid for run in runs]
    return WorkflowRunResult(run_uids=run_uids, count=len(run_uids))


def _delete_project_workflow_outputs(project_id: int, storage_uid: uuid.UUID) -> None:
    root = _project_runs_root(project_id)
    storage = Path(STORAGE_PATH).absolute()
    if root.resolve() != storage.resolve() / root.relative_to(storage):
        message = 'Project run directory contains a symbolic link'
        raise OSError(message)
    try:
        directories = list(root.iterdir())
    except FileNotFoundError:
        return

    # The workflow name can change between generations. Its storage key is stable across all output directories.
    for directory in directories:
        if directory.name.endswith(f'-{storage_uid}'):
            shutil.rmtree(directory)


def reset_project_workflow_runs(
    session: Session, project_id: int, workflow_uid: uuid.UUID, *, delete_definition: bool = False
) -> None:
    """Delete settled runs, their dynamic file references, and all local generations."""
    with committing(session):
        locked = project_workflow_crud.get(session, project_id, workflow_uid, lock=True)
        if locked is None:
            message = 'Workflow not found in this project'
            raise WorkflowRunNotFoundError(message)
        current_runs = run_crud.list_for_workflow(
            session, project_id=project_id, workflow_uid=workflow_uid, owner_id=None
        )
        if any(not run.settled for run in current_runs):
            message = 'Wait for all workflow runs to finish before resetting'
            raise WorkflowRunConflictError(message)

        project_file_mapping_crud.delete_dynamic_for_workflow(session, project_id=project_id, workflow_uid=workflow_uid)
        removed = sample_crud.delete_dynamic_files_by_producer(session, workflow_uid, project_id=project_id)
        remove_sample_collection_entries(removed)
        run_crud.delete_for_workflow(session, project_id, workflow_uid)
        # Keep the records available for retry if output cleanup fails.
        _delete_project_workflow_outputs(project_id, locked.storage_uid)
        if delete_definition:
            session.delete(locked)


def cancel_workflow_run(session: Session, run_uid: uuid.UUID) -> WorkflowRun:
    """Cancel one unsettled top-level workflow run and signal running workers."""
    running_node_uids: list[uuid.UUID] = []
    with committing(session):
        run = run_crud.get(session, run_uid, lock=True)
        if run is None:
            raise WorkflowRunNotFoundError(_NO_RUN)
        if run.parent_node_uid is not None:
            message = 'ForEach item runs cannot be cancelled individually; cancel the parent run instead'
            raise WorkflowRunCancelNotAllowedError(message)
        if run.settled:
            message = 'Workflow run has already finished'
            raise WorkflowRunConflictError(message)
        running_node_uids = cancel_run_in_session(session, run)
    if running_node_uids:
        signal_nodes_cancelled(running_node_uids)
    return run


def cancel_project_workflow_runs(
    session: Session,
    project_id: int,
    workflow_uid: uuid.UUID,
) -> WorkflowRunCancelResult:
    """Cancel all unsettled top-level runs for a project workflow."""
    cancelled_run_uids: list[uuid.UUID] = []
    running_node_uids: list[uuid.UUID] = []
    with committing(session):
        locked = project_workflow_crud.get(session, project_id, workflow_uid, lock=True)
        if locked is None:
            message = 'Workflow not found in this project'
            raise WorkflowRunNotFoundError(message)
        unsettled_runs = run_crud.list_unsettled_for_workflow(
            session,
            project_id=project_id,
            workflow_uid=workflow_uid,
        )
        for candidate in unsettled_runs:
            locked = run_crud.get(session, candidate.uid, lock=True)
            if locked is None or locked.settled:
                continue
            cancelled_run_uids.append(locked.uid)
            running_node_uids.extend(cancel_run_in_session(session, locked))
    if running_node_uids:
        signal_nodes_cancelled(running_node_uids)
    return WorkflowRunCancelResult(run_uids=cancelled_run_uids, count=len(cancelled_run_uids))


def file_still_written(nodes: Sequence[NodeRun]) -> bool:
    """Whether a file under these nodes' directories may still change or belongs to an unfinished node.

    Successive pass-through Tools share one workspace. There only a running node blocks previews, so a failed
    node's retained scene and its predecessors' results stay inspectable.
    """
    nodes = [n for n in nodes if n.status != NodeRunStatus.SKIPPED]
    writers = Counter(node.base_dir for node in nodes)
    return any(
        node.status == NodeRunStatus.RUNNING if writers[node.base_dir] > 1 else node.status != NodeRunStatus.SUCCEEDED
        for node in nodes
    )


def _to_node_record(node: NodeRun, run: WorkflowRun, owner_username: str) -> NodeRunRecord:
    return NodeRunRecord(
        uid=node.uid,
        run_uid=node.run_uid,
        run_name=run.name,
        generation=run.generation,
        definition_node_id=node.definition_node_id,
        node_type=node.node_type,
        name=node.name,
        track_progress=node.track_progress,
        status=node.status,
        reused=_is_reused(node),
        owner_id=run.owner_id,
        owner_username=owner_username,
        project_id=run.project_id,
        workflow_uid=run.workflow_uid,
        sample_uid=run.sample_uid,
        parent_node_uid=run.parent_node_uid,
        item_name=run.item_name,
        create_time=node.create_time,
        start_time=node.start_time,
        end_time=node.end_time,
    )


def to_node_public(session: Session, node: NodeRun) -> NodeRunPublic:
    """Build task-center details for one current-generation node execution."""
    run = run_crud.get(session, node.run_uid)
    if run is None:
        raise ValueError

    owner = user_crud.get_by_id(session, run.owner_id)
    if owner is None:
        raise ValueError
    tool = tool_crud.get_summary(session, node.tool_uid) if node.tool_uid is not None else None
    record = _to_node_record(node, run, owner.username)
    return NodeRunPublic(
        **record.model_dump(),
        tool_uid=node.tool_uid,
        tool_name=tool.name if tool is not None else None,
        tool_description=tool.description if tool is not None else None,
        base_dir=node.base_dir,
        commands=node.commands,
        error_message=node.error_message,
        tool_output=node.tool_output,
        system=node.system,
        hostname=node.hostname,
        worker_id=node.worker_id,
        queued_at=node.queued_at,
        heartbeat_at=node.heartbeat_at,
    )


def list_node_runs(
    session: Session,
    *,
    owner_id: int | None,
    project_id: int | None = None,
    status: NodeRunStatus | None = None,
    offset: int = 0,
    limit: int = 20,
) -> PaginatedNodeRuns:
    """Return current-generation node executions for the task center."""
    rows, total = node_run_crud.get_page(
        session, owner_id=owner_id, project_id=project_id, status=status, offset=offset, limit=limit
    )
    return PaginatedNodeRuns(
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + limit < total,
        data=[_to_node_record(node, run, owner_username) for node, run, owner_username in rows],
    )


def task_timeline(
    session: Session, *, owner_id: int | None, minutes: int, limit: int, include_active: bool = False
) -> TaskTimeline:
    """Use one extra row to detect truncation without a separate count."""
    rows = node_run_crud.list_timeline(
        session,
        owner_id=owner_id,
        since=utc_now() - timedelta(minutes=minutes),
        limit=limit + 1,
        include_active=include_active,
    )
    if include_active:
        active = [row for row in rows if row.status in ACTIVE_NODE_STATUSES]
        history = [row for row in rows if row.status not in ACTIVE_NODE_STATUSES]
        history.sort(
            key=lambda row: (row.end_time is None, row.end_time or row.start_time or row.create_time, row.uid),
            reverse=True,
        )
        return TaskTimeline(data=active + history[:limit], has_more=len(history) > limit)
    return TaskTimeline(data=rows[:limit], has_more=len(rows) > limit)


def recent_node_runs(
    session: Session,
    *,
    owner_id: int | None,
    hours: int,
    limit: int = 1000,
) -> list[NodeRunRecord]:
    """Return recent current-generation node executions for the task timeline."""
    rows = node_run_crud.list_recent(session, owner_id=owner_id, since=utc_now() - timedelta(hours=hours), limit=limit)
    return [_to_node_record(node, run, username) for node, run, username in rows]


def list_node_runs_for_run(session: Session, run: WorkflowRun) -> list[NodeRunRecord]:
    """Return current-generation node executions in workflow definition order."""
    owner = user_crud.get_by_id(session, run.owner_id)
    if owner is None:
        raise ValueError
    nodes = node_run_crud.list_task_records(session, run.uid)
    return [_to_node_record(node, run, owner.username) for node in nodes]


def _is_reused(node: NodeRun | node_run_crud.NodeProgress) -> bool:
    if isinstance(node, node_run_crud.NodeProgress):
        return node.reused
    return bool((node.prepared_data or {}).get('reused'))


def _as_utc_timestamp(value: datetime) -> float:
    return (value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)).timestamp()


def _reused_duration_seconds(nodes: Sequence[NodeRun | node_run_crud.NodeProgress]) -> float:
    intervals: list[tuple[float, float]] = []
    for node in nodes:
        if not _is_reused(node) or node.start_time is None or node.end_time is None:
            continue
        start_ts = _as_utc_timestamp(node.start_time)
        end_ts = _as_utc_timestamp(node.end_time)
        if end_ts > start_ts:
            intervals.append((start_ts, end_ts))

    if not intervals:
        return 0.0

    intervals.sort()
    total = 0.0
    merged_start, merged_end = intervals[0]
    for start_ts, end_ts in intervals[1:]:
        if start_ts <= merged_end:
            merged_end = max(merged_end, end_ts)
        else:
            total += merged_end - merged_start
            merged_start, merged_end = start_ts, end_ts
    total += merged_end - merged_start
    return round(total, 3)


def _node_statistics(nodes: Sequence[NodeRun | node_run_crud.NodeProgress]) -> NodeRunStatistics:
    counts = dict.fromkeys(NodeRunStatus, 0)
    reused_count = 0
    for node in nodes:
        count = node.count if isinstance(node, node_run_crud.NodeProgress) else 1
        counts[node.status] += count
        if _is_reused(node):
            reused_count += count
    return NodeRunStatistics(
        total=sum(counts.values()),
        pending=counts[NodeRunStatus.PENDING],
        ready=counts[NodeRunStatus.READY],
        queued=counts[NodeRunStatus.QUEUED],
        running=counts[NodeRunStatus.RUNNING],
        succeeded=counts[NodeRunStatus.SUCCEEDED],
        failed=counts[NodeRunStatus.FAILED],
        skipped=counts[NodeRunStatus.SKIPPED],
        blocked=counts[NodeRunStatus.BLOCKED],
        cancelled=counts[NodeRunStatus.CANCELLED],
        reused=reused_count,
    )


def build_preview_data(run: WorkflowRun, nodes: list[NodeRun]) -> dict[str, dict[str, str | int]]:
    """Project current-generation file outputs onto presentation nodes without reading file contents."""
    node_by_definition = {node.definition_node_id: node for node in nodes}
    preview_by_definition: dict[str, dict[str, str | int]] = {}
    try:
        flat_graph = flatten_workflow(lower_batch_subgraphs(run.workflow))
    except (SubgraphError, ValidationError) as error:
        logger.warning('Skipping preview data for run {}: {}', run.uid, error)
        return {}
    flat_nodes = {node.id: node for node in flat_graph.nodes}
    for edge in flat_graph.edges:
        target = flat_nodes.get(edge.target)
        if target is None or target.type != 'image_preview':
            continue
        source = node_by_definition.get(edge.source)
        if source is None or source.status not in {
            NodeRunStatus.SKIPPED,
            NodeRunStatus.SUCCEEDED,
            NodeRunStatus.FAILED,
            NodeRunStatus.BLOCKED,
            NodeRunStatus.CANCELLED,
        }:
            continue
        preview: dict[str, str | int] = {'run_uid': str(run.uid), 'generation': run.generation}
        output_key = edge.sourceHandle.removeprefix(f'{edge.source}-out-')
        control = source.tool_output.control if source.tool_output else None
        if source.status == NodeRunStatus.SKIPPED or (
            source.status == NodeRunStatus.SUCCEEDED
            and isinstance(control, SwitchDecision)
            and control.selected_case != output_key
        ):
            preview['error'] = 'upstream_skipped'
        elif source.status != NodeRunStatus.SUCCEEDED:
            preview['error'] = 'upstream_failed'
        else:
            value = source.tool_output.result.get(output_key) if source.tool_output else None
            if value is None:
                preview['error'] = 'missing_path'
            else:
                try:
                    path = Path(value)
                    base = Path(run.base_dir).resolve()
                    resolved = (path if path.is_absolute() else base / path).resolve()
                    if not resolved.is_relative_to(base):
                        preview['error'] = 'outside_run'
                    elif resolved.suffix.lower() not in {
                        '.png',
                        '.jpg',
                        '.jpeg',
                        '.webp',
                        '.gif',
                        '.svg',
                        '.avif',
                        '.bmp',
                    }:
                        preview['error'] = 'unsupported_format'
                    else:
                        preview['path'] = resolved.relative_to(base).as_posix()
                except (OSError, RuntimeError):
                    preview['error'] = 'outside_run'
        preview_by_definition[edge.target] = preview
    return preview_by_definition


def to_public(session: Session, run: WorkflowRun) -> WorkflowRunPublic:
    """Load and assemble one run's public graph."""
    return _public_runs(session, [run])[0]


def _load_item_statistics(session: Session, nodes: Sequence[NodeRun]) -> dict[str, dict[str, int]]:
    item_statistics: dict[str, dict[str, int]] = {}
    child_rows = run_crud.count_children_by_state(session, [node.uid for node in nodes if node.node_type == 'foreach'])
    for parent_uid, status, has_started, settled, count in child_rows:
        counts = item_statistics.setdefault(
            str(parent_uid), {'total': 0, 'pending': 0, 'running': 0, 'succeeded': 0, 'failed': 0, 'cancelled': 0}
        )
        counts['total'] += count
        state = status.value if settled else ('running' if has_started else 'pending')
        counts[state] += count
    return item_statistics


def _build_node_run_data_map(
    run_uid: uuid.UUID,
    nodes: Sequence[NodeRun],
    item_statistics: dict[str, dict[str, int]],
    outputs: dict[str, dict[str, NodeRunStatus]],
) -> dict[str, dict[str, Any]]:
    return {
        node.definition_node_id: NodeRunData(
            uid=node.uid,
            run_uid=run_uid,
            status=node.status,
            reused=_is_reused(node),
            create_time=node.create_time,
            start_time=node.start_time,
            end_time=node.end_time,
            output_states=outputs.get(node.definition_node_id),
            control=node.tool_output.control.model_dump(mode='json')
            if node.tool_output and node.tool_output.control
            else None,
            item_statistics=item_statistics.get(str(node.uid)),
        ).model_dump(mode='json')
        for node in nodes
    }


def _public_runs(session: Session, runs: list[WorkflowRun]) -> list[WorkflowRunPublic]:
    nodes_by_run: dict[uuid.UUID, list[NodeRun]] = {run.uid: [] for run in runs}
    nodes = node_run_crud.list_for_runs(session, list(nodes_by_run))
    for node in nodes:
        nodes_by_run[node.run_uid].append(node)
    item_statistics = _load_item_statistics(session, nodes)
    parents = run_crud.get_parent_details(
        session, [run.parent_node_uid for run in runs if run.parent_node_uid is not None]
    )
    return [_to_public(run, nodes_by_run[run.uid], item_statistics, parents.get(run.parent_node_uid)) for run in runs]


def _build_run_record(
    run: WorkflowRun,
    parent_details: tuple[uuid.UUID, str, str] | None,
) -> dict[str, Any]:
    record = WorkflowRunRecord.model_validate(run).model_dump()
    if parent_details is not None:
        record['parent_run_uid'], record['parent_run_name'], record['parent_node_name'] = parent_details
    return record


def _to_public(
    run: WorkflowRun,
    nodes: list[NodeRun],
    item_statistics: dict[str, dict[str, int]],
    parent_details: tuple[uuid.UUID, str, str] | None,
) -> WorkflowRunPublic:
    outputs, groups = project_run_graph_state(run.workflow, nodes)
    graph_nodes = inject_run_data(
        run.workflow,
        _build_node_run_data_map(run.uid, nodes, item_statistics, outputs),
        build_preview_data(run, nodes),
        groups,
    )
    record = _build_run_record(run, parent_details)
    return WorkflowRunPublic(
        **record,
        subgraph_states=groups,
        nodes=graph_nodes,
        edges=run.workflow.edges,
        interface=run.workflow.interface,
        node_statistics=_node_statistics(nodes),
        reused_duration_seconds=_reused_duration_seconds(nodes),
    )


def to_patch_state(session: Session, run: WorkflowRun) -> WorkflowRunPatch:
    """Build lightweight runtime state for delta SSE updates without copying graph topology."""
    nodes = node_run_crud.list_for_runs(session, [run.uid])
    item_statistics = _load_item_statistics(session, nodes)
    outputs, groups = project_run_graph_state(run.workflow, nodes)
    return WorkflowRunPatch(
        subgraph_states=groups,
        uid=run.uid,
        generation=run.generation,
        status=run.status,
        settled=run.settled,
        cancel_requested=run.cancel_requested,
        start_time=run.start_time,
        end_time=run.end_time,
        node_statistics=_node_statistics(nodes),
        reused_duration_seconds=_reused_duration_seconds(nodes),
        node_runs=_build_node_run_data_map(run.uid, nodes, item_statistics, outputs),
        preview_data=build_preview_data(run, nodes),
    )


def summary_runs(session: Session, runs: list[WorkflowRun]) -> list[WorkflowRunSummary]:
    """Compute summaries for top-level runs without loading their graphs."""
    nodes_by_run: dict[uuid.UUID, list[node_run_crud.NodeProgress]] = {run.uid: [] for run in runs}
    for node in node_run_crud.list_progress(session, nodes_by_run.keys()):
        nodes_by_run[node.run_uid].append(node)
    summaries: list[WorkflowRunSummary] = []
    for run in runs:
        run_nodes = nodes_by_run[run.uid]
        record = _build_run_record(run, None)
        summaries.append(
            WorkflowRunSummary(
                **record,
                node_statistics=_node_statistics(run_nodes),
                reused_duration_seconds=_reused_duration_seconds(run_nodes),
            )
        )
    return summaries


def list_runs(
    session: Session,
    *,
    owner_id: int | None,
    project_id: int | None = None,
    workflow_uid: uuid.UUID | None = None,
    status: RunStatus | None = None,
    offset: int = 0,
    limit: int = 20,
) -> PaginatedWorkflowRuns:
    """Return workflow run summaries for the requested owner and project."""
    runs, total = run_crud.get_page(
        session,
        owner_id=owner_id,
        project_id=project_id,
        workflow_uid=workflow_uid,
        status=status,
        offset=offset,
        limit=limit,
    )
    return PaginatedWorkflowRuns(
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + limit < total,
        data=summary_runs(session, runs),
    )


def run_statistics(session: Session, *, owner_id: int | None, project_id: int | None = None) -> WorkflowRunStatistics:
    """Aggregate workflow-run states."""
    counts = run_crud.count_by_status(session, owner_id=owner_id, project_id=project_id)
    return WorkflowRunStatistics(
        total=sum(counts.values()),
        pending=counts.get(RunStatus.PENDING, 0),
        running=counts.get(RunStatus.RUNNING, 0),
        succeeded=counts.get(RunStatus.SUCCEEDED, 0),
        failed=counts.get(RunStatus.FAILED, 0),
        cancelled=counts.get(RunStatus.CANCELLED, 0),
    )


def cleanup_package_archive(archive_path: Path) -> None:
    """Delete a temporary workflow package ZIP archive after streaming completes."""
    with contextlib.suppress(OSError):
        archive_path.unlink(missing_ok=True)


def ensure_project_workflow_package_ready(
    session: Session,
    *,
    project_id: int,
    workflow_uid: uuid.UUID,
    owner_id: int | None,
) -> None:
    """Validate that at least one current-generation run exists to package."""
    current_runs = run_crud.list_for_workflow(
        session, project_id=project_id, workflow_uid=workflow_uid, owner_id=owner_id
    )
    if not current_runs:
        raise WorkflowRunNotFoundError(_NO_RUN)


def package_project_workflow_runs(
    session: Session,
    *,
    project_id: int,
    workflow_uid: uuid.UUID,
    owner_id: int | None,
) -> Path:
    """Build a temporary zip file containing only current-generation outputs."""
    current_runs = run_crud.list_for_workflow(
        session, project_id=project_id, workflow_uid=workflow_uid, owner_id=owner_id
    )
    if not current_runs:
        raise WorkflowRunNotFoundError(_NO_RUN)

    sample_uids = [run.sample_uid for run in current_runs if run.sample_uid is not None]
    sample_names = {sample.uid: sample.sample_name for sample in sample_crud.get_by_uids(session, sample_uids)}

    with tempfile.NamedTemporaryFile(prefix='bioflow_runs_', suffix='.zip', delete=False) as tmp_file:
        archive_path = Path(tmp_file.name)

    try:
        with zipfile.ZipFile(archive_path, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
            for run in current_runs:
                run_dir = Path(run.base_dir)
                if not run_dir.exists():
                    continue
                root_name = (
                    f'{to_safe_path_segment(sample_names[run.sample_uid])}-{run.sample_uid}'
                    if run.sample_uid
                    else 'project'
                )
                for directory, subdirectories, filenames in run_dir.walk():
                    subdirectories[:] = [name for name in subdirectories if name != '.venv']
                    for filename in filenames:
                        file_path = directory / filename
                        if file_path.is_file():
                            archive.write(file_path, arcname=Path(root_name) / file_path.relative_to(run_dir))
    except BaseException:
        cleanup_package_archive(archive_path)
        raise

    return archive_path
