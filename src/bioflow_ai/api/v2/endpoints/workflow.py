"""Version 2 workflow execution, status, output, and monitoring endpoints."""

import asyncio
import uuid
from collections.abc import AsyncGenerator
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import orjson
from anyio import Path as AsyncPath
from fastapi import APIRouter, HTTPException, Query
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, Response, StreamingResponse
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.orm import Session, defer
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.status import (
    HTTP_202_ACCEPTED,
    HTTP_204_NO_CONTENT,
    HTTP_400_BAD_REQUEST,
    HTTP_403_FORBIDDEN,
    HTTP_404_NOT_FOUND,
    HTTP_409_CONFLICT,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_500_INTERNAL_SERVER_ERROR,
)

from bioflow_ai.core.auth import MemberDep
from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import project_workflow as project_workflow_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.infrastructure.database import SessionDep, engine
from bioflow_ai.infrastructure.redis.client import monitor_redis_client
from bioflow_ai.infrastructure.workflow_events import WorkflowChanges
from bioflow_ai.models.project import Project
from bioflow_ai.models.user import User
from bioflow_ai.models.workflow import NodeRun, ProjectWorkflow, WorkflowRun
from bioflow_ai.schemas.project_workflow import WorkflowRunCancelResult, WorkflowRunResult
from bioflow_ai.schemas.user import CurrentUser
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.schemas.workflow_config import ExecutionScope, ToolOutput
from bioflow_ai.schemas.workflow_run import (
    TERMINAL_NODE_STATUSES,
    FilePreviewMetaRequest,
    FilePreviewRegionRequest,
    FileTablePreviewMetaRequest,
    FileTablePreviewProfileRequest,
    FileTablePreviewQueryRequest,
    FileVcfPreviewDetailRequest,
    FileVcfPreviewMetaRequest,
    FileVcfPreviewQueryRequest,
    MonitorPatch,
    MonitorPublic,
    NodeRunPublic,
    NodeRunRecord,
    NodeRunStatus,
    OutputFileNode,
    PaginatedNodeRuns,
    PaginatedWorkflowRuns,
    ProjectWorkflowRunRequest,
    RunStatus,
    TaskTimeline,
    WorkflowRunPatch,
    WorkflowRunPublic,
    WorkflowRunStatistics,
)
from bioflow_ai.services.file_preview.annotation import (
    ANNOTATION_KINDS,
    AnnotationPreviewError,
    annotation_metadata,
    annotation_region,
)
from bioflow_ai.services.file_preview.browser import build_file_tree, maybe_not_modified, serve_file
from bioflow_ai.services.file_preview.service import run_preview
from bioflow_ai.services.file_preview.signal import (
    TEXT_SIGNAL_KINDS,
    SignalPreviewError,
    signal_metadata,
    signal_region,
)
from bioflow_ai.services.file_preview.table import (
    TablePreviewError,
    profile_column,
    query_table,
    table_file_kind,
    table_metadata,
)
from bioflow_ai.services.file_preview.vcf import (
    VcfPreviewError,
    query_vcf,
    vcf_file_kind,
    vcf_metadata,
    vcf_record_detail,
)
from bioflow_ai.services.file_preview.worker import MAX_BED_BYTES, PreviewError, file_kind
from bioflow_ai.services.workflow import runs
from bioflow_ai.services.workflow.compiler import WorkflowCompileError
from bioflow_ai.services.workflow.runs import file_still_written
from bioflow_ai.services.workflow.runtime import node_log_path
from bioflow_ai.utils.file.log_reader import (
    DEFAULT_LOG_TAIL_BYTES,
    MAX_LOG_CHUNK_BYTES,
    MAX_LOG_TAIL_BYTES,
    read_log_delta,
    read_log_tail,
)
from bioflow_ai.utils.file.paths import to_safe_path_segment
from bioflow_ai.utils.system import utc_now

if TYPE_CHECKING:
    from bioflow_ai.models.resource import Sample
    from bioflow_ai.services.workflow.events import WorkflowEvents


project_router = APIRouter()
run_router = APIRouter()
node_router = APIRouter()


def _is_admin(user: CurrentUser) -> bool:
    return user.role == UserRole.ADMIN


def _owner_filter(user: CurrentUser) -> int | None:
    """Return the owner ID to filter listings by; admins see every owner."""
    return None if _is_admin(user) else user.id


def _owned_run(session: Session, run_uid: uuid.UUID, user: CurrentUser, *, defer_graph: bool = False) -> WorkflowRun:
    run = run_crud.get(session, run_uid, defer_graph=defer_graph)
    if run is not None and run.project_id is not None:
        _owned_project(session, run.project_id, user)
        return run
    if run is None or (run.owner_id != user.id and not _is_admin(user)):
        raise HTTPException(HTTP_404_NOT_FOUND, 'Workflow run not found')
    return run


def _owned_node(session: Session, node_uid: uuid.UUID, user: CurrentUser) -> NodeRun:
    node = node_run_crud.get(session, node_uid)
    if node is None:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Workflow node run not found')
    _owned_run(session, node.run_uid, user)
    return node


def _owned_project(session: Session, project_id: int, user: CurrentUser) -> Project:
    project = session.get(Project, project_id)
    if project is None or (project.owner_id != user.id and not _is_admin(user)):
        raise HTTPException(HTTP_404_NOT_FOUND, 'Project not found')
    return project


def _project_workflow(session: Session, project_id: int, workflow_uid: uuid.UUID) -> ProjectWorkflow:
    project_workflow = project_workflow_crud.get(session, project_id, workflow_uid)
    if project_workflow is None:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Workflow not found in this project')
    return project_workflow


@project_router.post('/{project_id}/workflows/{workflow_uid}/run')
def run_project_workflow(
    project_id: int,
    workflow_uid: uuid.UUID,
    body: ProjectWorkflowRunRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> WorkflowRunResult:
    """Create or rerun the current generation for a project workflow."""
    project = _owned_project(session, project_id, current_user)
    workflow = _project_workflow(session, project_id, workflow_uid)

    if workflow.execution_scope == ExecutionScope.PROJECT_LEVEL:
        if body.sample_uids:
            raise HTTPException(HTTP_400_BAD_REQUEST, 'Project-level workflows do not accept sample_uids')
        selected_samples: list[Sample | None] = [None]
    else:
        if not body.sample_uids:
            raise HTTPException(HTTP_400_BAD_REQUEST, 'Sample-level workflows require sample_uids')
        selected_samples = list(sample_crud.get_by_uids(session, body.sample_uids, project_id=project_id))
        if len(selected_samples) != len(body.sample_uids):
            raise HTTPException(HTTP_404_NOT_FOUND, 'Some samples were not found in this project')

    try:
        return runs.create_project_runs(
            session,
            project_id=project_id,
            project_name=project.name,
            workflow=workflow,
            samples=selected_samples,
            current_user=current_user,
            run_name_prefix=body.run_name_prefix,
        )
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error
    except runs.WorkflowRunConflictError as error:
        raise HTTPException(HTTP_409_CONFLICT, str(error)) from error
    except WorkflowCompileError as error:
        raise HTTPException(HTTP_400_BAD_REQUEST, str(error)) from error


@project_router.delete('/{project_id}/workflows/{workflow_uid}/runs', status_code=HTTP_204_NO_CONTENT)
def reset_project_workflow_runs(
    project_id: int,
    workflow_uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> Response:
    """Reset run history for an imported workflow in an owned project."""
    _owned_project(session, project_id, current_user)
    try:
        runs.reset_project_workflow_runs(session, project_id, workflow_uid)
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error
    except runs.WorkflowRunConflictError as error:
        raise HTTPException(HTTP_409_CONFLICT, str(error)) from error
    except OSError as error:
        logger.exception('Could not delete results for project {} workflow {}', project_id, workflow_uid)
        raise HTTPException(HTTP_500_INTERNAL_SERVER_ERROR, 'Could not delete local workflow results') from error
    return Response(status_code=HTTP_204_NO_CONTENT)


@project_router.post('/{project_id}/workflows/{workflow_uid}/cancel', status_code=HTTP_202_ACCEPTED)
def cancel_project_workflow_runs(
    project_id: int,
    workflow_uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> WorkflowRunCancelResult:
    """Cancel all unsettled top-level runs for an imported workflow in an owned project."""
    _owned_project(session, project_id, current_user)
    _project_workflow(session, project_id, workflow_uid)
    try:
        return runs.cancel_project_workflow_runs(session, project_id, workflow_uid)
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error


@project_router.head('/{project_id}/workflows/{workflow_uid}/package', status_code=HTTP_204_NO_CONTENT)
def head_project_workflow_runs_package(
    project_id: int,
    workflow_uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> Response:
    """Validate ownership and run availability before triggering a native ZIP download."""
    _owned_project(session, project_id, current_user)
    _project_workflow(session, project_id, workflow_uid)
    try:
        runs.ensure_project_workflow_package_ready(
            session,
            project_id=project_id,
            workflow_uid=workflow_uid,
            owner_id=None,
        )
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error
    return Response(status_code=HTTP_204_NO_CONTENT)


@project_router.get('/{project_id}/workflows/{workflow_uid}/package')
def package_project_workflow_runs(
    project_id: int,
    workflow_uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> FileResponse:
    """Download only the current generation for each project/sample run."""
    _owned_project(session, project_id, current_user)
    workflow = _project_workflow(session, project_id, workflow_uid)
    try:
        archive_path = runs.package_project_workflow_runs(
            session,
            project_id=project_id,
            workflow_uid=workflow_uid,
            owner_id=None,
        )
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error
    return FileResponse(
        path=archive_path,
        media_type='application/zip',
        headers={'Content-Disposition': f'attachment; filename="{to_safe_path_segment(workflow.name)}_results.zip"'},
        background=BackgroundTask(runs.cleanup_package_archive, archive_path),
    )


@run_router.get('')
def list_all_runs(
    session: SessionDep,
    current_user: MemberDep,
    offset: int = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status: RunStatus | None = None,
) -> PaginatedWorkflowRuns:
    """List workflow runs."""
    owner_id = _owner_filter(current_user)
    return runs.list_runs(session, owner_id=owner_id, status=status, offset=offset, limit=limit)


@run_router.get('/statistics')
def get_run_statistics(session: SessionDep, current_user: MemberDep) -> WorkflowRunStatistics:
    """Get aggregate workflow run states."""
    owner_id = _owner_filter(current_user)
    return runs.run_statistics(session, owner_id=owner_id)


@project_router.get('/{project_id}/runs')
def list_project_runs(
    project_id: int,
    session: SessionDep,
    current_user: MemberDep,
    workflow_uid: uuid.UUID | None = None,
    offset: int = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> PaginatedWorkflowRuns:
    """List current workflow generations for one owned project."""
    _owned_project(session, project_id, current_user)
    return runs.list_runs(
        session,
        owner_id=None,
        project_id=project_id,
        workflow_uid=workflow_uid,
        offset=offset,
        limit=limit,
    )


@project_router.get('/{project_id}/runs/stats')
def get_project_run_statistics(
    project_id: int,
    session: SessionDep,
    current_user: MemberDep,
) -> WorkflowRunStatistics:
    """Get aggregate workflow run states for an owned project."""
    _owned_project(session, project_id, current_user)
    return runs.run_statistics(session, owner_id=None, project_id=project_id)


def _read_monitor_patch(changes: WorkflowChanges, user_id: int, owner: int | None) -> MonitorPatch | None:
    """Recheck authorization before projecting data onto a long-lived connection."""
    with Session(engine) as session:
        role = session.scalar(select(User.role).where(User.id == user_id, User.is_active.is_(True)))
        if (
            role is None
            or role < UserRole.MEMBER
            or (owner is None and role != UserRole.ADMIN)
            or owner not in (None, user_id)
        ):
            return None
        statement = select(WorkflowRun).options(defer(WorkflowRun.workflow)).where(WorkflowRun.uid.in_(changes.runs))
        if owner is not None:
            statement = statement.where(WorkflowRun.owner_id == owner)
        visible = list(session.scalars(statement))
        if len(visible) != len(changes.runs):
            return None
        changed = [uid for nodes in changes.nodes.values() for uid in nodes]
        tasks = (
            node_run_crud.list_timeline(
                session, owner_id=owner, since=utc_now() - timedelta(days=7), node_uids=changed, limit=len(changed)
            )
            if changed
            else []
        )
        return MonitorPatch(
            statistics=runs.run_statistics(session, owner_id=owner) if changes.status_changes else None,
            changed=changed,
            tasks=tasks,
            runs=runs.summary_runs(session, [run for run in visible if run.parent_node_uid is None]),
        )


async def _stream_invalidations(
    request: Request,
    owner: int | None,
    run_uid: uuid.UUID | None,
    *,
    node_uid: uuid.UUID | None = None,
    subscriber: int | None = None,
) -> AsyncGenerator[str]:
    gateway: WorkflowEvents = request.app.state.workflow_events
    deadline = asyncio.get_running_loop().time() + 300
    async for refresh in gateway.watch(owner=owner, run=run_uid, node=node_uid):
        if await request.is_disconnected() or asyncio.get_running_loop().time() >= deadline:
            return
        if subscriber is not None and isinstance(refresh, WorkflowChanges):
            patch = await run_in_threadpool(_read_monitor_patch, refresh, subscriber, owner)
            if patch is None:
                return
            yield f'event: monitor_patch\ndata: {patch.model_dump_json()}\n\n'
        else:
            yield 'event: refresh\ndata: {}\n\n' if refresh else ': keepalive\n\n'


@run_router.get('/events')
def stream_workflow_changes(
    request: Request,
    session: SessionDep,
    current_user: MemberDep,
    run_uid: uuid.UUID | None = None,
    node_uid: uuid.UUID | None = None,
    *,
    patches: bool = False,
) -> StreamingResponse:
    """Stream monitor deltas or invalidate an authorized task when it changes."""
    if run_uid is not None:
        _owned_run(session, run_uid, current_user, defer_graph=True)
    if node_uid is not None and (run_uid is None or node_run_crud.get_run_uid(session, node_uid) != run_uid):
        raise HTTPException(HTTP_404_NOT_FOUND, 'Workflow node run not found')
    owner = _owner_filter(current_user)
    subscriber = current_user.id if patches and run_uid is None else None
    session.close()
    return StreamingResponse(
        _stream_invalidations(request, owner, run_uid, node_uid=node_uid, subscriber=subscriber),
        media_type='text/event-stream',
        headers=_SSE_STREAM_HEADERS,
    )


@run_router.get('/{uid}/node-runs')
def list_run_node_runs(
    uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> list[NodeRunRecord]:
    """List current-generation node executions for one workflow run."""
    return runs.list_node_runs_for_run(session, _owned_run(session, uid, current_user, defer_graph=True))


@run_router.get('/{uid}/foreach/{node_uid}/items')
def list_foreach_items(
    uid: uuid.UUID,
    node_uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
    status: RunStatus | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict:
    """Page through one parent's child runs without embedding their graphs."""
    parent = _owned_run(session, uid, current_user)
    node = session.get(NodeRun, node_uid)
    if node is None or node.run_uid != parent.uid or node.node_type != 'foreach':
        raise HTTPException(HTTP_404_NOT_FOUND, 'ForEach node not found')
    query = select(WorkflowRun).where(WorkflowRun.parent_node_uid == node_uid)
    if status is not None:
        query = query.where(WorkflowRun.status == status)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    children = session.scalars(query.order_by(WorkflowRun.item_index).offset(offset).limit(limit)).all()
    return {
        'total': total,
        'offset': offset,
        'limit': limit,
        'has_more': offset + limit < total,
        'data': [
            {
                'key': child.item_key,
                'name': child.item_name,
                'run_uid': str(child.uid),
                'status': child.status.value,
                'started': child.start_time is not None,
                'settled': child.settled,
            }
            for child in children
        ],
    }


@run_router.get('/{uid}')
def get_run(uid: uuid.UUID, session: SessionDep, current_user: MemberDep) -> WorkflowRunPublic:
    """Get the current generation and its injected graph state."""
    return runs.to_public(session, _owned_run(session, uid, current_user))


@run_router.post('/{uid}/cancel', status_code=HTTP_202_ACCEPTED)
def cancel_run(uid: uuid.UUID, session: SessionDep, current_user: MemberDep) -> WorkflowRunPublic:
    """Cancel an unsettled top-level workflow run."""
    _owned_run(session, uid, current_user)
    try:
        run = runs.cancel_workflow_run(session, uid)
    except runs.WorkflowRunNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, str(error)) from error
    except runs.WorkflowRunCancelNotAllowedError as error:
        raise HTTPException(HTTP_400_BAD_REQUEST, str(error)) from error
    except runs.WorkflowRunConflictError as error:
        raise HTTPException(HTTP_409_CONFLICT, str(error)) from error
    return runs.to_public(session, run)


_SSE_KEEPALIVE_INTERVAL_TICKS = 15
_SSE_STREAM_HEADERS = {'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'}


def _can_stream(session: Session, run: WorkflowRun, owner_id: int, *, is_admin: bool) -> bool:
    if is_admin:
        return True
    if run.project_id is None:
        return run.owner_id == owner_id
    project = session.get(Project, run.project_id)
    return project is not None and project.owner_id == owner_id


def _read_run_patch(uid: uuid.UUID, owner_id: int, *, is_admin: bool) -> WorkflowRunPatch | None:
    with Session(engine) as poll_session:
        run = run_crud.get(poll_session, uid)
        if run is None or not _can_stream(poll_session, run, owner_id, is_admin=is_admin):
            return None
        return runs.to_patch_state(poll_session, run)


async def _stream_run_deltas(
    uid: uuid.UUID,
    owner_id: int,
    *,
    is_admin: bool,
    request: Request,
) -> AsyncGenerator[str]:
    last_generation: int | None = None
    last_summary: tuple[Any, ...] | None = None
    last_node_runs: dict[str, dict[str, Any]] = {}
    last_subgraphs: dict[str, Any] = {}
    last_preview_data: dict[str, dict[str, str | int]] = {}
    gateway: WorkflowEvents = request.app.state.workflow_events
    async for refresh in gateway.watch(run=uid):
        if await request.is_disconnected():
            return
        if not refresh:
            yield ': keepalive\n\n'
            continue
        patch = await run_in_threadpool(_read_run_patch, uid, owner_id, is_admin=is_admin)
        if patch is None:
            return

        if last_generation is not None and patch.generation != last_generation:
            yield f'event: generation_changed\ndata: {orjson.dumps({"generation": patch.generation}).decode()}\n\n'
            return

        summary = (
            patch.status,
            patch.settled,
            patch.cancel_requested,
            patch.start_time,
            patch.end_time,
            patch.node_statistics,
            patch.reused_duration_seconds,
        )
        if last_generation is None:
            changed_nodes = patch.node_runs
            changed_previews = patch.preview_data
        else:
            changed_nodes = {k: v for k, v in patch.node_runs.items() if last_node_runs.get(k) != v}
            changed_previews = {k: v for k, v in patch.preview_data.items() if last_preview_data.get(k) != v}

        changed_subgraphs = {k: v for k, v in patch.subgraph_states.items() if last_subgraphs.get(k) != v}
        if last_generation is None or summary != last_summary or changed_nodes or changed_previews or changed_subgraphs:
            delta = (
                patch
                if last_generation is None
                else patch.model_copy(
                    update={
                        'node_runs': changed_nodes,
                        'preview_data': changed_previews,
                        'subgraph_states': changed_subgraphs,
                    }
                )
            )
            last_generation = patch.generation
            last_summary = summary
            last_subgraphs = patch.subgraph_states
            last_node_runs = patch.node_runs
            last_preview_data = patch.preview_data
            yield f'event: run_patch\ndata: {delta.model_dump_json()}\n\n'
        else:
            yield ': keepalive\n\n'

        if patch.settled:
            return


@run_router.get('/{uid}/stream')
def stream_run(
    uid: uuid.UUID,
    request: Request,
    session: SessionDep,
    current_user: MemberDep,
) -> StreamingResponse:
    """Stream delta run updates until all branches converge and settled=true."""
    _owned_run(session, uid, current_user)
    owner_id = current_user.id
    is_admin = _is_admin(current_user)
    session.close()
    return StreamingResponse(
        _stream_run_deltas(uid, owner_id, is_admin=is_admin, request=request),
        media_type='text/event-stream',
        headers=_SSE_STREAM_HEADERS,
    )


@run_router.get('/{uid}/files')
async def get_run_files(
    uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
) -> list[OutputFileNode]:
    """List current-generation output files."""
    run = _owned_run(session, uid, current_user)
    base = AsyncPath(run.base_dir)
    if not await base.exists():
        return []
    return await build_file_tree(base, base)


async def _run_output_file(run: WorkflowRun, path: str) -> AsyncPath:
    """Resolve one output path inside its run, including symlink targets."""
    base = await AsyncPath(run.base_dir).resolve()
    full_path = await (base / path).resolve()
    if not full_path.is_relative_to(base):
        raise HTTPException(HTTP_403_FORBIDDEN, 'Access denied')
    if not await full_path.is_file():
        raise HTTPException(HTTP_404_NOT_FOUND, 'File not found')
    return full_path


@run_router.get('/{uid}/files/view/{generation}/{path:path}')
async def view_run_file(
    uid: uuid.UUID,
    generation: int,
    path: str,
    request: Request,
    session: SessionDep,
    current_user: MemberDep,
) -> Response:
    """Serve an owned output at a stable URL so HTML-relative assets resolve."""
    run = _owned_run(session, uid, current_user)
    if generation != run.generation:
        raise HTTPException(HTTP_409_CONFLICT, 'Run was restarted. Refresh its file tree.')
    full_path = await _run_output_file(run, path)
    response = await serve_file(full_path, inline=True)
    response.headers['Cache-Control'] = 'private, no-cache'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    suffix = full_path.suffix.lower()
    if suffix in {'.html', '.htm'}:
        response.headers['Content-Security-Policy'] = 'sandbox allow-scripts allow-same-origin'
    elif suffix == '.svg':
        response.headers['Content-Security-Policy'] = 'sandbox'
    return maybe_not_modified(request, response)


async def _preview_file(
    run: WorkflowRun,
    path: str,
    generation: int,
    session: Session,
) -> tuple[AsyncPath, AsyncPath, str]:
    """Apply run ownership's current-generation and path restrictions before parsing."""
    if generation != run.generation:
        raise HTTPException(HTTP_409_CONFLICT, 'Run was restarted. Refresh its file tree.')
    base = await AsyncPath(run.base_dir).resolve()
    full_path = await _run_output_file(run, path)
    try:
        kind = file_kind(Path(str(full_path)))
    except PreviewError:
        kind = 'unsupported'
    nodes = session.execute(select(NodeRun).where(NodeRun.run_uid == run.uid)).scalars()
    matching = [
        node for node in nodes if node.base_dir and full_path.is_relative_to(await AsyncPath(node.base_dir).resolve())
    ]
    if file_still_written(matching):
        raise HTTPException(HTTP_409_CONFLICT, 'This file belongs to a node that has not completed successfully.')
    if not matching and not run.settled:
        raise HTTPException(HTTP_409_CONFLICT, 'This file may still be written. Wait for the run to finish.')
    return base, full_path, kind


@run_router.post('/{uid}/files/preview/meta')
async def get_run_file_preview_meta(
    uid: uuid.UUID,
    body: FilePreviewMetaRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Report bounded, searchable genomic preview metadata."""
    run = _owned_run(session, uid, current_user)
    base, path, kind = await _preview_file(run, body.path, body.generation, session)
    if kind == 'unsupported':
        return {
            'kind': kind,
            'supported': False,
            'reason': 'This file format has no genomic preview.',
            'chromosomes': [],
            'default_chromosome': None,
            'has_more_chromosomes': False,
        }
    if kind == 'bed' and (await path.stat()).st_size > MAX_BED_BYTES:
        return {
            'kind': kind,
            'supported': False,
            'reason': 'BED preview supports files up to 4 MiB.',
            'chromosomes': [],
            'default_chromosome': None,
            'has_more_chromosomes': False,
        }
    if kind in TEXT_SIGNAL_KINDS:
        try:
            return await asyncio.to_thread(signal_metadata, Path(str(path)), kind, body.query)
        except SignalPreviewError as error:
            return {
                'kind': kind,
                'supported': False,
                'reason': str(error),
                'chromosomes': [],
                'default_chromosome': None,
                'has_more_chromosomes': False,
            }
    if kind in ANNOTATION_KINDS:
        try:
            return await asyncio.to_thread(annotation_metadata, Path(str(path)), kind, body.query)
        except AnnotationPreviewError as error:
            return {
                'kind': kind,
                'supported': False,
                'reason': str(error),
                'chromosomes': [],
                'default_chromosome': None,
                'has_more_chromosomes': False,
            }
    try:
        return await run_preview(base, path, 'meta', query=body.query)
    except HTTPException as error:
        if error.status_code == HTTP_422_UNPROCESSABLE_CONTENT:
            return {
                'kind': kind,
                'supported': False,
                'reason': error.detail,
                'chromosomes': [],
                'default_chromosome': None,
                'has_more_chromosomes': False,
            }
        raise


@run_router.post('/{uid}/files/preview/region')
async def get_run_file_preview_region(
    uid: uuid.UUID,
    body: FilePreviewRegionRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Read only one capped genomic viewport."""
    run = _owned_run(session, uid, current_user)
    base, path, kind = await _preview_file(run, body.path, body.generation, session)
    if kind == 'unsupported':
        raise HTTPException(415, 'This file format has no genomic preview.')
    if kind == 'bed' and (await path.stat()).st_size > MAX_BED_BYTES:
        raise HTTPException(413, 'BED preview supports files up to 4 MiB.')
    if body.end <= body.start:
        raise HTTPException(422, 'Use a non-empty, 0-based half-open interval.')
    max_span = 10_000_000 if kind in {'bigwig', 'bedgraph', 'wig', 'hic', 'cool', 'mcool'} else 1_000_000
    if body.end - body.start > max_span:
        raise HTTPException(413, f'This track allows a region of at most {max_span:,} bases.')
    if kind in {'hic', 'cool', 'mcool'}:
        if (body.start2 is None) != (body.end2 is None):
            raise HTTPException(422, 'Both coordinates of the second locus are required.')
        if body.start2 and body.end2 and (body.end2 <= body.start2 or body.end2 - body.start2 > max_span):
            raise HTTPException(413, 'The second locus must span 1 base to 10 Mb.')
    if kind in TEXT_SIGNAL_KINDS:
        try:
            return await asyncio.to_thread(
                signal_region,
                Path(str(path)),
                kind,
                body.chrom,
                body.start,
                body.end,
                body.bins,
            )
        except SignalPreviewError as error:
            raise HTTPException(422, str(error)) from error
    if kind in ANNOTATION_KINDS:
        try:
            return await asyncio.to_thread(
                annotation_region,
                Path(str(path)),
                kind,
                body.chrom,
                body.start,
                body.end,
            )
        except AnnotationPreviewError as error:
            raise HTTPException(422, str(error)) from error
    return await run_preview(
        base,
        path,
        'region',
        chrom=body.chrom,
        start=body.start,
        end=body.end,
        bins=body.bins,
        chrom2=body.chrom2,
        start2=body.start2,
        end2=body.end2,
        resolution=body.resolution,
    )


def _require_table_file(path: AsyncPath) -> None:
    """Reject non-tabular extensions before loading the file."""
    try:
        table_file_kind(Path(str(path)))
    except TablePreviewError as error:
        raise HTTPException(415, str(error)) from error


@run_router.post('/{uid}/files/preview/table/meta')
async def get_run_table_preview_meta(
    uid: uuid.UUID,
    body: FileTablePreviewMetaRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Return CSV/TSV schema metadata inferred by Polars."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_table_file(path)
    try:
        return await asyncio.to_thread(table_metadata, Path(str(path)))
    except TablePreviewError as error:
        raise HTTPException(422, str(error)) from error


@run_router.post('/{uid}/files/preview/table/query')
async def query_run_table_preview(
    uid: uuid.UUID,
    body: FileTablePreviewQueryRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Return one projected page after server-side filtering and sorting."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_table_file(path)
    try:
        return await asyncio.to_thread(
            query_table,
            Path(str(path)),
            offset=body.offset,
            limit=body.limit,
            columns=body.columns,
            sort=body.sort.model_dump() if body.sort else None,
            filters=[item.model_dump() for item in body.filters],
        )
    except TablePreviewError as error:
        raise HTTPException(422, str(error)) from error


@run_router.post('/{uid}/files/preview/table/profile')
async def profile_run_table_column(
    uid: uuid.UUID,
    body: FileTablePreviewProfileRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Compute an on-demand summary of one CSV/TSV column."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_table_file(path)
    try:
        return await asyncio.to_thread(
            profile_column,
            Path(str(path)),
            column=body.column,
            filters=[item.model_dump() for item in body.filters],
        )
    except TablePreviewError as error:
        raise HTTPException(422, str(error)) from error


def _require_vcf_file(path: AsyncPath) -> None:
    """Reject files without a VCF or compressed-VCF extension."""
    try:
        vcf_file_kind(Path(str(path)))
    except VcfPreviewError as error:
        raise HTTPException(415, str(error)) from error


@run_router.post('/{uid}/files/preview/vcf/meta')
async def get_run_vcf_preview_meta(
    uid: uuid.UUID,
    body: FileVcfPreviewMetaRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Return VCF header, variant summaries, and contig density data."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_vcf_file(path)
    try:
        return await asyncio.to_thread(vcf_metadata, Path(str(path)))
    except VcfPreviewError as error:
        raise HTTPException(422, str(error)) from error


@run_router.post('/{uid}/files/preview/vcf/query')
async def query_run_vcf_preview(
    uid: uuid.UUID,
    body: FileVcfPreviewQueryRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Return one filtered page of VCF records."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_vcf_file(path)
    try:
        return await asyncio.to_thread(
            query_vcf,
            Path(str(path)),
            offset=body.offset,
            limit=body.limit,
            contig=body.contig,
            variant_type=body.variant_type,
            filter_status=body.filter_status,
            search=body.search,
            min_qual=body.min_qual,
        )
    except VcfPreviewError as error:
        raise HTTPException(422, str(error)) from error


@run_router.post('/{uid}/files/preview/vcf/detail')
async def get_run_vcf_preview_detail(
    uid: uuid.UUID,
    body: FileVcfPreviewDetailRequest,
    session: SessionDep,
    current_user: MemberDep,
) -> dict:
    """Return INFO and sample FORMAT values for one VCF record."""
    run = _owned_run(session, uid, current_user)
    _, path, _ = await _preview_file(run, body.path, body.generation, session)
    _require_vcf_file(path)
    try:
        return await asyncio.to_thread(vcf_record_detail, Path(str(path)), body.record_index)
    except VcfPreviewError as error:
        raise HTTPException(422, str(error)) from error


@node_router.get('')
def list_node_runs(
    session: SessionDep,
    current_user: MemberDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status: NodeRunStatus | None = None,
) -> PaginatedNodeRuns:
    """List current-generation node executions for the task center."""
    owner_id = _owner_filter(current_user)
    return runs.list_node_runs(session, owner_id=owner_id, status=status, offset=offset, limit=limit)


@node_router.get('/timeline')
def get_task_timeline(
    session: SessionDep,
    current_user: MemberDep,
    minutes: Annotated[int, Query(ge=1, le=60 * 24 * 7)] = 1440,
    limit: Annotated[int, Query(ge=1, le=1000)] = 1000,
    *,
    include_active: bool = False,
) -> TaskTimeline:
    """List timeline tasks overlapping a minute-resolution window."""
    return runs.task_timeline(
        session, owner_id=_owner_filter(current_user), minutes=minutes, limit=limit, include_active=include_active
    )


@node_router.get('/recent/{hours}')
def list_recent_node_runs(
    hours: Annotated[int, PathParam(ge=1, le=24 * 7)],
    session: SessionDep,
    current_user: MemberDep,
    limit: Annotated[int, Query(ge=1, le=1000)] = 1000,
) -> list[NodeRunRecord]:
    """List recent current-generation node executions for the task timeline."""
    owner_id = _owner_filter(current_user)
    return runs.recent_node_runs(session, owner_id=owner_id, hours=hours, limit=limit)


@node_router.get('/{uid}')
def get_node_run(uid: uuid.UUID, session: SessionDep, current_user: MemberDep) -> NodeRunPublic:
    """Get one current-generation node run."""
    return runs.to_node_public(session, _owned_node(session, uid, current_user))


@node_router.get('/{uid}/result')
def get_node_result(uid: uuid.UUID, session: SessionDep, current_user: MemberDep) -> ToolOutput:
    """Get a completed node output from PostgreSQL."""
    node = _owned_node(session, uid, current_user)
    if node.tool_output is None:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Node has no output')
    return node.tool_output


@node_router.get('/{uid}/monitor')
async def get_node_monitor(
    uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
    max_points: Annotated[int, Query(ge=1, le=1000)] = 300,
) -> list[MonitorPublic]:
    """Read transient resource samples; Redis is not used for DAG correctness."""
    _owned_node(session, uid, current_user)
    raw_list = await monitor_redis_client.lrange(f'node-monitor-{uid}', 0, -1)
    records = [MonitorPublic.model_validate(orjson.loads(record)) for record in raw_list]
    if len(records) > max_points:
        records = records[:: max(1, len(records) // max_points)]
    return records


@node_router.get('/{uid}/log', response_model=None)
def get_node_log(
    uid: uuid.UUID,
    session: SessionDep,
    current_user: MemberDep,
    offset: Annotated[int | None, Query(ge=0)] = None,
    tail_bytes: Annotated[int, Query(ge=1024, le=MAX_LOG_TAIL_BYTES)] = DEFAULT_LOG_TAIL_BYTES,
    *,
    download: bool = False,
) -> dict[str, str | int | bool] | FileResponse:
    """Read a tail-truncated or incremental node log, or download the raw log file."""
    node = _owned_node(session, uid, current_user)
    path = node_log_path(node)
    if download:
        if path is None or not path.is_file():
            raise HTTPException(HTTP_404_NOT_FOUND, 'Node log not found')
        return FileResponse(
            path,
            media_type='text/plain; charset=utf-8',
            filename=f'{to_safe_path_segment(node.name or str(node.uid))}.log',
        )
    if path is None or not path.is_file():
        return {'content': '', 'offset': 0, 'start_offset': 0, 'total_bytes': 0, 'truncated': False}
    log_slice = (
        read_log_delta(path, offset=offset) if offset is not None else read_log_tail(path, tail_bytes=tail_bytes)
    )
    return {
        'content': log_slice.content,
        'offset': log_slice.offset,
        'start_offset': log_slice.start_offset,
        'total_bytes': log_slice.total_bytes,
        'truncated': log_slice.truncated,
    }


def _read_node_log_tick(
    uid: uuid.UUID,
    owner_id: int,
    *,
    is_admin: bool,
    offset: int,
) -> tuple[NodeRunStatus, str, int, bool] | None:
    with Session(engine) as poll_session:
        node = node_run_crud.get(poll_session, uid)
        if node is None:
            return None
        run = run_crud.get(poll_session, node.run_uid)
        if run is None or not _can_stream(poll_session, run, owner_id, is_admin=is_admin):
            return None
        status = node.status
        path = node_log_path(node)

    if path is not None and path.is_file():
        log_slice = read_log_delta(path, offset=offset, max_bytes=MAX_LOG_CHUNK_BYTES)
        return status, log_slice.content, log_slice.offset, log_slice.offset < log_slice.total_bytes
    return status, '', offset, False


async def _stream_node_log(
    uid: uuid.UUID,
    owner_id: int,
    *,
    is_admin: bool,
    request: Request,
    offset: int,
) -> AsyncGenerator[str]:
    idle_ticks = 0
    while not await request.is_disconnected():
        tick = await run_in_threadpool(_read_node_log_tick, uid, owner_id, is_admin=is_admin, offset=offset)
        if tick is None:
            return
        status, content, offset, has_more = tick
        if content:
            idle_ticks = 0
            yield f'data: {orjson.dumps({"content": content, "offset": offset}).decode()}\n\n'
        elif status not in TERMINAL_NODE_STATUSES:
            idle_ticks += 1
            if idle_ticks >= _SSE_KEEPALIVE_INTERVAL_TICKS:
                idle_ticks = 0
                yield ': keepalive\n\n'
        if has_more:
            continue
        if status in TERMINAL_NODE_STATUSES:
            return
        await asyncio.sleep(2)


@node_router.get('/{uid}/log/stream')
def stream_node_log(
    uid: uuid.UUID,
    request: Request,
    session: SessionDep,
    current_user: MemberDep,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    """Stream log additions until the node reaches a terminal state."""
    _owned_node(session, uid, current_user)
    owner_id = current_user.id
    is_admin = _is_admin(current_user)
    session.close()
    return StreamingResponse(
        _stream_node_log(uid, owner_id, is_admin=is_admin, request=request, offset=offset),
        media_type='text/event-stream',
        headers=_SSE_STREAM_HEADERS,
    )
