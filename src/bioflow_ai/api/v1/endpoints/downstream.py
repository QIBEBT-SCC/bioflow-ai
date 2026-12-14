"""REST and SSE endpoints for downstream analysis workflows under a project."""

# ruff: noqa: D103

import uuid
from typing import Annotated, Any, Literal, NoReturn

from fastapi import APIRouter, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from bioflow_ai.core.auth import UserDep
from bioflow_ai.infrastructure.database import SessionDep
from bioflow_ai.infrastructure.redis.client import RedisDep
from bioflow_ai.schemas.downstream import (
    AvailableInputsResponse,
    DownstreamEnvSyncResponse,
    DownstreamExecuteRequest,
    DownstreamLayoutPatch,
    DownstreamNodeLogResponse,
    DownstreamNodePatch,
    DownstreamNodePatchResponse,
    DownstreamNodePosition,
    DownstreamOutputsListResponse,
    DownstreamRunDetail,
    DownstreamRunPublic,
    DownstreamTableProfileRequest,
    DownstreamTableQueryRequest,
    DownstreamWorkflowCreate,
    DownstreamWorkflowDetail,
    DownstreamWorkflowReplace,
    DownstreamWorkflowSummary,
    ParseSignatureRequest,
    ParseSignatureResponse,
)
from bioflow_ai.services.downstream import events as downstream_events
from bioflow_ai.services.downstream import export as downstream_export
from bioflow_ai.services.downstream import workflow as downstream_service
from bioflow_ai.services.downstream import workspace as downstream_workspace
from bioflow_ai.services.file_preview.browser import maybe_not_modified, serve_file
from bioflow_ai.utils.file.log_reader import DEFAULT_LOG_TAIL_BYTES, MAX_LOG_TAIL_BYTES
from bioflow_ai.utils.file.paths import to_safe_path_segment

router = APIRouter()


def _raise_service_error(error: downstream_service.DownstreamServiceError) -> NoReturn:
    raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.get('')
def list_downstream_workflows(
    project_id: int,
    session: SessionDep,
    current_user: UserDep,
) -> list[DownstreamWorkflowSummary]:
    del current_user
    return downstream_service.list_workflows(session, project_id)


@router.post('', status_code=status.HTTP_201_CREATED)
def create_downstream_workflow(
    project_id: int,
    data: DownstreamWorkflowCreate,
    response: Response,
    session: SessionDep,
    current_user: UserDep,
) -> DownstreamWorkflowDetail:
    try:
        detail = downstream_service.create_workflow(session, project_id, current_user.id, data)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    response.headers['ETag'] = f'"{detail.revision}"'
    return detail


@router.post('/parse-signature')
def parse_downstream_signature(
    project_id: int,
    data: ParseSignatureRequest,
    current_user: UserDep,
) -> ParseSignatureResponse:
    del project_id, current_user
    return downstream_service.parse_signature_stateless(data.node_type, data.code)


@router.get('/available-inputs')
def get_downstream_available_inputs(
    project_id: int,
    session: SessionDep,
    current_user: UserDep,
) -> AvailableInputsResponse:
    del current_user
    return downstream_workspace.list_available_inputs(session, project_id)


@router.get('/{wf_uid}')
def get_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    response: Response,
    session: SessionDep,
    current_user: UserDep,
) -> DownstreamWorkflowDetail:
    del current_user
    try:
        detail = downstream_service.get_workflow_detail(session, project_id, wf_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    response.headers['ETag'] = f'"{detail.revision}"'
    return detail


@router.put('/{wf_uid}')
def replace_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    data: DownstreamWorkflowReplace,
    response: Response,
    session: SessionDep,
    current_user: UserDep,
    if_match: Annotated[str | None, Header(alias='If-Match')] = None,
) -> DownstreamWorkflowDetail:
    del current_user
    try:
        detail = downstream_service.replace_workflow(session, project_id, wf_uid, data, if_match=if_match)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    response.headers['ETag'] = f'"{detail.revision}"'
    return detail


@router.delete('/{wf_uid}', status_code=status.HTTP_204_NO_CONTENT)
def delete_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> Response:
    del current_user
    try:
        downstream_service.delete_workflow(session, project_id, wf_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch('/{wf_uid}/nodes/{node_id}')
def patch_downstream_node(
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    data: DownstreamNodePatch,
    response: Response,
    session: SessionDep,
    current_user: UserDep,
    if_match: Annotated[str | None, Header(alias='If-Match')] = None,
) -> DownstreamNodePatchResponse:
    del current_user
    try:
        result = downstream_service.patch_node(session, project_id, wf_uid, node_id, data, if_match=if_match)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    response.headers['ETag'] = f'"{result.revision}"'
    return result


@router.patch('/{wf_uid}/layout')
def patch_downstream_layout(
    project_id: int,
    wf_uid: uuid.UUID,
    data: DownstreamLayoutPatch,
    session: SessionDep,
    current_user: UserDep,
) -> dict[str, DownstreamNodePosition]:
    del current_user
    try:
        return downstream_service.patch_layout(session, project_id, wf_uid, data)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.post('/{wf_uid}/env/sync')
def sync_downstream_env(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    *,
    force: bool = True,
) -> DownstreamEnvSyncResponse:
    del current_user
    try:
        return downstream_service.sync_env(session, project_id, wf_uid, force=force)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.post('/{wf_uid}/execute', status_code=status.HTTP_202_ACCEPTED)
def execute_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    data: DownstreamExecuteRequest,
    session: SessionDep,
    current_user: UserDep,
) -> DownstreamRunPublic:
    try:
        return downstream_service.dispatch_execution(session, project_id, wf_uid, current_user.id, data)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.get('/{wf_uid}/events')
async def stream_downstream_events(
    request: Request,
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    redis: RedisDep,
    current_user: UserDep,
    last_id: str = '$',
) -> StreamingResponse:
    del current_user
    try:
        downstream_service.ensure_workflow_exists(session, project_id, wf_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    session.close()

    header_id = request.headers.get('last-event-id')
    cursor = header_id or last_id

    return StreamingResponse(
        downstream_events.iter_downstream_events(
            redis,
            wf_uid,
            is_disconnected=request.is_disconnected,
            last_id=cursor,
        ),
        media_type='text/event-stream',
        headers={'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no'},
    )


@router.get('/{wf_uid}/runs')
def list_downstream_runs(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[DownstreamRunPublic]:
    del current_user
    try:
        return downstream_service.list_runs(session, project_id, wf_uid, offset=offset, limit=limit)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.get('/{wf_uid}/runs/{run_uid}')
def get_downstream_run(
    project_id: int,
    wf_uid: uuid.UUID,
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> DownstreamRunDetail:
    del current_user
    try:
        return downstream_service.get_run_detail(session, project_id, wf_uid, run_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.get('/{wf_uid}/runs/{run_uid}/nodes/{node_id}/log', response_model=None)
def get_downstream_node_log(
    project_id: int,
    wf_uid: uuid.UUID,
    run_uid: uuid.UUID,
    node_id: str,
    session: SessionDep,
    current_user: UserDep,
    offset: Annotated[int | None, Query(ge=0)] = None,
    tail_bytes: Annotated[int, Query(ge=1024, le=MAX_LOG_TAIL_BYTES)] = DEFAULT_LOG_TAIL_BYTES,
    *,
    download: bool = False,
) -> DownstreamNodeLogResponse | FileResponse:
    del current_user
    try:
        if download:
            _, _, log_path = downstream_service.resolve_node_log_path(session, project_id, wf_uid, run_uid, node_id)
            if not log_path.is_file():
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='Node log not found')
            return FileResponse(
                log_path,
                media_type='text/plain; charset=utf-8',
                filename=f'{to_safe_path_segment(node_id)}.log',
            )
        return downstream_service.read_node_log(
            session, project_id, wf_uid, run_uid, node_id, offset=offset, tail_bytes=tail_bytes
        )
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.get('/{wf_uid}/nodes/{node_id}/table')
def get_downstream_node_table(
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    session: SessionDep,
    current_user: UserDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> dict[str, Any]:
    del current_user
    try:
        return downstream_service.get_node_table_meta_and_page(
            session, project_id, wf_uid, node_id, offset=offset, limit=limit
        )
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.post('/{wf_uid}/nodes/{node_id}/table/query')
def query_downstream_node_table(
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    body: DownstreamTableQueryRequest,
    session: SessionDep,
    current_user: UserDep,
) -> dict[str, Any]:
    del current_user
    try:
        return downstream_service.query_node_table(session, project_id, wf_uid, node_id, body)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.post('/{wf_uid}/nodes/{node_id}/table/profile')
def profile_downstream_node_table(
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    body: DownstreamTableProfileRequest,
    session: SessionDep,
    current_user: UserDep,
) -> dict[str, Any]:
    del current_user
    try:
        return downstream_service.profile_node_table(session, project_id, wf_uid, node_id, body)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)


@router.get('/{wf_uid}/nodes/{node_id}/artifact')
async def get_downstream_node_artifact(
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    request: Request,
    session: SessionDep,
    current_user: UserDep,
    fmt: Annotated[Literal['png', 'svg'], Query(alias='format')] = 'png',
    *,
    download: bool = False,
) -> Response:
    del current_user
    try:
        path, freshness = await run_in_threadpool(
            downstream_service.resolve_node_artifact,
            session,
            project_id,
            wf_uid,
            node_id,
            fmt=fmt,
        )
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    file_response = await serve_file(path, inline=not download)
    file_response.headers['X-Downstream-Freshness'] = freshness
    if not download:
        file_response.headers['Cache-Control'] = 'private, no-cache'
        return maybe_not_modified(request, file_response)
    return file_response


@router.get('/{wf_uid}/outputs')
async def list_downstream_outputs(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> DownstreamOutputsListResponse:
    del current_user
    try:
        items = await downstream_service.list_outputs(session, project_id, wf_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    return DownstreamOutputsListResponse(items=items)


@router.get('/{wf_uid}/outputs/{rel_path:path}')
async def get_downstream_output_file(
    project_id: int,
    wf_uid: uuid.UUID,
    rel_path: str,
    request: Request,
    session: SessionDep,
    current_user: UserDep,
    *,
    download: bool = False,
) -> Response:
    del current_user
    try:
        path = await run_in_threadpool(downstream_service.resolve_output_file, session, project_id, wf_uid, rel_path)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    file_response = await serve_file(path, inline=not download)
    if not download:
        file_response.headers['Cache-Control'] = 'private, no-cache'
        return maybe_not_modified(request, file_response)
    return file_response


@router.head('/{wf_uid}/export', status_code=status.HTTP_204_NO_CONTENT)
def head_export_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> Response:
    del current_user
    try:
        downstream_export.preflight_downstream_export(session, project_id, wf_uid)
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get('/{wf_uid}/export')
def export_downstream_workflow(
    project_id: int,
    wf_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    *,
    include_data: bool = True,
    max_data_mb: Annotated[int, Query(ge=0, le=500)] = downstream_export.DEFAULT_MAX_DATA_MB,
) -> FileResponse:
    del current_user
    try:
        pkg = downstream_export.build_downstream_export_zip(
            session,
            project_id,
            wf_uid,
            include_data=include_data,
            max_data_mb=max_data_mb,
        )
    except downstream_service.DownstreamServiceError as error:
        _raise_service_error(error)
    return FileResponse(
        path=pkg.archive_path,
        media_type='application/zip',
        headers={'Content-Disposition': downstream_export.build_content_disposition(pkg)},
        background=BackgroundTask(downstream_export.cleanup_export_archive, pkg.archive_path),
    )
