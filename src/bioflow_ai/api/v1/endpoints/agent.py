# ruff: noqa: D103

import asyncio
import time
import uuid
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Annotated, Literal, NoReturn

import orjson
from fastapi import APIRouter, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

import bioflow_ai.crud.agent as agent_crud
import bioflow_ai.crud.execution as execution_crud
from bioflow_ai.core.auth import UserDep
from bioflow_ai.infrastructure.database import SessionDep, engine
from bioflow_ai.infrastructure.object_storage.files import ObjectStorageError
from bioflow_ai.models.agent import AgentSession
from bioflow_ai.schemas.agent import (
    MAX_PDF_BYTES,
    TERMINAL_AGENT_RUN_STATUSES,
    AgentEventPublic,
    AgentEventType,
    AgentMessagePublic,
    AgentName,
    AgentRunCreate,
    AgentRunInput,
    AgentRunPublic,
    AgentRunResume,
    AgentRunRetry,
    AgentRunStatus,
    AgentSessionCreate,
    AgentSessionPage,
    AgentSessionPublic,
    AgentSessionUpdate,
    ImageMessagePart,
    PDFMessagePart,
    WorkflowNodeReference,
)
from bioflow_ai.schemas.agent_artifact import AgentArtifactPublic
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.services.agents import artifacts as agent_artifact_service
from bioflow_ai.services.agents import execution_ledger
from bioflow_ai.services.agents import sessions as agent_service
from bioflow_ai.services.agents.chat_attachment import (
    MAX_SOURCE_BYTES,
    ImagePreparationError,
    read_image_file,
    upload_image,
)
from bioflow_ai.services.documents import pdf_index as pdf_service

session_router = APIRouter()
run_router = APIRouter()
SSE_HEARTBEAT_SECONDS = 15
SSE_ACTIVE_POLL_SECONDS = 0.3
SSE_IDLE_POLL_SECONDS = 1.0
RESUME_STATUS_ERROR = 'Only waiting_input runs can be resumed.'
RESUME_FEEDBACK_REQUIRED_ERROR = 'This interrupt requires text feedback instead of approval.'
CANCEL_STATUS_ERROR = 'A terminal run cannot be cancelled.'


def _interrupt_requires_feedback(payload: dict[str, object] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get('kind') in {'questions', 'biodb_acquisition_choice'}:
        return True
    question = payload.get('question')
    return isinstance(question, str) and bool(question.strip())


RETRY_STATUS_ERROR = 'Only failed runs can be retried.'
REPLACE_CANCELLED_ERROR = 'Only the latest cancelled run can be edited and resent.'
RETRY_INPUT_ERROR = 'The original run input is unavailable.'


def _raise_service_error(error: Exception) -> NoReturn:
    if isinstance(error, pdf_service.PDFNotFoundError):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, pdf_service.PDFPreparationError):
        raise HTTPException(status_code=422, detail=str(error)) from error
    if isinstance(error, ObjectStorageError):
        raise HTTPException(
            status_code=503, detail='The attachment snapshot is unavailable. Please try again.'
        ) from error
    if isinstance(error, agent_service.AgentServiceError):
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    if isinstance(error, ImagePreparationError):
        raise HTTPException(status_code=422, detail=str(error)) from error
    raise error


def _session_public(session: SessionDep, agent_session: AgentSession) -> AgentSessionPublic:
    result = AgentSessionPublic.model_validate(agent_session)
    latest_run = agent_crud.get_latest_run(session, agent_session.uid)
    if latest_run is not None:
        result.latest_run = AgentRunPublic.model_validate(latest_run)
    result.has_waiting_execution = execution_crud.has_waiting_execution(session, agent_session.uid)
    return result


@session_router.post('/images/prepare')
async def prepare_agent_image(file: UploadFile, current_user: UserDep) -> ImageMessagePart:
    """Normalize one authenticated image upload and store it as a reusable snapshot."""
    del current_user
    try:
        data = await file.read(MAX_SOURCE_BYTES + 1)
        return await run_in_threadpool(upload_image, data, file.filename or 'image')
    except ImagePreparationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ObjectStorageError as error:
        _raise_service_error(error)
    finally:
        await file.close()


@session_router.post('/pdfs')
async def upload_agent_pdf(file: UploadFile, current_user: UserDep) -> PDFMessagePart:
    """Await PDF parsing and indexing before returning a usable attachment."""
    del current_user
    try:
        data = await file.read(MAX_PDF_BYTES + 1)
        return await pdf_service.prepare_pdf_attachment(data, file.filename or 'document.pdf')
    except (pdf_service.PDFPreparationError, ObjectStorageError) as error:
        _raise_service_error(error)
    finally:
        await file.close()


@session_router.post('', status_code=status.HTTP_201_CREATED)
def create_agent_session(
    data: AgentSessionCreate,
    session: SessionDep,
    current_user: UserDep,
) -> AgentSessionPublic:
    try:
        created = agent_service.create_session(session, current_user.id, data)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return _session_public(session, created)


@session_router.get('/images/{file_id}')
def preview_agent_image(file_id: int, session: SessionDep) -> Response:
    """Serve a normalized snapshot directly from the existing file registry."""
    try:
        data, media_type = read_image_file(session, file_id)
    except ImagePreparationError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ObjectStorageError as error:
        raise HTTPException(status_code=503, detail='The image snapshot is unavailable.') from error
    return Response(
        data,
        media_type=media_type,
        headers={'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'},
    )


@session_router.get('')
def list_agent_sessions(
    session: SessionDep,
    current_user: UserDep,
    scope: Literal['global', 'project'] = 'global',
    project_id: int | None = None,
    cursor: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
) -> AgentSessionPage:
    if scope == 'project' and project_id is None:
        raise HTTPException(status_code=422, detail='project_id is required for project scope.')
    if scope == 'global' and project_id is not None:
        raise HTTPException(status_code=422, detail='project_id is not valid for global scope.')
    sessions = agent_service.list_sessions(
        session,
        None if current_user.role == UserRole.ADMIN else current_user.id,
        project_id if scope == 'project' else None,
        cursor,
        limit,
    )
    has_more = len(sessions) > limit
    page = sessions[:limit]
    return AgentSessionPage(
        limit=limit,
        has_more=has_more,
        next_cursor=page[-1].update_time if page else None,
        data=[_session_public(session, item) for item in page],
    )


@session_router.get('/{session_uid}')
def get_agent_session(
    session_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> AgentSessionPublic:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return _session_public(session, agent_session)


@session_router.patch('/{session_uid}')
def update_agent_session(
    session_uid: uuid.UUID,
    data: AgentSessionUpdate,
    session: SessionDep,
    current_user: UserDep,
) -> AgentSessionPublic:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
        updated = agent_service.update_session(session, agent_session, data)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return _session_public(session, updated)


@session_router.delete('/{session_uid}', status_code=status.HTTP_204_NO_CONTENT)
def delete_agent_session(
    session_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> Response:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
        agent_service.delete_session(session, agent_session)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@session_router.get('/{session_uid}/messages')
def get_agent_messages(
    session_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> list[AgentMessagePublic]:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
        return [
            AgentMessagePublic.model_validate(message)
            for message in agent_service.list_messages(session, agent_session)
        ]
    except (agent_service.AgentServiceError, ImagePreparationError, ObjectStorageError) as error:
        _raise_service_error(error)


@session_router.get('/{session_uid}/runs')
def get_agent_runs(
    session_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> list[AgentRunPublic]:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return [AgentRunPublic.model_validate(run) for run in agent_service.list_runs(session, agent_session)]


@session_router.post('/{session_uid}/pause-auto', status_code=status.HTTP_200_OK)
def pause_session_auto_executions(
    session_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> dict[str, int]:
    """Pause waiting auto-executions when the user switches back to manual execution mode."""
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    paused = execution_ledger.pause_session_executions(session, agent_session.uid)
    return {'paused': paused}


@session_router.post('/{session_uid}/runs', status_code=status.HTTP_202_ACCEPTED)
def create_agent_run(
    session_uid: uuid.UUID,
    data: AgentRunCreate,
    session: SessionDep,
    current_user: UserDep,
) -> AgentRunPublic:
    try:
        agent_session = agent_service.get_owned_session(session, session_uid, current_user.id)
        if data.retry_of_uid is not None:
            latest = agent_crud.get_latest_run(session, agent_session.uid)
            if (
                latest is None
                or latest.uid != data.retry_of_uid
                or AgentRunStatus(latest.status) != AgentRunStatus.CANCELLED
            ):
                raise HTTPException(status_code=409, detail=REPLACE_CANCELLED_ERROR)
        run = agent_service.create_run(
            session,
            agent_session,
            data.agent_name,
            data.text,
            retry_of_uid=data.retry_of_uid,
            workflow_uid=data.workflow_uid,
            source_run_uid=data.source_run_uid,
            downstream_workflow_uid=data.downstream_workflow_uid,
            images=data.images,
            pdfs=data.pdfs,
            node=data.node,
            language=data.language.value if data.language else None,
        )
        run = agent_service.dispatch_agent_run(session, run, data.language.value if data.language else None)
    except (agent_service.AgentServiceError, ObjectStorageError) as error:
        _raise_service_error(error)
    return AgentRunPublic.model_validate(run)


@run_router.get('/{run_uid}')
def get_agent_run(
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> AgentRunPublic:
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return AgentRunPublic.model_validate(run)


@run_router.get('/{run_uid}/artifacts')
def get_agent_run_artifacts(
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> list[AgentArtifactPublic]:
    """List controlled files relevant to a completed project agent run."""
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
        return agent_artifact_service.list_run_artifacts(session, run, current_user.id)
    except (agent_service.AgentServiceError, agent_artifact_service.AgentArtifactError) as error:
        raise HTTPException(status_code=404, detail='Agent resource not found.') from error


@run_router.get('/{run_uid}/events')
def get_agent_events(
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    after_id: Annotated[int, Query(ge=0)] = 0,
) -> list[AgentEventPublic]:
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return [AgentEventPublic.model_validate(event) for event in agent_service.list_events(session, run, after_id)]


@run_router.post('/{run_uid}/inputs', status_code=status.HTTP_202_ACCEPTED)
def submit_agent_input(
    run_uid: uuid.UUID,
    data: AgentRunInput,
    session: SessionDep,
    current_user: UserDep,
) -> AgentMessagePublic:
    """Queue a text correction without scheduling another execution of the run."""
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
        message = agent_service.queue_input(session, run, data)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return AgentMessagePublic.model_validate(message)


@run_router.post('/{run_uid}/resume', status_code=status.HTTP_202_ACCEPTED)
def resume_agent_run(
    run_uid: uuid.UUID,
    data: AgentRunResume,
    session: SessionDep,
    current_user: UserDep,
) -> AgentRunPublic:
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
        if run.status != AgentRunStatus.WAITING_INPUT.value:
            raise HTTPException(status_code=409, detail=RESUME_STATUS_ERROR)
        if data.approved and _interrupt_requires_feedback(run.interrupt_payload):
            raise HTTPException(status_code=422, detail=RESUME_FEEDBACK_REQUIRED_ERROR)
        feedback = data.feedback.strip() if data.feedback else None
        if feedback:
            agent_service.add_resume_message(session, run, feedback)
        run = agent_service.transition_run(
            session,
            run,
            AgentRunStatus.QUEUED,
            event_type=AgentEventType.QUEUED,
            payload={'resume': True, 'approved': data.approved, 'feedback': feedback},
            result_payload={'resume': {'approved': data.approved, 'feedback': feedback}},
        )
        run = agent_service.dispatch_agent_run(session, run, data.language.value if data.language else None)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return AgentRunPublic.model_validate(run)


@run_router.post('/{run_uid}/cancel', status_code=status.HTTP_202_ACCEPTED)
def cancel_agent_run(
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
) -> AgentRunPublic:
    try:
        run = agent_service.get_owned_run(session, run_uid, current_user.id)
        current_status = AgentRunStatus(run.status)
        if current_status in TERMINAL_AGENT_RUN_STATUSES:
            raise HTTPException(status_code=409, detail=CANCEL_STATUS_ERROR)
        if current_status in {AgentRunStatus.QUEUED, AgentRunStatus.WAITING_INPUT}:
            run = agent_service.transition_run(
                session,
                run,
                AgentRunStatus.CANCELLED,
                event_type=AgentEventType.CANCELLED,
            )
        else:
            run = agent_service.transition_run(
                session,
                run,
                AgentRunStatus.CANCEL_REQUESTED,
                event_type=AgentEventType.CANCEL_REQUESTED,
            )
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    return AgentRunPublic.model_validate(run)


@run_router.post('/{run_uid}/retry', status_code=status.HTTP_202_ACCEPTED)
def retry_agent_run(
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    data: AgentRunRetry | None = None,
) -> AgentRunPublic:
    try:
        old_run = agent_service.get_owned_run(session, run_uid, current_user.id)
        if AgentRunStatus(old_run.status) != AgentRunStatus.FAILED:
            raise HTTPException(status_code=409, detail=RETRY_STATUS_ERROR)
        messages = [
            message
            for message in agent_crud.list_messages(session, old_run.session_uid)
            if message.run_uid == old_run.uid and message.role == 'user'
        ]
        if not messages:
            raise HTTPException(status_code=409, detail=RETRY_INPUT_ERROR)
        text = ''.join(str(part.get('text', '')) for part in messages[0].parts if part.get('type') == 'text')
        images = [ImageMessagePart.model_validate(part) for part in messages[0].parts if part.get('type') == 'image']
        pdfs = [PDFMessagePart.model_validate(part) for part in messages[0].parts if part.get('type') == 'pdf']
        node = next(
            (
                WorkflowNodeReference.model_validate(part)
                for part in messages[0].parts
                if part.get('type') == 'workflow_node'
            ),
            None,
        )
        agent_session = agent_service.get_owned_session(session, old_run.session_uid, current_user.id)
        target = agent_crud.get_run_target(session, old_run.uid)
        workflow_uid = (
            agent_crud.editor_target(session, old_run.uid)
            if old_run.agent_name in {AgentName.WORKFLOW_EDITOR, AgentName.AUTO, AgentName.AUTO_EXECUTOR}
            else None
        )
        # An executor can acquire a downstream target after starting from an upstream page.
        ds_target = None if target or workflow_uid else agent_crud.get_run_downstream_target(session, old_run.uid)
        language = data.language.value if data and data.language else None
        run = agent_service.create_run(
            session,
            agent_session,
            AgentName(old_run.agent_name),
            text,
            retry_of_uid=old_run.uid,
            workflow_uid=workflow_uid,
            source_run_uid=target.source_run_uid if target is not None else None,
            downstream_workflow_uid=ds_target.downstream_workflow_uid if ds_target is not None else None,
            images=images,
            pdfs=pdfs,
            node=node,
            language=language,
        )
        run = agent_service.dispatch_agent_run(session, run, language)
    except (agent_service.AgentServiceError, ObjectStorageError) as error:
        _raise_service_error(error)
    return AgentRunPublic.model_validate(run)


def _sse_event(event: AgentEventPublic) -> str:
    return (
        f'id: {event.id}\n'
        f'event: {event.event_type.value}\n'
        f'data: {orjson.dumps(event.model_dump(mode="json")).decode()}\n\n'
    )


def _read_stream_batch(
    run_uid: uuid.UUID,
    owner_id: int,
    *,
    is_admin: bool,
    after_id: int,
) -> tuple[AgentRunStatus, list[AgentEventPublic]] | None:
    with Session(engine) as event_session:
        run = agent_crud.get_run(event_session, run_uid)
        if run is None or (run.agent_session.owner_id != owner_id and not is_admin):
            return None
        agent_service.reconcile_stale_run(event_session, run)
        events = [
            AgentEventPublic.model_validate(stored_event)
            for stored_event in agent_crud.list_events(event_session, run_uid, after_id)
        ]
        return AgentRunStatus(run.status), events


@run_router.get('/{run_uid}/stream')
async def stream_agent_events(
    request: Request,
    run_uid: uuid.UUID,
    session: SessionDep,
    current_user: UserDep,
    after_id: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    try:
        agent_service.get_owned_run(session, run_uid, current_user.id)
    except agent_service.AgentServiceError as error:
        _raise_service_error(error)
    owner_id = current_user.id
    is_admin = current_user.role == UserRole.ADMIN
    session.close()

    header_id = request.headers.get('last-event-id')
    if header_id and header_id.isdigit():
        after_id = max(after_id, int(header_id))

    async def generate() -> AsyncGenerator[str]:
        cursor = after_id
        last_heartbeat = time.monotonic()
        poll_interval = SSE_ACTIVE_POLL_SECONDS
        while not await request.is_disconnected():
            batch = await run_in_threadpool(
                _read_stream_batch,
                run_uid,
                owner_id,
                is_admin=is_admin,
                after_id=cursor,
            )
            if batch is None:
                return
            status_value, events = batch

            if events:
                for event in events:
                    cursor = event.id
                    yield _sse_event(event)
                poll_interval = SSE_ACTIVE_POLL_SECONDS
                last_heartbeat = time.monotonic()

            if status_value in TERMINAL_AGENT_RUN_STATUSES or status_value == AgentRunStatus.WAITING_INPUT:
                return

            if not events:
                if time.monotonic() - last_heartbeat >= SSE_HEARTBEAT_SECONDS:
                    yield ': heartbeat\n\n'
                    last_heartbeat = time.monotonic()
                await asyncio.sleep(poll_interval)
                poll_interval = min(SSE_IDLE_POLL_SECONDS, poll_interval * 1.5)

    return StreamingResponse(
        generate(),
        media_type='text/event-stream',
        headers={
            'Cache-Control': 'no-cache, no-transform',
            'X-Accel-Buffering': 'no',
        },
    )
