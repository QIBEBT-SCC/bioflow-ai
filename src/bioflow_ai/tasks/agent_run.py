import asyncio
import threading
import uuid
from pathlib import Path
from typing import Any

from celery import Task
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from loguru import logger
from sqlalchemy.orm import Session

import bioflow_ai.crud.agent as agent_crud
from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.checkpoint import open_checkpointer
from bioflow_ai.llm.context import (
    AutoExecutorContext,
    CreateToolContext,
    DownstreamBuilderContext,
    ProjectContext,
    WorkflowAssistantContext,
)
from bioflow_ai.models.agent import AgentRun
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.runtime.celery_app import celery_app
from bioflow_ai.runtime.worker_loop import run_in_worker_loop
from bioflow_ai.schemas.agent import (
    TERMINAL_AGENT_RUN_STATUSES,
    AgentEventType,
    AgentName,
    AgentRunStatus,
)
from bioflow_ai.schemas.execution import ExecutionStatus
from bioflow_ai.schemas.notification import NotificationEventType
from bioflow_ai.services.agents import sessions as agent_service
from bioflow_ai.services.agents.downstream_builder import finalize_downstream_step, prepare_downstream_builder_run
from bioflow_ai.services.agents.execution import AGENTS, execute_agent_graph
from bioflow_ai.services.agents.execution_ledger import get_or_create_execution
from bioflow_ai.services.agents.messages import load_langchain_messages, wrap_request
from bioflow_ai.services.agents.progress import ProgressScopes, result_payload
from bioflow_ai.services.agents.router import RoutingContext, prepare_routing_context, resolve_route_decision
from bioflow_ai.services.agents.sessions import WORKFLOW_INPUT_RUN_KEY
from bioflow_ai.services.agents.workflow_assistant import prepare_workflow_assistant_input
from bioflow_ai.services.agents.workflow_editor import prepare_editor
from bioflow_ai.services.notification.events import format_duration, notify
from bioflow_ai.services.workflow.diagnosis import load_latest_diagnosis_report
from bioflow_ai.utils.observability.execution_logging import AgentRunLogger
from bioflow_ai.utils.system import utc_now

HEARTBEAT_INTERVAL_SECONDS = 10
MISSING_WORKFLOW_RUN_TARGET_ERROR = 'Workflow assistant or fix target is missing.'
MISSING_WORKFLOW_RUN_SOURCE_ERROR = 'Workflow assistant or fix source run no longer exists.'
RUN_NOTIFICATIONS = {
    (AgentName.WORKFLOW_EDITOR, AgentRunStatus.COMPLETED): NotificationEventType.WORKFLOW_BUILD_SUCCEEDED,
    (AgentName.WORKFLOW_EDITOR, AgentRunStatus.WAITING_INPUT): NotificationEventType.WORKFLOW_BUILD_INTERRUPTED,
    (AgentName.WORKFLOW_EDITOR, AgentRunStatus.FAILED): NotificationEventType.WORKFLOW_BUILD_FAILED,
    (AgentName.TOOL_GENERATOR, AgentRunStatus.COMPLETED): NotificationEventType.TOOL_CREATE_SUCCEEDED,
    (AgentName.TOOL_GENERATOR, AgentRunStatus.WAITING_INPUT): NotificationEventType.TOOL_CREATE_INTERRUPTED,
    (AgentName.TOOL_GENERATOR, AgentRunStatus.FAILED): NotificationEventType.TOOL_CREATE_FAILED,
}
NOTIFICATION_STATUS_WORDS = {
    AgentRunStatus.COMPLETED: 'succeeded',
    AgentRunStatus.WAITING_INPUT: 'interrupted',
    AgentRunStatus.FAILED: 'failed',
}


def _message_text(message: BaseMessage | None) -> str:
    if message is None:
        return ''
    if isinstance(message.content, str):
        return message.content
    texts = []
    for part in message.content:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and part.get('type') == 'text':
            texts.append(str(part.get('text', '')))
    return ''.join(texts)


def _append_event_sync(
    run_uid: uuid.UUID,
    event_type: AgentEventType,
    payload: dict[str, Any],
) -> None:
    with Session(engine) as session:
        run = agent_crud.get_run(session, run_uid)
        if run is None:
            return
        agent_service.append_event(session, run, event_type, payload)


async def _append_event(
    run_uid: uuid.UUID,
    event_type: AgentEventType,
    payload: dict[str, Any],
) -> None:
    await asyncio.to_thread(_append_event_sync, run_uid, event_type, payload)


async def _transition(
    run_uid: uuid.UUID,
    status: AgentRunStatus,
    event_type: AgentEventType,
    **kwargs: Any,
) -> AgentRun | None:
    with Session(engine) as session:
        run = agent_crud.get_run(session, run_uid)
        if run is None:
            return None
        resumed = bool((run.result_payload or {}).get('resume'))
        execution_log = AgentRunLogger(
            run.agent_name,
            str(run.uid),
            session_id=str(run.session_uid),
            thread_id=run.checkpoint_thread_id,
        )
        if run.status == AgentRunStatus.CANCEL_REQUESTED.value and status != AgentRunStatus.CANCELLED:
            status = AgentRunStatus.CANCELLED
            event_type = AgentEventType.CANCELLED
            kwargs = {}
        try:
            updated = agent_service.transition_run(session, run, status, event_type=event_type, **kwargs)
        except agent_service.AgentServiceError:
            session.refresh(run)
            if AgentRunStatus(run.status) in TERMINAL_AGENT_RUN_STATUSES:
                return None
            raise
        notification = RUN_NOTIFICATIONS.get((AgentName(updated.agent_name), status))
        subject = ''
        if notification is not None:
            agent_session = updated.agent_session
            subject = agent_session.project.name if agent_session.project is not None else agent_session.title
        session.expunge(updated)
    execution_log.status(
        'resumed'
        if status == AgentRunStatus.RUNNING and resumed
        else {
            AgentRunStatus.RUNNING: 'started',
            AgentRunStatus.WAITING_INPUT: 'waiting_input',
        }.get(status, status.value),
        kwargs.get('error_message')
        or (kwargs.get('payload', {}).get('value') if status == AgentRunStatus.WAITING_INPUT else ''),
    )
    if notification is not None:
        await _notify_run_finished(updated, notification, subject)
    return updated


async def _notify_run_finished(run: AgentRun, event_type: NotificationEventType, subject: str) -> None:
    status = AgentRunStatus(run.status)
    is_editor = run.agent_name == AgentName.WORKFLOW_EDITOR.value
    result = run.result_payload or {}
    fields: dict[str, object] = {'Project' if is_editor else 'Session': f'**{subject or "-"}**', 'Run': f'`{run.uid}`'}
    if run.start_time is not None:
        fields['Duration'] = format_duration((run.end_time or utc_now()) - run.start_time)
    note = None
    if status == AgentRunStatus.COMPLETED:
        if is_editor:
            fields['Created'] = len(result.get('workflow_uids') or [])
            fields['Updated'] = len(result.get('changed_workflow_uids') or [])
        elif node_name := result.get('name'):
            fields['Node name'] = f'`{node_name}`'
    elif status == AgentRunStatus.WAITING_INPUT:
        note = f'Interrupt: {run.interrupt_payload}'
    else:
        note = f'Error: {run.error_code}: {run.error_message}'
    title = f'{"workflow edit" if is_editor else "tool creation"} {NOTIFICATION_STATUS_WORDS[status]}'
    await notify(event_type, source=f'agent.{run.agent_name}', title=title, fields=fields, note=note)


def _heartbeat_until_stopped(
    run_uid: uuid.UUID,
    stop: threading.Event,
    loop: asyncio.AbstractEventLoop,
    agent_task: asyncio.Task[Any],
) -> None:
    while not stop.wait(HEARTBEAT_INTERVAL_SECONDS):
        try:
            with Session(engine) as session:
                run = agent_crud.get_run(session, run_uid)
                alive = run is not None and agent_service.update_heartbeat(session, run)
        except Exception:
            logger.exception(f'Failed to heartbeat agent run {run_uid}')
            continue
        if not alive:
            loop.call_soon_threadsafe(agent_task.cancel)
            return


async def _run_agent(run_uid: uuid.UUID, language: str | None = None) -> None:
    execution_log = AgentRunLogger('agent', str(run_uid))
    downstream_step_state: DownstreamBuilderContext | None = None
    try:
        with Session(engine) as session:
            run = agent_crud.get_run(session, run_uid)
            if run is None or run.status != AgentRunStatus.QUEUED.value:
                return
            agent_name = AgentName(run.agent_name)
            owner_id = run.agent_session.owner_id
            project_id = run.project_id
            checkpoint_thread_id = run.checkpoint_thread_id
            execution_log = AgentRunLogger(
                agent_name.value,
                str(run_uid),
                session_id=str(run.session_uid),
                thread_id=checkpoint_thread_id,
            )
            resume_payload = (run.result_payload or {}).get('resume')
            history, current_message = load_langchain_messages(session, run)
            source_run_uid: uuid.UUID | None = None
            source_run_base_dir: str | None = None
            source_workflow_uid: uuid.UUID | None = None
            source_generation: int | None = None
            routing_ctx: RoutingContext | None = None
            if agent_name in {
                AgentName.AUTO,
                AgentName.AUTO_EXECUTOR,
                AgentName.WORKFLOW_ASSISTANT,
                AgentName.WORKFLOW_EDITOR,
            }:
                target = agent_crud.get_run_target(session, run.uid)
                source_run: WorkflowRun | None = None
                if target is None:
                    if agent_name == AgentName.WORKFLOW_ASSISTANT:
                        raise ValueError(MISSING_WORKFLOW_RUN_TARGET_ERROR)  # noqa: TRY301
                else:
                    source_run = session.get(WorkflowRun, target.source_run_uid)
                    if source_run is None:
                        raise ValueError(MISSING_WORKFLOW_RUN_SOURCE_ERROR)  # noqa: TRY301
                    source_run_uid = source_run.uid
                    source_run_base_dir = source_run.base_dir
                    source_workflow_uid = source_run.workflow_uid
                    source_generation = source_run.generation
                    attached_node = current_message.additional_kwargs.get('workflow_node')
                    if attached_node is not None and attached_node['generation'] != source_generation:
                        raise ValueError(agent_service.NODE_STALE_ERROR)  # noqa: TRY301
                if agent_name == AgentName.AUTO_EXECUTOR:
                    wakeup = current_message.additional_kwargs.get('wakeup_payload')
                    item = get_or_create_execution(session, run, current_message.text, language, wakeup)
                    execution_uid = str(item.uid)
                    paused = item.status == ExecutionStatus.PAUSED
                    language = language or item.state_summary.get('language')
                    if not resume_payload and not wakeup:
                        selected = agent_crud.editor_target(session, run.uid)
                        attached_node = current_message.additional_kwargs.get('workflow_node')
                        downstream = agent_crud.get_run_downstream_target(session, run.uid)
                        if selected or source_run_uid or attached_node or downstream:
                            context_hint = (
                                f'Current page workflow_uid={selected}, '
                                f'source_run_uid={source_run_uid}, generation={source_generation}'
                            )
                            if downstream:
                                context_hint += f', downstream_workflow_uid={downstream.downstream_workflow_uid}'
                            if attached_node is not None:
                                context_hint += (
                                    f', attached_node_id={attached_node["node_id"]}, '
                                    f'subgraph_path={attached_node["subgraph_path"]}'
                                )
                            history.insert(-1, AIMessage(content=context_hint))
                    session.commit()
                if agent_name == AgentName.AUTO:
                    if project_id is None:
                        error_message = f'{agent_name.value} requires a project.'
                        raise ValueError(error_message)  # noqa: TRY301
                    auto_project_path = Path(get_settings().persistent.storage.STORAGE_PATH) / 'proj' / str(project_id)
                    routing_ctx = prepare_routing_context(
                        session,
                        run=run,
                        current_message=current_message,
                        project_root=auto_project_path,
                        source_run=source_run,
                        language=language,
                    )

        if routing_ctx is not None:
            decision = await resolve_route_decision(routing_ctx)
            if decision.direct_reply is not None:
                started = await _transition(
                    run_uid,
                    AgentRunStatus.RUNNING,
                    AgentEventType.STARTED,
                    payload={'agent_name': AgentName.AUTO.value},
                    result_payload=None,
                )
                if started is None or started.status != AgentRunStatus.RUNNING.value:
                    return
                with Session(engine) as session:
                    run = agent_crud.get_run(session, run_uid)
                    if run is None:
                        return
                    agent_service.add_assistant_message(session, run, decision.direct_reply)
                await _transition(
                    run_uid,
                    AgentRunStatus.COMPLETED,
                    AgentEventType.COMPLETED,
                    payload={'message': decision.direct_reply, 'result': {'routed_reply': True}},
                    result_payload={'routed_reply': True},
                )
                return
            if decision.target_agent is None:
                error_message = 'Router returned neither a target agent nor a direct reply.'
                raise ValueError(error_message)  # noqa: TRY301
            with Session(engine) as session:
                run = agent_crud.get_run(session, run_uid)
                if run is None:
                    return
                assigned = agent_service.assign_routed_agent(session, run, decision.target_agent)
                if assigned is None:
                    return
                session_uid_str = str(assigned.session_uid)
            agent_name = decision.target_agent
            execution_log = AgentRunLogger(
                agent_name.value,
                str(run_uid),
                session_id=session_uid_str,
                thread_id=checkpoint_thread_id,
            )

        if agent_name == AgentName.AUTO:
            error_message = 'Agent run must be resolved to a concrete agent before graph execution.'
            raise ValueError(error_message)  # noqa: TRY301
        route_task = agent_name.value

        started = await _transition(
            run_uid,
            AgentRunStatus.RUNNING,
            AgentEventType.STARTED,
            payload={'agent_name': agent_name.value},
            result_payload=None,
        )
        if started is None or started.status != AgentRunStatus.RUNNING.value:
            return

        if agent_name == AgentName.AUTO_EXECUTOR and paused:
            await _transition(
                run_uid,
                AgentRunStatus.COMPLETED,
                AgentEventType.COMPLETED,
                result_payload={'execution_uid': execution_uid, 'execution_status': 'paused'},
            )
            return

        async with open_checkpointer() as checkpoint:
            spec = AGENTS[route_task]
            graph = spec.factory(checkpoint)
            config = RunnableConfig(
                configurable={
                    'thread_id': checkpoint_thread_id,
                    **({WORKFLOW_INPUT_RUN_KEY: str(run_uid)} if agent_name == AgentName.WORKFLOW_EDITOR else {}),
                },
                recursion_limit=300 if agent_name == AgentName.AUTO_EXECUTOR else 2**31 - 1,
            )

            if resume_payload:
                if resume_payload.get('approved'):
                    agent_input: Command | dict[str, Any] = Command(resume=True)
                else:
                    agent_input = Command(resume=str(resume_payload.get('feedback', '')))
            elif agent_name == AgentName.TOOL_GENERATOR:
                agent_input = {
                    'messages': [
                        message.model_copy(
                            update={'content': wrap_request(message.content, '<Require>\n', '\n</Require>')}
                        )
                        if message is current_message
                        else message
                        for message in history
                    ]
                }
            else:
                agent_input = {'messages': history}

            project_path: Path | None = None
            if agent_name == AgentName.TOOL_GENERATOR:
                context: CreateToolContext | ProjectContext | WorkflowAssistantContext | DownstreamBuilderContext = (
                    CreateToolContext(
                        user_id=owner_id,
                        language=language,
                        skip_search=True,
                        auto_save=True,
                        test_run_id=str(run_uid),
                    )
                )
            else:
                if project_id is None:
                    error_message = f'{agent_name.value} requires a project.'
                    raise ValueError(error_message)  # noqa: TRY301
                project_path = Path(get_settings().persistent.storage.STORAGE_PATH) / 'proj' / str(project_id)
                resolved_project_path = str(project_path.resolve().expanduser())
                if agent_name == AgentName.AUTO_EXECUTOR:
                    context = AutoExecutorContext(
                        user_id=owner_id,
                        language=language,
                        project_id=project_id,
                        workdir=resolved_project_path,
                        agent_run_uid=str(run_uid),
                        execution_uid=execution_uid,
                    )
                elif agent_name == AgentName.DOWNSTREAM_BUILDER:
                    prepared_bundle = await asyncio.to_thread(
                        prepare_downstream_builder_run,
                        run_uid=run_uid,
                        owner_id=owner_id,
                        project_id=project_id,
                        project_path=project_path,
                        language=language,
                        history=history,
                        current_message=current_message,
                        resumed=bool(resume_payload),
                    )
                    if prepared_bundle is None:
                        return
                    context, prepared_ds_input = prepared_bundle
                    downstream_step_state = context
                    if prepared_ds_input is not None:
                        agent_input = prepared_ds_input
                elif agent_name == AgentName.WORKFLOW_EDITOR:
                    with Session(engine) as session:
                        editor_run = agent_crud.get_run(session, run_uid)
                        if editor_run is None:
                            return
                        context, prepared_editor = prepare_editor(
                            session,
                            editor_run,
                            source_run_uid,
                            Path(resolved_project_path),
                            language,
                            history,
                            current_message,
                            resumed=bool(resume_payload),
                        )
                    if prepared_editor is not None:
                        agent_input = prepared_editor
                elif agent_name == AgentName.WORKFLOW_ASSISTANT:
                    if source_run_uid is None:
                        raise ValueError(MISSING_WORKFLOW_RUN_TARGET_ERROR)  # noqa: TRY301
                    context = WorkflowAssistantContext(
                        user_id=owner_id,
                        language=language,
                        project_id=project_id,
                        workdir=resolved_project_path,
                        agent_run_uid=str(run_uid),
                        source_run_uid=str(source_run_uid),
                        workflow_uid=str(source_workflow_uid) if source_workflow_uid else None,
                        run_base_dir=source_run_base_dir,
                        source_generation=source_generation,
                    )
                    if not resume_payload:
                        with Session(engine) as session:
                            diagnosis = load_latest_diagnosis_report(
                                session,
                                session_uid=started.session_uid,
                                source_run_uid=source_run_uid,
                                project_root=project_path,
                            )
                        agent_input = prepare_workflow_assistant_input(history, current_message, context, diagnosis)
                else:
                    context = ProjectContext(
                        user_id=owner_id,
                        language=language,
                        project_id=project_id,
                        workdir=resolved_project_path,
                    )

            scopes = ProgressScopes()

            async def on_progress(payload: object, namespace: tuple[str, ...]) -> None:
                if isinstance(payload, dict) and 'resource_changed' in payload:
                    await _append_event(run_uid, AgentEventType.RESOURCE_CHANGED, payload['resource_changed'])
                    return
                if (usage := scopes.usage(payload, namespace)) is not None:
                    await _append_event(run_uid, AgentEventType.USAGE, usage)
                    return
                await _append_event(
                    run_uid,
                    AgentEventType.PROGRESS,
                    scopes.progress(payload, namespace),
                )

            consumer = asyncio.create_task(
                execute_agent_graph(graph, agent_input, config, context, on_progress, execution_log=execution_log),
                name=f'agent-run-{run_uid}',
            )
            stop_heartbeat = threading.Event()
            heartbeat = threading.Thread(
                target=_heartbeat_until_stopped,
                args=(run_uid, stop_heartbeat, asyncio.get_running_loop(), consumer),
                name=f'agent-heartbeat-{run_uid}',
                daemon=True,
            )
            heartbeat.start()
            try:
                execution = await consumer
            except asyncio.CancelledError:
                if downstream_step_state is not None:
                    await asyncio.to_thread(finalize_downstream_step, downstream_step_state, cancelled=True)
                await _transition(run_uid, AgentRunStatus.CANCELLED, AgentEventType.CANCELLED)
                return
            finally:
                stop_heartbeat.set()
                heartbeat.join(timeout=2)

            if execution.interrupt is not None:
                interrupt = execution.interrupt
                await _transition(
                    run_uid,
                    AgentRunStatus.WAITING_INPUT,
                    AgentEventType.INTERRUPTED,
                    payload={'value': interrupt},
                    interrupt_payload=interrupt,
                )
                return

            messages = execution.values.get('messages', [])
            final_message = next((message for message in reversed(messages) if isinstance(message, AIMessage)), None)
            if final_message is None and messages:
                final_message = messages[-1]
            final_text = _message_text(final_message)

            with Session(engine) as session:
                run = agent_crud.get_run(session, run_uid)
                if run is None:
                    return
                result, changes = result_payload(run, execution.values, context)
                if result.get('execution_status') == ExecutionStatus.WAITING_WORKFLOW:
                    final_text = (
                        '工作流已提交。运行结束后我会继续。'
                        if language != 'en'
                        else 'Workflow submitted. I will continue when it settles.'
                    )
                elif result.get('execution_status') == ExecutionStatus.PAUSED:
                    final_text = (
                        '运行已停止或被替换。自动执行已暂停。'
                        if language != 'en'
                        else 'Execution paused because a run was cancelled or replaced.'
                    )
                if final_text:
                    agent_service.add_assistant_message(session, run, final_text)

            if downstream_step_state is not None:
                await asyncio.to_thread(finalize_downstream_step, downstream_step_state)
                downstream_step_state = None

            for change in changes:
                await _append_event(run_uid, AgentEventType.RESOURCE_CHANGED, change)
            await _transition(
                run_uid,
                AgentRunStatus.COMPLETED,
                AgentEventType.COMPLETED,
                payload={'message': final_text, 'result': result},
                result_payload=result,
            )
    except Exception as error:
        if downstream_step_state is not None:
            await asyncio.to_thread(
                finalize_downstream_step,
                downstream_step_state,
                error_message=f'{type(error).__name__}: {error}',
            )
        execution_log.status('execution_error', str(error), error=error)
        await _transition(
            run_uid,
            AgentRunStatus.FAILED,
            AgentEventType.FAILED,
            payload={'code': type(error).__name__, 'message': str(error)},
            error_code=type(error).__name__,
            error_message=str(error),
        )


@celery_app.task(bind=True, acks_late=False, name='bioflow_ai.tasks.agent_run.execute_agent_run')
def execute_agent_run_task(self: Task, run_uid: str, language: str | None = None) -> None:  # noqa: ARG001
    """Execute one durable web-agent run outside the HTTP request lifecycle."""
    run_in_worker_loop(_run_agent(uuid.UUID(run_uid), language))
