import asyncio
import threading
import uuid
from pathlib import Path
from typing import Any

from celery import Task
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from loguru import logger
from sqlalchemy.orm import Session

import bioflow_ai.crud.agent as agent_crud
import bioflow_ai.crud.downstream as downstream_crud
from bioflow_ai.core.config import get_settings
from bioflow_ai.downstream_runtime.fingerprint import compute_env_hash, compute_workspace_revision
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.checkpoint import open_checkpointer
from bioflow_ai.llm.context import (
    CreateToolContext,
    DownstreamBuilderContext,
    ProjectContext,
    WorkflowAssistantContext,
    WorkflowFixContext,
)
from bioflow_ai.models.agent import AgentRun, AgentRunDownstreamTarget
from bioflow_ai.models.downstream import DownstreamRun
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.runtime.celery_app import celery_app
from bioflow_ai.runtime.worker_loop import run_in_worker_loop
from bioflow_ai.schemas.agent import TERMINAL_AGENT_RUN_STATUSES, AgentEventType, AgentName, AgentRunStatus
from bioflow_ai.schemas.downstream import (
    DownstreamRunStatus,
    DownstreamTriggerMode,
    DownstreamWorkflowCreate,
)
from bioflow_ai.schemas.notification import NotificationEventType
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.agents import sessions as agent_service
from bioflow_ai.services.agents.downstream_builder import prepare_downstream_builder_input
from bioflow_ai.services.agents.execution import AGENTS, execute_agent_graph
from bioflow_ai.services.agents.messages import load_langchain_messages, wrap_request
from bioflow_ai.services.agents.progress import ProgressScopes, result_payload
from bioflow_ai.services.agents.router import RoutingContext, prepare_routing_context, resolve_route_decision
from bioflow_ai.services.agents.sessions import WORKFLOW_INPUT_RUN_KEY
from bioflow_ai.services.agents.workflow_assistant import prepare_workflow_assistant_input
from bioflow_ai.services.agents.workflow_builder import prepare_workflow_builder_input
from bioflow_ai.services.downstream import workflow as downstream_service
from bioflow_ai.services.downstream.events import publish_downstream_event, publish_workspace_changed
from bioflow_ai.services.downstream.execution import finalize_agent_step_run
from bioflow_ai.services.downstream.workspace import list_available_inputs
from bioflow_ai.services.notification.events import format_duration, notify
from bioflow_ai.services.workflow import fix as workflow_fix_service
from bioflow_ai.services.workflow.diagnosis import load_latest_diagnosis_report
from bioflow_ai.utils.observability.execution_logging import AgentRunLogger
from bioflow_ai.utils.system import utc_now

HEARTBEAT_INTERVAL_SECONDS = 10
MISSING_WORKFLOW_RUN_TARGET_ERROR = 'Workflow assistant or fix target is missing.'
MISSING_WORKFLOW_RUN_SOURCE_ERROR = 'Workflow assistant or fix source run no longer exists.'
RUN_NOTIFICATIONS = {
    (AgentName.WORKFLOW_BUILDER, AgentRunStatus.COMPLETED): NotificationEventType.WORKFLOW_BUILD_SUCCEEDED,
    (AgentName.WORKFLOW_BUILDER, AgentRunStatus.WAITING_INPUT): NotificationEventType.WORKFLOW_BUILD_INTERRUPTED,
    (AgentName.WORKFLOW_BUILDER, AgentRunStatus.FAILED): NotificationEventType.WORKFLOW_BUILD_FAILED,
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
    is_builder = run.agent_name == AgentName.WORKFLOW_BUILDER.value
    result = run.result_payload or {}
    fields: dict[str, object] = {'Project' if is_builder else 'Session': f'**{subject or "-"}**', 'Run': f'`{run.uid}`'}
    if run.start_time is not None:
        fields['Duration'] = format_duration((run.end_time or utc_now()) - run.start_time)
    note = None
    if status == AgentRunStatus.COMPLETED:
        if is_builder:
            fields['Workflows'] = len(result.get('workflow_uids') or [])
        elif node_name := result.get('name'):
            fields['Node name'] = f'`{node_name}`'
    elif status == AgentRunStatus.WAITING_INPUT:
        note = f'Interrupt: {run.interrupt_payload}'
    else:
        note = f'Error: {run.error_code}: {run.error_message}'
    title = f'{"workflow build" if is_builder else "tool creation"} {NOTIFICATION_STATUS_WORDS[status]}'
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


def _prepare_downstream_builder_run(
    *,
    run_uid: uuid.UUID,
    owner_id: int,
    project_id: int,
    project_path: Path,
    resolved_project_path: str,
    language: str | None,
    history: list[BaseMessage],
    current_message: HumanMessage,
    resume_payload: Any,
) -> tuple[DownstreamBuilderContext, uuid.UUID, uuid.UUID, Path, Command | dict[str, Any] | None] | None:
    with Session(engine) as session:
        run = agent_crud.get_run(session, run_uid)
        if run is None:
            return None

        target = agent_crud.get_run_downstream_target(session, run.uid)
        if target is None:
            target = agent_crud.get_latest_session_downstream_target(session, run.session_uid)

        wf = (
            downstream_crud.get_project_workflow(session, project_id, target.downstream_workflow_uid)
            if target is not None
            else None
        )
        if wf is None:
            wf_name = (run.agent_session.title or '').strip() or 'Downstream Analysis'
            detail = downstream_service.create_workflow(
                session,
                project_id,
                owner_id,
                DownstreamWorkflowCreate(name=wf_name[:200], init_env=True),
            )
            wf = downstream_crud.get_project_workflow(session, project_id, detail.uid)
            if wf is None:
                msg = f'Failed to load newly created downstream workflow {detail.uid}.'
                raise RuntimeError(msg)
            with committing(session):
                agent_crud.insert_run_downstream_target(
                    session,
                    AgentRunDownstreamTarget(agent_run_uid=run.uid, downstream_workflow_uid=wf.uid),
                )
        elif agent_crud.get_run_downstream_target(session, run.uid) is None:
            with committing(session):
                agent_crud.insert_run_downstream_target(
                    session,
                    AgentRunDownstreamTarget(agent_run_uid=run.uid, downstream_workflow_uid=wf.uid),
                )

        if downstream_crud.get_active_run(session, wf.uid) is not None:
            msg = (
                f'Downstream workflow {wf.uid} already has an active run. '
                'Wait for it to finish or cancel it before running downstream-builder.'
            )
            raise RuntimeError(msg)

        workspace = Path(wf.workspace_dir)
        ds_run = DownstreamRun(
            workflow_uid=wf.uid,
            project_id=project_id,
            owner_id=owner_id,
            trigger_mode=DownstreamTriggerMode.AGENT_STEP,
            status=DownstreamRunStatus.RUNNING,
            env_hash=compute_env_hash(workspace),
            start_time=utc_now(),
        )
        with committing(session):
            downstream_crud.insert_run(session, ds_run)
            wf.latest_run_uid = ds_run.uid

        available = list_available_inputs(session, project_id)
        graph_file = workspace / 'graph.toml'
        graph_text = graph_file.read_text(encoding='utf-8') if graph_file.is_file() else ''
        prepared_input: Command | dict[str, Any] | None = None
        if not resume_payload:
            prepared_input = prepare_downstream_builder_input(
                history,
                current_message,
                project_path,
                available,
                workflow_uid=str(wf.uid),
                workflow_name=wf.name,
                existing_graph_toml=graph_text,
            )

        context = DownstreamBuilderContext(
            user_id=owner_id,
            language=language,
            project_id=project_id,
            workdir=resolved_project_path,
            agent_run_uid=str(run.uid),
            downstream_workflow_uid=str(wf.uid),
            workspace_path=workspace,
            downstream_run_uid=str(ds_run.uid),
        )
        return context, ds_run.uid, wf.uid, workspace, prepared_input


def _finalize_downstream_step_sync(
    ds_run_uid: uuid.UUID,
    wf_uid: uuid.UUID,
    workspace: Path,
    *,
    cancelled: bool = False,
    error_message: str | None = None,
) -> None:
    with Session(engine) as session, committing(session):
        persisted = finalize_agent_step_run(
            session,
            ds_run_uid,
            workspace,
            cancelled=cancelled,
            error_message=error_message,
        )
        final_status = persisted.status.value if persisted is not None else 'failed'
        final_err = persisted.error_message if persisted is not None else error_message

    publish_downstream_event(
        wf_uid,
        'run_finished',
        {
            'run_uid': str(ds_run_uid),
            'workflow_uid': str(wf_uid),
            'status': final_status,
            'error_message': final_err,
        },
    )
    publish_workspace_changed(wf_uid, compute_workspace_revision(workspace), reason='agent_finished')


async def _run_agent(run_uid: uuid.UUID, language: str | None = None) -> None:
    execution_log = AgentRunLogger('agent', str(run_uid))
    downstream_step_state: tuple[uuid.UUID, uuid.UUID, Path] | None = None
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
            if agent_name in {AgentName.AUTO, AgentName.WORKFLOW_ASSISTANT, AgentName.WORKFLOW_FIXER}:
                target = agent_crud.get_run_target(session, run.uid)
                source_run: WorkflowRun | None = None
                if target is None:
                    if agent_name != AgentName.AUTO:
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

        async with open_checkpointer() as checkpoint:
            spec = AGENTS[route_task]
            graph = spec.factory(checkpoint)
            config = RunnableConfig(
                configurable={
                    'thread_id': checkpoint_thread_id,
                    **({WORKFLOW_INPUT_RUN_KEY: str(run_uid)} if agent_name == AgentName.WORKFLOW_BUILDER else {}),
                },
                recursion_limit=2**31 - 1,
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
                context: (
                    CreateToolContext
                    | ProjectContext
                    | WorkflowAssistantContext
                    | WorkflowFixContext
                    | DownstreamBuilderContext
                ) = CreateToolContext(
                    user_id=owner_id,
                    language=language,
                    skip_search=True,
                    auto_save=True,
                    test_run_id=str(run_uid),
                )
            else:
                if project_id is None:
                    error_message = f'{agent_name.value} requires a project.'
                    raise ValueError(error_message)  # noqa: TRY301
                project_path = Path(get_settings().persistent.storage.STORAGE_PATH) / 'proj' / str(project_id)
                resolved_project_path = str(project_path.resolve().expanduser())
                if agent_name == AgentName.DOWNSTREAM_BUILDER:
                    prepared_bundle = await asyncio.to_thread(
                        _prepare_downstream_builder_run,
                        run_uid=run_uid,
                        owner_id=owner_id,
                        project_id=project_id,
                        project_path=project_path,
                        resolved_project_path=resolved_project_path,
                        language=language,
                        history=history,
                        current_message=current_message,
                        resume_payload=resume_payload,
                    )
                    if prepared_bundle is None:
                        return
                    context, ds_run_uid, ds_wf_uid, ds_workspace, prepared_ds_input = prepared_bundle
                    downstream_step_state = (ds_run_uid, ds_wf_uid, ds_workspace)
                    await asyncio.to_thread(
                        publish_downstream_event,
                        ds_wf_uid,
                        'run_started',
                        {'run_uid': str(ds_run_uid), 'workflow_uid': str(ds_wf_uid)},
                    )
                    if prepared_ds_input is not None:
                        agent_input = prepared_ds_input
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
                elif agent_name == AgentName.WORKFLOW_FIXER:
                    if source_run_uid is None:
                        raise ValueError(MISSING_WORKFLOW_RUN_TARGET_ERROR)  # noqa: TRY301
                    with Session(engine) as session:
                        fix_run = agent_crud.get_run(session, run_uid)
                        source_run = session.get(WorkflowRun, source_run_uid)
                        if fix_run is None or source_run is None:
                            raise ValueError(MISSING_WORKFLOW_RUN_SOURCE_ERROR)  # noqa: TRY301
                        prepared = workflow_fix_service.prepare_workflow_fix(
                            session,
                            fix_run=fix_run,
                            source_run=source_run,
                            project_root=project_path.resolve().expanduser(),
                        )
                    context = WorkflowFixContext(
                        user_id=owner_id,
                        language=language,
                        project_id=project_id,
                        workdir=resolved_project_path,
                        agent_run_uid=str(run_uid),
                        source_run_uid=str(source_run_uid),
                        workflow_uid=str(prepared.workflow_uid),
                        diagnosis_run_uid=str(prepared.diagnosis_run_uid) if prepared.diagnosis_run_uid else None,
                        source_generation=source_generation,
                    )
                    if not resume_payload:
                        fix_messages = history
                        if prepared.diagnosis_report is not None:
                            changed_node_ids = {
                                original_id: editing_id
                                for original_id, editing_id in prepared.node_id_mapping.items()
                                if original_id != editing_id
                            }
                            node_id_mapping_message = ''
                            if changed_node_ids:
                                mapping_lines = '\n'.join(
                                    f'{original_id} -> {editing_id}'
                                    for original_id, editing_id in sorted(changed_node_ids.items())
                                )
                                node_id_mapping_message = (
                                    '<workflow_node_id_mapping>\n'
                                    'The loaded workflow had non-canonical node IDs and was normalized for this editing '
                                    'session. Diagnosis report IDs on the left must be translated to the current panel IDs '
                                    'on the right:\n'
                                    f'{mapping_lines}\n'
                                    '</workflow_node_id_mapping>\n'
                                )
                            diagnosis_message = HumanMessage(
                                content=(
                                    '<workflow_diagnosis_report>\n'
                                    f'{prepared.diagnosis_report}\n'
                                    '</workflow_diagnosis_report>\n'
                                    f'{node_id_mapping_message}'
                                    'Treat this report as guidance. Inspect the currently loaded workflow before deciding '
                                    'which changes, if any, remain necessary.'
                                )
                            )
                            fix_messages = [*history[:-1], diagnosis_message, current_message]
                        if prepared.source_subgraph_path:
                            source_path = prepared.source_subgraph_path
                            root_id = prepared.node_id_mapping.get(source_path[0], source_path[0])
                            fix_messages = [
                                *fix_messages[:-1],
                                HumanMessage(
                                    content=(
                                        '<source_subgraph_path>\n'
                                        f'{[root_id, *source_path[1:]]}\n'
                                        'The selected failed run is a ForEach child. The main template is loaded. '
                                        'Enter this subgraph path to repair its source definition; do not copy '
                                        'bound paths from the child run into the template.\n'
                                        '</source_subgraph_path>'
                                    )
                                ),
                                current_message,
                            ]
                        if attached_node := current_message.additional_kwargs.get('workflow_node'):
                            fix_messages = [
                                *[message for message in fix_messages if message is not current_message],
                                HumanMessage(
                                    content=workflow_fix_service.format_fixer_node_reference(
                                        attached_node, prepared.node_id_mapping
                                    )
                                ),
                                current_message,
                            ]
                        agent_input = {
                            **prepared.state,
                            'messages': fix_messages,
                        }
                else:
                    context = ProjectContext(
                        user_id=owner_id,
                        language=language,
                        project_id=project_id,
                        workdir=resolved_project_path,
                    )

            if agent_name == AgentName.WORKFLOW_BUILDER and not resume_payload and project_path is not None:
                agent_input = prepare_workflow_builder_input(history, current_message, project_path)

            scopes = ProgressScopes()

            async def on_progress(payload: object, namespace: tuple[str, ...]) -> None:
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
                    ds_run_id, ds_wf_id, ds_ws = downstream_step_state
                    await asyncio.to_thread(_finalize_downstream_step_sync, ds_run_id, ds_wf_id, ds_ws, cancelled=True)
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
                agent_service.import_generated_workflows(session, run, execution.values)
                if final_text:
                    agent_service.add_assistant_message(session, run, final_text)
                result, changes = result_payload(run, execution.values, context)

            if downstream_step_state is not None:
                ds_run_id, ds_wf_id, ds_ws = downstream_step_state
                await asyncio.to_thread(_finalize_downstream_step_sync, ds_run_id, ds_wf_id, ds_ws)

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
            ds_run_id, ds_wf_id, ds_ws = downstream_step_state
            await asyncio.to_thread(
                _finalize_downstream_step_sync,
                ds_run_id,
                ds_wf_id,
                ds_ws,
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
