# ruff: noqa: RUF001
"""Prepare inputs and manage the shared downstream-builder run lifecycle."""

import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session

import bioflow_ai.crud.agent as agent_crud
import bioflow_ai.crud.downstream as downstream_crud
from bioflow_ai.downstream_runtime.fingerprint import compute_env_hash, compute_workspace_revision
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.context import DownstreamBuilderContext
from bioflow_ai.models.agent import AgentRunDownstreamTarget
from bioflow_ai.models.downstream import DownstreamRun
from bioflow_ai.models.user import User
from bioflow_ai.schemas.downstream import (
    AvailableInputsResponse,
    DownstreamRunStatus,
    DownstreamTriggerMode,
    DownstreamWorkflowCreate,
)
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.agents.project_documents import PLAN_FILENAME, SAMPLES_FILENAME
from bioflow_ai.services.downstream import workflow as downstream_service
from bioflow_ai.services.downstream.events import publish_downstream_event, publish_workspace_changed
from bioflow_ai.services.downstream.execution import finalize_agent_step_run
from bioflow_ai.services.downstream.workspace import list_available_inputs
from bioflow_ai.utils.system import utc_now

DOWNSTREAM_BUILD_REQUEST = 'Now build, run, and verify the downstream analysis workflow in /workspace.'

MISSING_UPSTREAM_OUTPUTS_ZH = (
    '当前项目尚未产出可用于下游分析的动态结果（`sample_mark` 样本集合或已落盘的 `project_mark` 文件）。'
    '请先构建并运行上游工作流产出结果文件后，再开始下游统计分析与可视化。'
)
MISSING_UPSTREAM_OUTPUTS_EN = (
    'This project does not yet have any materialized upstream dynamic outputs '
    '(`sample_mark` collections or non-prefix `project_mark` files). '
    'Please run an upstream workflow first, then start downstream statistical analysis and visualization.'
)


def has_upstream_dynamic_outputs(session: Session, project_id: int) -> bool:
    """Return whether the project has at least one materialized ``sample_mark`` or ``project_mark``."""
    available = list_available_inputs(session, project_id)
    return bool(available.sample_collections or available.project_marks)


def missing_upstream_outputs_message(language: str | None) -> str:
    """Return a localized message guiding the user to run an upstream workflow first."""
    is_en = (language or '').strip().lower() == 'en'
    return MISSING_UPSTREAM_OUTPUTS_EN if is_en else MISSING_UPSTREAM_OUTPUTS_ZH


def format_available_inputs_block(available: AvailableInputsResponse) -> str:
    """Format available ``data/`` inputs concisely for the ``downstream-builder`` prompt."""
    lines: list[str] = ['### Dynamic sample_mark collections (mounted under `data/collections/`)']
    if available.sample_collections:
        lines.extend(
            f'- `mark_name="{col.mark_name}"` -> `{col.rel_path}` ({col.sample_count} samples)'
            for col in available.sample_collections
        )
    else:
        lines.append('- (none)')

    lines.append('')
    lines.append('### Dynamic project_mark files/dirs (mounted under `data/project_marks/`)')
    if available.project_marks:
        for mark in available.project_marks:
            desc = f' — {mark.description}' if mark.description else ''
            kind_tag = 'dir' if mark.is_dir else 'file'
            lines.append(f'- `keyword="proj:{mark.keyword}"` ({kind_tag}) -> `{mark.rel_path}`{desc}')
    else:
        lines.append('- (none)')

    lines.append('')
    lines.append('### Static project_files (mounted on demand under `data/project_files/` when referenced)')
    if available.project_files:
        for file_item in available.project_files:
            desc = f' — {file_item.description}' if file_item.description else ''
            kind_tag = 'dir' if file_item.is_dir else 'file'
            lines.append(f'- `keyword="proj:{file_item.keyword}"` ({kind_tag}) -> `{file_item.rel_path}`{desc}')
    else:
        lines.append('- (none)')

    return '\n'.join(lines)


def prepare_downstream_builder_input(
    history: list[BaseMessage],
    current_message: HumanMessage,
    project_root: Path,
    available: AvailableInputsResponse,
    *,
    workflow_uid: str,
    workflow_name: str,
    existing_graph_toml: str = '',
) -> dict[str, Any]:
    """Keep session history and inject ``SAMPLES.md``, ``PLAN.md``, and ``data/`` inventory."""
    previous = [message for message in history if message is not current_message]
    context_sections: list[str] = []

    samples_path = project_root / SAMPLES_FILENAME
    if samples_path.is_file():
        samples_text = samples_path.read_text(encoding='utf-8').strip()
        if samples_text:
            context_sections.append(f'<SampleInfo>\n{samples_text}\n</SampleInfo>')

    plan_path = project_root / PLAN_FILENAME
    if plan_path.is_file():
        plan_text = plan_path.read_text(encoding='utf-8').strip()
        if plan_text:
            context_sections.append(f'<Plan>\n{plan_text}\n</Plan>')

    context_sections.append(
        f'<AvailableDownstreamInputs>\n{format_available_inputs_block(available)}\n</AvailableDownstreamInputs>'
    )
    graph_preview = existing_graph_toml.strip() or '(empty)'
    context_sections.append(
        '<DownstreamWorkspaceInfo>\n'
        f'workflow_uid: {workflow_uid}\n'
        f'workflow_name: {workflow_name}\n'
        f'current_graph_toml:\n```toml\n{graph_preview}\n```\n'
        '</DownstreamWorkspaceInfo>'
    )

    handoff_messages: list[BaseMessage] = [
        AIMessage(
            content=(
                '[Process collapsed]\n'
                'Downstream analysis workspace context and available upstream outputs:\n'
                + '\n\n'.join(context_sections)
            )
        ),
        current_message or HumanMessage(content=DOWNSTREAM_BUILD_REQUEST),
    ]
    return {'messages': [*previous, *handoff_messages]}


def prepare_downstream_builder_run(
    *,
    run_uid: uuid.UUID,
    owner_id: int,
    project_id: int,
    project_path: Path,
    language: str | None,
    history: list[BaseMessage],
    current_message: HumanMessage,
    resumed: bool = False,
    downstream_workflow_uid: uuid.UUID | None = None,
    step_uid: uuid.UUID | None = None,
) -> tuple[DownstreamBuilderContext, dict[str, Any] | None] | None:
    """Prepare one interactive run. A replay of the same agent or tool call reuses its running step."""
    step_uid = step_uid or run_uid
    with Session(engine) as session:
        run = agent_crud.get_run(session, run_uid)
        if run is None:
            return None
        selected = agent_crud.get_run_downstream_target(session, run.uid)
        if downstream_workflow_uid is None:
            target = selected or agent_crud.get_latest_session_downstream_target(session, run.session_uid)
            if target:
                downstream_workflow_uid = target.downstream_workflow_uid
        if downstream_workflow_uid is None:
            wf_name = (run.agent_session.title or '').strip() or 'Downstream Analysis'
            detail = downstream_service.create_workflow(
                session, project_id, owner_id, DownstreamWorkflowCreate(name=wf_name[:200], init_env=True)
            )
            downstream_workflow_uid = detail.uid

        wf = downstream_crud.get_project_workflow(session, project_id, downstream_workflow_uid)
        if wf is None or (wf.owner_id != owner_id and session.get_one(User, owner_id).role != UserRole.ADMIN):
            msg = 'Downstream workflow not found.'
            raise ValueError(msg)
        workspace = Path(wf.workspace_dir)
        context = DownstreamBuilderContext(
            user_id=owner_id,
            language=language,
            project_id=project_id,
            workdir=str(project_path.resolve()),
            agent_run_uid=str(run.uid),
            downstream_workflow_uid=str(wf.uid),
            workspace_path=workspace,
            downstream_run_uid=str(step_uid),
        )
        active = downstream_crud.get_active_run(session, wf.uid)
        if active:
            if active.uid == step_uid:
                return context, None
            msg = f'Downstream workflow {wf.uid} already has an active run. Wait for it to finish.'
            raise RuntimeError(msg)

        prepared_input = None
        if not resumed:
            graph_file = workspace / 'graph.toml'
            prepared_input = prepare_downstream_builder_input(
                history,
                current_message,
                project_path,
                list_available_inputs(session, project_id),
                workflow_uid=str(wf.uid),
                workflow_name=wf.name,
                existing_graph_toml=graph_file.read_text(encoding='utf-8') if graph_file.is_file() else '',
            )
        ds_run = DownstreamRun(
            uid=step_uid,
            workflow_uid=wf.uid,
            project_id=project_id,
            owner_id=owner_id,
            trigger_mode=DownstreamTriggerMode.AGENT_STEP,
            status=DownstreamRunStatus.RUNNING,
            env_hash=compute_env_hash(workspace),
            start_time=utc_now(),
        )
        with committing(session):
            if selected is None:
                agent_crud.insert_run_downstream_target(
                    session, AgentRunDownstreamTarget(agent_run_uid=run.uid, downstream_workflow_uid=wf.uid)
                )
            downstream_crud.insert_run(session, ds_run)
            wf.latest_run_uid = step_uid

    publish_downstream_event(
        downstream_workflow_uid, 'run_started', {'run_uid': str(step_uid), 'workflow_uid': str(downstream_workflow_uid)}
    )
    return context, prepared_input


def finalize_downstream_step(
    context: DownstreamBuilderContext, *, cancelled: bool = False, error_message: str | None = None
) -> dict[str, Any]:
    """Settle the step and report exactly the outcome published to downstream subscribers."""
    wf_uid = uuid.UUID(context.downstream_workflow_uid)
    workspace = context.workspace_path
    with Session(engine) as session, committing(session):
        persisted = finalize_agent_step_run(
            session, uuid.UUID(context.downstream_run_uid), workspace, cancelled=cancelled, error_message=error_message
        )
        result = {
            'run_uid': context.downstream_run_uid,
            'workflow_uid': context.downstream_workflow_uid,
            'status': persisted.status.value if persisted else 'failed',
            'error_message': persisted.error_message if persisted else error_message or 'Downstream run missing.',
        }
    publish_downstream_event(wf_uid, 'run_finished', result)
    publish_workspace_changed(wf_uid, compute_workspace_revision(workspace), reason='agent_finished')
    return result
