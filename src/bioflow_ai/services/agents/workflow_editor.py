"""Assemble project documents and page-specific evidence for one editor request."""

import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session

from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.crud.agent import editor_target
from bioflow_ai.llm.context import WorkflowEditorContext
from bioflow_ai.models.agent import AgentRun
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.services.agents.project_documents import PLAN_FILENAME, SAMPLES_FILENAME
from bioflow_ai.services.workflow.diagnosis import load_latest_diagnosis_report

SOURCE_PATH_NOT_FOUND_ERROR = 'The source batch subgraph no longer matches the current project workflow.'


def resolve_root_run(session: Session, source_run: WorkflowRun) -> tuple[WorkflowRun, list[str]]:
    """Resolve a ForEach invocation to its parent workflow and embedded path."""
    root_run = source_run
    source_subgraph_path: list[str] = []
    if source_run.parent_node_uid is not None:
        parent_node = node_run_crud.get(session, source_run.parent_node_uid)
        parent_run = run_crud.get(session, parent_node.run_uid) if parent_node else None
        if parent_node is None or parent_run is None or parent_node.node_type != 'foreach':
            raise ValueError(SOURCE_PATH_NOT_FOUND_ERROR)
        root_run = parent_run
        runtime_id = parent_node.definition_node_id
        source_subgraph_path = (
            [unquote(part) for part in runtime_id.removeprefix('@subgraph/').split('/')]
            if runtime_id.startswith('@subgraph/')
            else [runtime_id]
        )
    return root_run, source_subgraph_path


def prepare_editor(
    session: Session,
    run: AgentRun,
    source_uid: uuid.UUID | None,
    project_root: Path,
    language: str | None,
    history: list[BaseMessage],
    current: HumanMessage,
    *,
    resumed: bool,
    workflow_uid: uuid.UUID | None = None,
) -> tuple[WorkflowEditorContext, dict[str, Any] | None]:
    """Keep run evidence separate from the live workflow opened by the editor."""
    if run.project_id is None:
        msg = 'Editor requires a project.'
        raise ValueError(msg)
    uid = workflow_uid or editor_target(session, run.uid)
    path: list[str] = []
    source = session.get(WorkflowRun, source_uid) if source_uid else None
    if source_uid and (source is None or source.project_id != run.project_id):
        msg = 'The selected run is no longer available.'
        raise ValueError(msg)
    if source:
        workflow, path = resolve_root_run(session, source)
        uid = workflow.workflow_uid
    context = WorkflowEditorContext(
        user_id=run.agent_session.owner_id,
        language=language,
        project_id=run.project_id,
        workdir=str(project_root),
        agent_run_uid=str(run.uid),
        workflow_uid=str(uid) if uid else None,
        source_run_uid=str(source_uid) if source_uid else None,
        source_generation=source.generation if source else None,
    )
    if resumed:
        return context, None
    sections = [f'Current page workflow_uid: {uid or "(none)"}']
    if source:
        sections.append(f'source_run_uid: {source.uid}, generation: {source.generation}, source_subgraph_path: {path}')
        report = load_latest_diagnosis_report(
            session, session_uid=run.session_uid, source_run_uid=source.uid, project_root=project_root
        )
        if report:
            sections.append(f'<workflow_diagnosis_report>\n{report.content}\n</workflow_diagnosis_report>')
    for filename, tag in [(SAMPLES_FILENAME, 'SampleInfo'), (PLAN_FILENAME, 'Plan')]:
        file = project_root / filename
        if file.is_file():
            sections.append(f'<{tag}>\n{file.read_text(encoding="utf-8")}\n</{tag}>')
    return context, {
        'messages': [*[m for m in history if m is not current], AIMessage(content='\n'.join(sections)), current]
    }
