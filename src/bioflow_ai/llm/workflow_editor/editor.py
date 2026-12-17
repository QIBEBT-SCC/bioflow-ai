"""Project-scoped loading and transactional persistence for mixed editor drafts."""

import hashlib
import uuid
from pathlib import Path
from typing import Any, Literal

import orjson
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, Overwrite
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from bioflow_ai.crud import project_workflow
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.context import WorkflowEditorContext
from bioflow_ai.llm.states import WorkflowDraft
from bioflow_ai.llm.workflow_editor.drafts import next_draft_id, snapshot_active_workflow
from bioflow_ai.llm.workflow_editor.graphs import workflow_document
from bioflow_ai.llm.workflow_editor.loading import load_workflow_draft
from bioflow_ai.llm.workflow_editor.messages import format_saved_workflows
from bioflow_ai.llm.workflow_editor.persistence import new_workflow
from bioflow_ai.llm.workflow_editor.restore import restore_workflow_definition
from bioflow_ai.llm.workflow_editor.serialization import to_execution_scope
from bioflow_ai.models.workflow import ProjectWorkflow, Workflow
from bioflow_ai.schemas.workflow_config import WorkflowType
from bioflow_ai.services.workflow.catalog import index_edited_workflows
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.utils.system import utc_now


class OpenWorkflow(BaseModel):
    """Load a project template. Use copy_name only to create a separate copy."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    workflow_uid: uuid.UUID
    copy_name: str | None = Field(default=None, min_length=1)


class FinishEdit(BaseModel):
    """Save changed drafts together or explicitly discard drafts when no edit is needed."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    mode: Literal['save', 'no_change'] = 'save'
    summary: str = Field(min_length=1, description='Explain changes and verification, or why no edit is needed.')


def _digest(data: Any) -> str:
    return hashlib.sha256(orjson.dumps(data, option=orjson.OPT_SORT_KEYS)).hexdigest()


def _version(workflow: Workflow) -> str:
    return _digest(
        [workflow.name, workflow.description, int(workflow.execution_scope), workflow.workflow.model_dump(mode='json')]
    )


def _template(session: Session, context: WorkflowEditorContext, uid: uuid.UUID, *, lock: bool) -> Workflow:
    link = project_workflow.get(session, context.project_id, uid, lock=lock)
    workflow = session.get(Workflow, uid, with_for_update=lock) if link else None
    if (
        workflow is None
        or workflow.wf_type != WorkflowType.TEMPLATE
        or (workflow.owner_id != context.user_id and (lock or not workflow.public))
    ):
        msg = 'Template unavailable or not editable in this project.'
        raise ValueError(msg)
    return workflow


def open_workflow(params: OpenWorkflow, runtime: ToolRuntime[WorkflowEditorContext]) -> Command:
    """Open an existing template once, or explicitly make an independent draft."""
    state = runtime.state
    drafts = snapshot_active_workflow(state)
    originals = dict(state.get('editor_originals', {}))
    uid = str(params.workflow_uid)
    draft_id = next_draft_id(drafts) if params.copy_name else uid
    if params.copy_name and any(
        draft.name.strip().casefold() == params.copy_name.strip().casefold() for draft in drafts.values()
    ):
        msg = 'A draft with that name already exists. Switch to it or choose a unique copy_name.'
        raise ValueError(msg)
    if draft_id not in drafts:
        with Session(engine) as session:
            workflow = _template(session, runtime.context, params.workflow_uid, lock=False)
            if workflow.owner_id != runtime.context.user_id and not params.copy_name:
                msg = 'This template belongs to another user. Ask before creating a named copy.'
                raise ValueError(msg)
            loaded = load_workflow_draft(
                workflow.workflow,
                name=params.copy_name or workflow.name,
                description=workflow.description,
                execution_scope=workflow.execution_scope,
                session=session,
            )
            draft = loaded.draft.model_copy(update={'draft_id': draft_id})
            drafts[draft_id] = draft
            if not params.copy_name:
                originals[uid] = {
                    'version': _version(workflow),
                    'draft': _digest(draft.model_dump(mode='json', exclude={'next_node_index'})),
                    'panel': _digest(draft.model_dump(mode='json', include={'nodes', 'edges', 'interface'})),
                    'mapping': loaded.node_id_mapping,
                }
    draft = drafts[draft_id]
    mapping = originals.get(draft_id, {}).get('mapping', {})
    translated = {key: value for key, value in mapping.items() if key != value}
    text = f'Opened {draft.name} ({draft_id}). Original to panel node IDs (changes only): {translated}'
    return Command(
        update={
            'workflow_drafts': drafts,
            'active_workflow_id': draft_id,
            'editor_originals': originals,
            'exist_nodes': Overwrite(draft.nodes),
            'exist_edges': Overwrite(draft.edges),
            'next_node_index': draft.next_node_index,
            'messages': [ToolMessage(content=text, tool_call_id=runtime.tool_call_id)],
        }
    )


async def _persist(
    session: Session,
    context: WorkflowEditorContext,
    drafts: dict[str, WorkflowDraft],
    originals: dict[str, dict[str, Any]],
) -> tuple[list[Workflow], list[Workflow]]:
    created: list[Workflow] = []
    changed: list[Workflow] = []
    renamed: list[Workflow] = []
    redescribed: list[Workflow] = []
    now = utc_now()
    # Acquire locks in stable order even when two users opened their drafts in opposite order.
    names: set[str] = set()
    for key in sorted(drafts):
        draft = drafts[key]
        baseline = originals.get(key)
        if baseline:
            if baseline['draft'] == _digest(draft.model_dump(mode='json', exclude={'next_node_index'})):
                continue
            workflow = _template(session, context, uuid.UUID(key), lock=True)
            if _version(workflow) != baseline['version']:
                msg = f'Template {key} changed after opening. Discard the stale draft and load it again.'
                raise ValueError(msg)
            graph = workflow.workflow
            if _digest(draft.model_dump(mode='json', include={'nodes', 'edges', 'interface'})) != baseline['panel']:
                graph, _ = restore_workflow_definition(draft.nodes, draft.edges, workflow.workflow, baseline['mapping'])
            if workflow.description != draft.description:
                redescribed.append(workflow)
            elif workflow.name != draft.name:
                renamed.append(workflow)
            workflow.name = draft.name
            workflow.description = draft.description
            workflow.execution_scope = to_execution_scope(draft.execution_scope)
            workflow.workflow = graph
            if _version(workflow) == baseline['version']:
                continue
            changed.append(workflow)
        else:
            name = ' '.join(draft.name.split()).casefold()
            if not name or name in names:
                msg = 'New drafts require unique non-empty names.'
                raise ValueError(msg)
            names.add(name)
            workflow = new_workflow(draft, context.user_id, now)
            created.append(workflow)
        state = {
            'active_workflow_id': key,
            'workflow_drafts': drafts,
            'editor_originals': originals,
            'exist_nodes': draft.nodes,
            'exist_edges': draft.edges,
        }
        result = validate_workflow(
            workflow_document(state, graph=workflow.workflow, project_id=context.project_id, fresh=True)
        )
        if not result.valid:
            msg = f'{key} ({draft.name}): {result.message}'
            raise ValueError(msg)
    if not created and not changed:
        msg = 'No changes. Use mode="no_change" if finished.'
        raise ValueError(msg)
    session.add_all(created)
    session.flush()
    for workflow in created:
        session.add(ProjectWorkflow(project_id=context.project_id, workflow_uid=workflow.uid))
    session.flush()
    await index_edited_workflows(created, renamed, redescribed)
    return created, changed


async def finish_edit(params: FinishEdit, runtime: ToolRuntime[WorkflowEditorContext]) -> Command:
    """Commit one batch, keeping the drafts available on validation or conflict errors."""
    state = runtime.state
    update: dict[str, Any] = {
        'edit_completed': True,
        'updated': True,
        'active_workflow_id': None,
        'workflow_drafts': {},
        'editor_originals': {},
        'exist_nodes': Overwrite([]),
        'exist_edges': Overwrite([]),
        'next_node_index': 1,
    }
    text = 'Discarded drafts. No templates saved.'
    if params.mode == 'save':
        drafts = snapshot_active_workflow(state)
        with Session(engine, expire_on_commit=False) as session, session.begin():
            created, changed = await _persist(session, runtime.context, drafts, state.get('editor_originals', {}))
            text = format_saved_workflows([*created, *changed])
        update['workflow_uids'] = [item.uid for item in created]
        update['changed_workflow_uids'] = list(
            dict.fromkeys([*state.get('changed_workflow_uids', []), *[str(item.uid) for item in changed]])
        )
        context = runtime.context
        relative = Path('edits') / str(uuid.UUID(context.agent_run_uid)) / 'UPDATE.md'
        report = Path(context.workdir) / relative
        try:
            report.parent.mkdir(parents=True, exist_ok=True)
            with report.open('a', encoding='utf-8') as output:
                output.write(f'{text}\n\n{params.summary.strip()}\n\n')
            update['update_path'] = relative.as_posix()
        except OSError:
            text += '\nTemplates saved but UPDATE.md could not be written.'
    return Command(update={**update, 'messages': [ToolMessage(content=text, tool_call_id=runtime.tool_call_id)]})
