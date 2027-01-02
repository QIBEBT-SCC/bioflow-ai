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
from bioflow_ai.llm.middleware.frontend_progress import SUBJECT_KEY
from bioflow_ai.llm.states import WorkflowDraft
from bioflow_ai.llm.workflow_editor.drafts import next_draft_id, snapshot_active_workflow
from bioflow_ai.llm.workflow_editor.graphs import workflow_document
from bioflow_ai.llm.workflow_editor.loading import load_workflow_draft
from bioflow_ai.llm.workflow_editor.messages import format_saved_workflows
from bioflow_ai.llm.workflow_editor.persistence import new_workflow
from bioflow_ai.llm.workflow_editor.restore import restore_workflow_definition
from bioflow_ai.llm.workflow_editor.serialization import to_execution_scope
from bioflow_ai.models.project import Project
from bioflow_ai.models.workflow import ProjectWorkflow
from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.services.workflow.validation.resolution import extract_draft_marks
from bioflow_ai.utils.system import utc_now


class FinishEdit(BaseModel):
    """Save all edited workflows together or discard pending changes with no_change."""

    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    mode: Literal['save', 'no_change'] = 'save'
    summary: str = Field(min_length=1, description='Explain changes and verification, or why no edit is needed.')


def _digest(data: Any) -> str:
    return hashlib.sha256(orjson.dumps(data, option=orjson.OPT_SORT_KEYS)).hexdigest()


def _version(workflow: ProjectWorkflow) -> str:
    return _digest(
        [
            workflow.revision,
            workflow.name,
            workflow.description,
            int(workflow.execution_scope),
            workflow.workflow.model_dump(mode='json'),
        ]
    )


def _project_flow(session: Session, context: WorkflowEditorContext, uid: uuid.UUID, *, lock: bool) -> ProjectWorkflow:
    workflow = project_workflow.get(session, context.project_id, uid, lock=lock)
    if workflow is None:
        msg = 'Workflow unavailable in this project.'
        raise ValueError(msg)
    return workflow


def open_workflow(
    workflow_uid: str, runtime: ToolRuntime[WorkflowEditorContext], *, copy_name: str | None = None
) -> Command:
    """Open an existing workflow once, or explicitly make an independent draft."""
    state = runtime.state
    drafts = snapshot_active_workflow(state)
    originals = dict(state.get('editor_originals', {}))
    # An existing panel can have a temporary ID. Only saved sources need a database UID.
    uid = workflow_uid
    if copy_name or uid not in drafts:
        try:
            uid = str(uuid.UUID(workflow_uid))
        except ValueError as error:
            msg = 'Unknown workflow ID. Use list to find saved and open workflows.'
            raise ValueError(msg) from error
    draft_id = next_draft_id(drafts) if copy_name else uid
    if copy_name and any(draft.name.strip().casefold() == copy_name.strip().casefold() for draft in drafts.values()):
        msg = 'A workflow with that name is already open. Switch to it or choose a unique copy_name.'
        raise ValueError(msg)
    if draft_id not in drafts:
        with Session(engine) as session:
            workflow = _project_flow(session, runtime.context, uuid.UUID(uid), lock=False)
            loaded = load_workflow_draft(
                workflow.workflow,
                name=copy_name or workflow.name,
                description=workflow.description,
                execution_scope=workflow.execution_scope,
                session=session,
            )
            draft = loaded.draft.model_copy(update={'draft_id': draft_id})
            drafts[draft_id] = draft
            originals[draft_id] = {
                'draft': _digest(draft.model_dump(mode='json', exclude={'next_node_index'})),
                'panel': _digest(draft.model_dump(mode='json', include={'nodes', 'edges', 'interface'})),
                'mapping': loaded.node_id_mapping,
            }
            if copy_name:
                originals[draft_id]['snapshot'] = workflow.workflow.model_dump(mode='json')
            else:
                originals[draft_id]['version'] = _version(workflow)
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
            'messages': [
                ToolMessage(
                    content=text,
                    tool_call_id=runtime.tool_call_id,
                    artifact={SUBJECT_KEY: draft.name},
                )
            ],
        }
    )


def _edited_graph(draft: WorkflowDraft, original: WorkflowDefinition, baseline: dict[str, Any]) -> WorkflowDefinition:
    if _digest(draft.model_dump(mode='json', include={'nodes', 'edges', 'interface'})) == baseline['panel']:
        return original
    return restore_workflow_definition(draft.nodes, draft.edges, original, baseline['mapping'])[0]


async def _persist(
    session: Session,
    context: WorkflowEditorContext,
    drafts: dict[str, WorkflowDraft],
    originals: dict[str, dict[str, Any]],
) -> tuple[list[ProjectWorkflow], list[ProjectWorkflow]]:
    created: list[ProjectWorkflow] = []
    changed: list[ProjectWorkflow] = []
    now = utc_now()
    # Acquire locks in stable order even when two users opened their drafts in opposite order.
    session.get(Project, context.project_id, with_for_update=True)
    names: set[str] = set()
    declared: set[str] = set()
    for key in sorted(drafts):
        draft = drafts[key]
        baseline = originals.get(key)
        if baseline and 'version' in baseline:
            if baseline['draft'] == _digest(draft.model_dump(mode='json', exclude={'next_node_index'})):
                continue
            workflow = _project_flow(session, context, uuid.UUID(key), lock=True)
            if _version(workflow) != baseline['version']:
                msg = f'Workflow {key} changed after opening. Use discard, then open to reload it.'
                raise ValueError(msg)
            workflow.name = draft.name
            workflow.description = draft.description
            workflow.execution_scope = to_execution_scope(draft.execution_scope)
            workflow.workflow = _edited_graph(draft, workflow.workflow, baseline)
            if _version(workflow) == baseline['version']:
                continue
            changed.append(workflow)
        else:
            name = ' '.join(draft.name.split()).casefold()
            if not name or name in names:
                msg = 'New workflows require unique non-empty names.'
                raise ValueError(msg)
            names.add(name)
            snapshot = WorkflowDefinition.model_validate(baseline['snapshot']) if baseline else None
            graph = _edited_graph(draft, snapshot, baseline) if snapshot and baseline else None
            workflow = new_workflow(draft, context.project_id, now, graph)
            created.append(workflow)
        marks = extract_draft_marks([workflow.workflow])
        if duplicates := declared & marks:
            msg = f'Multiple workflows declare {sorted(duplicates)}'
            raise ValueError(msg)
        declared.update(marks)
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
    text = 'Discarded pending changes. No workflows saved.'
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
            text += '\nWorkflows saved but UPDATE.md could not be written.'
    return Command(update={**update, 'messages': [ToolMessage(content=text, tool_call_id=runtime.tool_call_id)]})
