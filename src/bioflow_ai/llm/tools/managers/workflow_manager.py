import asyncio
import uuid
from typing import Any, Literal, cast

import orjson
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, Overwrite
from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.llm.context import ProjectContext, WorkflowAssistantContext, WorkflowEditorContext
from bioflow_ai.llm.middleware.frontend_progress import SUBJECT_KEY, node_card_title
from bioflow_ai.llm.states import BuildEdge, BuildNode
from bioflow_ai.llm.tools.managers.actions import parse_action
from bioflow_ai.llm.tools.node_memory import node_memory_hint
from bioflow_ai.llm.tools.workflow_diagnosis import project_definition
from bioflow_ai.llm.workflow_editor.drafts import (
    WorkflowScope,
    build_workflow_draft,
    get_workflow_drafts,
    next_draft_id,
    snapshot_active_workflow,
)
from bioflow_ai.llm.workflow_editor.editor import FinishEdit, finish_edit, open_workflow
from bioflow_ai.llm.workflow_editor.graphs import workflow_document
from bioflow_ai.llm.workflow_editor.node_ids import remove_node_from_build_graph
from bioflow_ai.llm.workflow_editor.subgraphs import INPUT_NODE_ID
from bioflow_ai.services.workflow.ports import effective_nodes
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.utils.formatters import node_formatter


class WorkflowPage(BaseModel):
    model_config = ConfigDict(extra='forbid')
    offset: int = Field(0, ge=0, description='Continue at next_offset')
    limit: int = Field(20, ge=1, le=100, description='Page size, 1 to 100')


class WorkflowView(WorkflowPage):
    subgraph_path: list[str] | None = Field(None, description='Nested subgraph IDs')
    node_id: str | None = Field(None, min_length=1, description='Optional local node to focus on')
    upstream_depth: int = Field(0, ge=0, description='Upstream hops from node_id')


class NodeDetail(BaseModel, extra='forbid'):
    node_id: str = Field(min_length=1, description='Local node ID in the selected graph')
    subgraph_path: list[str] | None = Field(None, description='Nested subgraph IDs')


class SavedWorkflow(WorkflowView):
    workflow_uid: str = Field(min_length=1, description='Saved project workflow UID')


class SavedNode(NodeDetail):
    workflow_uid: str = Field(min_length=1, description='Saved project workflow UID')


class EditorView(WorkflowView):
    """Use {} for the active panel. Filters and pagination apply only to saved workflows."""

    workflow_uid: str | None = Field(None, min_length=1, description='Supply a UID to read the saved version')


class EditorNode(NodeDetail):
    """Omit workflow_uid for a panel node. Use subgraph_path only with a saved workflow UID."""

    workflow_uid: str | None = Field(None, min_length=1, description='Supply a UID to read the saved version')


class WorkflowRef(BaseModel):
    model_config = ConfigDict(extra='forbid')
    workflow_uid: str = Field(min_length=1, description='Saved workflow UID or temporary ID shown by list')


class CopyWorkflow(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    workflow_uid: uuid.UUID = Field(description='UID of the saved project workflow to copy')
    copy_name: str = Field(min_length=1, description='Name of the independent copy')


class ViewNodeSchema(BaseModel, extra='forbid'):
    node_id: str = Field(min_length=1, description='Node ID on the active panel')


class DeleteNodeSchema(BaseModel):
    """Remove existing node from the panel."""

    node_id: str = Field(description='Node ID to be deleted')


class FixEdgeItem(BaseModel):
    source_node: str = Field(description='ID of the existing node that produces the data')
    source_handle: str = Field(description='Output handle name on the source node')
    target_node: str = Field(description='ID of the existing node that consumes the data')
    target_handle: str = Field(description='Input handle name on the target node')


class PatchEdgesSchema(BaseModel, extra='forbid'):
    """Remove exact edges and add new edges in a single validated edit."""

    remove: list[FixEdgeItem] = Field(default_factory=list)
    add: list[FixEdgeItem] = Field(default_factory=list)


class FixEdgeSchema(BaseModel):
    """Replace ALL orphan edges with the provided complete edge list in one call."""

    edges: list[FixEdgeItem] = Field(description='Complete list of edges to install in place of the orphan edges')
    replace_all: bool = Field(
        default=False,
        description='Set true only when replacing the active workflow complete edge set, including valid edges.',
    )


class CreateWorkflowSchema(BaseModel):
    """Create a new workflow and switch the current panel to it."""

    name: str = Field(description="Workflow name, brief description of this workflow's tasks in English")
    description: str = Field(
        description='Description of the workflow, including the primary functions and the principal tools utilized.'
    )
    execution_scope: Literal['sample_level', 'project_level'] = Field(
        description=(
            'Workflow execution scope. Use "sample_level" for workflows run once per sample; '
            'use "project_level" for preparatory or aggregation workflows run once globally for the project.'
        )
    )


class UpdateWorkflowMetadataSchema(BaseModel):
    """Update the active workflow name and/or description."""

    name: str | None = Field(default=None, description='New workflow name')
    description: str | None = Field(default=None, description='New workflow description')
    execution_scope: Literal['sample_level', 'project_level'] | None = Field(
        default=None,
        description='New workflow execution scope: "sample_level" or "project_level"',
    )


PROJECT_READS = {
    'list': WorkflowPage,
    'view_workflow': SavedWorkflow,
    'view_node': SavedNode,
}
PANEL_ACTIONS: dict[str, type[BaseModel] | None] = {
    'view_workflow': None,
    'view_node': ViewNodeSchema,
    'delete_node': DeleteNodeSchema,
    'fix_edge': FixEdgeSchema,
    'patch_edges': PatchEdgesSchema,
}
VALID_OPERATES: dict[str, type[BaseModel] | None] = {
    **PANEL_ACTIONS,
    'list': WorkflowPage,
    'view_workflow': EditorView,
    'view_node': EditorNode,
    'create': CreateWorkflowSchema,
    'open': WorkflowRef,
    'copy': CopyWorkflow,
    'discard': WorkflowRef,
    'update': UpdateWorkflowMetadataSchema,
    'save': FinishEdit,
}


def _message(
    runtime: ToolRuntime[ProjectContext],
    content: str,
    *,
    artifact: dict[str, Any] | None = None,
) -> Command:
    return Command(
        update={
            'messages': [
                ToolMessage(
                    content=content,
                    tool_call_id=runtime.tool_call_id,
                    **({'artifact': artifact} if artifact else {}),
                )
            ]
        }
    )


@tool
async def workflow_manager(action: str, params: dict[str, Any], runtime: ToolRuntime[ProjectContext]) -> Command:
    """Inspect saved project workflows or work on the active panel. Use help for one action's parameters."""
    context = runtime.context
    if isinstance(context, WorkflowAssistantContext):
        allowed = PROJECT_READS
    elif isinstance(context, WorkflowEditorContext) and not context.subgraph_only:
        allowed = VALID_OPERATES
    else:
        allowed = PANEL_ACTIONS
    query = parse_action(action, params, allowed, runtime.tool_call_id)
    if isinstance(query, Command):
        return query
    if isinstance(query, (EditorView, EditorNode)) and query.workflow_uid is None:
        if query.model_fields_set - {'workflow_uid', 'node_id'} or (isinstance(query, EditorView) and query.node_id):
            return _message(
                runtime,
                'For the active panel use view_workflow with {} or view_node with node_id. Filters require workflow_uid.',
            )
    elif action in PROJECT_READS and isinstance(context, (WorkflowEditorContext, WorkflowAssistantContext)) and query:
        result = await asyncio.to_thread(project_definition, context, action, **query.model_dump())
        if action == 'list' and isinstance(context, WorkflowEditorContext):
            result['active_workflow_id'] = runtime.state.get('active_workflow_id')
            result['open_workflows'] = [
                {'workflow_uid': key, 'name': item.name, 'execution_scope': item.execution_scope}
                for key, item in get_workflow_drafts(runtime.state).items()
            ]
        artifact: dict[str, Any] | None = None
        if action == 'view_node' and isinstance(result.get('nodes'), list) and result['nodes']:
            title = node_card_title(result['nodes'][0])
            if title:
                artifact = {SUBJECT_KEY: title}
        return _message(runtime, orjson.dumps(result).decode(), artifact=artifact)
    if runtime.state.get('subgraph_stack') and action not in PANEL_ACTIONS:
        return _message(runtime, 'Return to the main panel with subgraph_node_manager save or cancel first.')
    if (
        action in PANEL_ACTIONS
        and isinstance(context, WorkflowEditorContext)
        and not runtime.state.get('active_workflow_id')
        and not context.subgraph_only
    ):
        return _message(runtime, 'Open or create a workflow first.')
    if action == 'view_workflow':
        return _view_workflow(runtime)
    if isinstance(query, (ViewNodeSchema, EditorNode)):
        return _view_node(query.node_id, runtime)
    if isinstance(query, DeleteNodeSchema):
        if query.node_id == INPUT_NODE_ID:
            return _message(runtime, 'The virtual subgraph input cannot be deleted.')
        return _delete_node(query.node_id, runtime)
    if isinstance(query, (FixEdgeSchema, PatchEdgesSchema)):
        return _fix_edge(query, runtime)
    if isinstance(query, CreateWorkflowSchema):
        return _create_workflow(query.name, query.description, query.execution_scope, runtime)
    if isinstance(query, UpdateWorkflowMetadataSchema):
        return _update_workflow_metadata(query.name, query.description, query.execution_scope, runtime)
    editor_runtime = cast('ToolRuntime[WorkflowEditorContext]', runtime)
    try:
        if isinstance(query, WorkflowRef):
            if action == 'discard':
                return _discard_workflow(query.workflow_uid, runtime)
            return open_workflow(query.workflow_uid, editor_runtime)
        if isinstance(query, CopyWorkflow):
            return open_workflow(str(query.workflow_uid), editor_runtime, copy_name=query.copy_name)
        if isinstance(query, FinishEdit):
            return await finish_edit(query, editor_runtime)
    except ValueError as error:
        return _message(runtime, str(error))
    return _message(runtime, f'Unavailable workflow action: {action}')


def _create_workflow(
    name: str,
    description: str,
    execution_scope: WorkflowScope,
    runtime: ToolRuntime[ProjectContext],
) -> Command:
    drafts = snapshot_active_workflow(runtime.state)
    normalized_name = _normalize_workflow_name(name)
    duplicate = next(
        (draft for draft in drafts.values() if _normalize_workflow_name(draft.name) == normalized_name),
        None,
    )
    if duplicate is not None:
        return Command(
            update={
                'workflow_drafts': drafts,
                'messages': [
                    ToolMessage(
                        content=(
                            f'Cannot create workflow "{name}": the same workflow already exists as '
                            f'{duplicate.draft_id} ("{duplicate.name}"). Use open to continue '
                            'editing it, or discard first if it was created by mistake.'
                        ),
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    draft_id = next_draft_id(drafts)
    new_draft = build_workflow_draft(
        draft_id=draft_id,
        name=name,
        description=description,
        execution_scope=execution_scope,
    )
    drafts[draft_id] = new_draft
    msg = (
        f'Created workflow {draft_id} ("{name}", scope={execution_scope}) and switched to an empty panel. '
        'Use open to return to this workflow.'
    )
    return Command(
        update={
            'active_workflow_id': draft_id,
            'workflow_drafts': drafts,
            'exist_nodes': Overwrite([]),
            'exist_edges': Overwrite([]),
            'next_node_index': new_draft.next_node_index,
            'messages': [ToolMessage(content=msg, tool_call_id=runtime.tool_call_id)],
        }
    )


def _normalize_workflow_name(name: str) -> str:
    """Normalize a workflow name for duplicate-draft checks."""
    return ' '.join(name.split()).casefold()


def _discard_workflow(draft_id: str, runtime: ToolRuntime[ProjectContext]) -> Command:
    drafts = snapshot_active_workflow(runtime.state)
    target = drafts.get(draft_id)
    if target is None:
        return Command(
            update={
                'workflow_drafts': drafts,
                'messages': [
                    ToolMessage(
                        content=(
                            f'Workflow "{draft_id}" is not open. Use list to inspect the '
                            'open workflows before discarding changes.'
                        ),
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    del drafts[draft_id]
    remaining = ', '.join(drafts) if drafts else 'none'
    update: dict[str, Any] = {
        'workflow_drafts': drafts,
        'messages': [
            ToolMessage(
                content=f'Discarded changes to workflow {draft_id} ("{target.name}"). Open workflows: {remaining}.',
                tool_call_id=runtime.tool_call_id,
                artifact={SUBJECT_KEY: target.name},
            )
        ],
    }
    # A later draft can reuse the discarded copy's ID.
    if draft_id in runtime.state.get('editor_originals', {}):
        originals = dict(runtime.state['editor_originals'])
        del originals[draft_id]
        update['editor_originals'] = originals
    if runtime.state.get('active_workflow_id') == draft_id:
        update.update(
            {
                'active_workflow_id': None,
                'exist_nodes': Overwrite([]),
                'exist_edges': Overwrite([]),
                'next_node_index': 1,
            }
        )
    return Command(update=update)


def _update_workflow_metadata(
    name: str | None,
    description: str | None,
    execution_scope: WorkflowScope | None,
    runtime: ToolRuntime[ProjectContext],
) -> Command:
    active_workflow_id = runtime.state.get('active_workflow_id')
    if not active_workflow_id:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content='Open or create a workflow first.',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    if name is None and description is None and execution_scope is None:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content='No metadata changes provided. Pass at least one of name, description, or execution_scope.',
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    drafts = snapshot_active_workflow(runtime.state)
    draft = drafts[active_workflow_id]
    if name is not None:
        normalized_name = _normalize_workflow_name(name)
        duplicate = next(
            (
                candidate
                for candidate in drafts.values()
                if candidate.draft_id != active_workflow_id
                and _normalize_workflow_name(candidate.name) == normalized_name
            ),
            None,
        )
        if duplicate is not None:
            return Command(
                update={
                    'workflow_drafts': drafts,
                    'messages': [
                        ToolMessage(
                            content=(
                                f'Cannot rename {active_workflow_id} to "{name}": that workflow name is already '
                                f'used by {duplicate.draft_id}. Switch to the open workflow or choose a unique name.'
                            ),
                            tool_call_id=runtime.tool_call_id,
                        )
                    ],
                }
            )

    update_data = {}
    if name is not None:
        update_data['name'] = name
    if description is not None:
        update_data['description'] = description
    if execution_scope is not None:
        update_data['execution_scope'] = execution_scope
    drafts[active_workflow_id] = draft.model_copy(update=update_data, deep=True)

    candidate_state = {**runtime.state, 'workflow_drafts': drafts}
    result = validate_workflow(workflow_document(candidate_state, project_id=runtime.context.project_id))
    if not result.valid:
        return Command(update={'messages': [ToolMessage(content=result.message, tool_call_id=runtime.tool_call_id)]})

    return Command(
        update={
            'workflow_drafts': drafts,
            'messages': [
                ToolMessage(
                    content=f'Updated metadata for workflow {active_workflow_id}.',
                    tool_call_id=runtime.tool_call_id,
                    artifact={SUBJECT_KEY: drafts[active_workflow_id].name},
                )
            ],
        }
    )


def _view_workflow(runtime: ToolRuntime[ProjectContext]) -> Command:
    if runtime.state.get('exist_nodes', []):
        nodes = []
        for node in effective_nodes(runtime.state.get('exist_nodes', []), runtime.state.get('exist_edges', [])):
            node_summary = {
                'id': node.id,
                'name': node.name,
                'type': node.type,
            }
            if node.type.startswith('code_'):
                node_summary['description'] = node.data.get('description', '')
            nodes.append(node_summary)
        edges = [
            {
                'source_node': e.source_node,
                'source_handle': e.source_handle,
                'target_node': e.target_node,
                'target_handle': e.target_handle,
            }
            for e in runtime.state.get('exist_edges', [])
        ]
        content = orjson.dumps({'nodes': nodes, 'edges': edges}).decode()
    else:
        content = 'The current workflow panel is empty.'

    return Command(update={'messages': [ToolMessage(content=content, tool_call_id=runtime.tool_call_id)]})


def _view_node(node_id: str, runtime: ToolRuntime[ProjectContext]) -> Command:
    for n in effective_nodes(runtime.state.get('exist_nodes', []), runtime.state.get('exist_edges', [])):
        if n.id == node_id:
            content = node_formatter(n, heading=f'Node `{n.id}`', include_code=False)
            if n.type == 'tool':
                content += node_memory_hint(str(n.data['tool_uid']))
            title = node_card_title(n)
            return Command(
                update={
                    'messages': [
                        ToolMessage(
                            content=content,
                            tool_call_id=runtime.tool_call_id,
                            **({'artifact': {SUBJECT_KEY: title}} if title else {}),
                        )
                    ]
                }
            )

    return Command(
        update={
            'messages': [
                ToolMessage(
                    content=f'Node with ID {node_id} not found.',
                    tool_call_id=runtime.tool_call_id,
                )
            ]
        }
    )


def _delete_node(node_id: str, runtime: ToolRuntime[ProjectContext]) -> Command:
    exist_nodes: list[BuildNode] = runtime.state.get('exist_nodes', [])
    exist_edges: list[BuildEdge] = runtime.state.get('exist_edges', [])

    target_node = next((n for n in exist_nodes if n.id == node_id), None)
    if target_node is None:
        return Command(
            update={
                'messages': [
                    ToolMessage(content=f'Error: Node "{node_id}" not found.', tool_call_id=runtime.tool_call_id)
                ],
            }
        )

    remaining_nodes, remaining_edges, removed_edges = remove_node_from_build_graph(
        exist_nodes,
        exist_edges,
        node_id,
    )
    result = validate_workflow(
        workflow_document(
            runtime.state, nodes=remaining_nodes, edges=remaining_edges, project_id=runtime.context.project_id
        )
    )
    if not result.valid:
        return Command(
            update={
                'messages': [
                    ToolMessage(
                        content='Cannot delete node; repair dependent edges first: ' + result.message,
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )
    remaining_nodes = effective_nodes(remaining_nodes, remaining_edges)

    # Build deletion report
    if removed_edges:
        edge_lines = []
        for e in removed_edges:
            if e.source_node == node_id:
                edge_lines.append(
                    f'  - outgoing → node {e.target_node} (handle: {e.source_handle} → {e.target_handle})'
                )
            else:
                edge_lines.append(
                    f'  - incoming ← node {e.source_node} (handle: {e.source_handle} → {e.target_handle})'
                )
        edge_summary = f'{len(removed_edges)} edge(s) removed:\n' + '\n'.join(edge_lines)
    else:
        edge_summary = 'No edges were connected to this node.'

    msg = (
        f'Deleted node {node_id} ("{target_node.name}", type={target_node.type}).\n'
        f'{edge_summary}\n'
        'Remaining node IDs were preserved.'
    )

    title = node_card_title(target_node)
    update: dict[str, Any] = {
        'exist_nodes': Overwrite(remaining_nodes),
        'exist_edges': Overwrite(remaining_edges),
        'messages': [
            ToolMessage(
                content=msg,
                tool_call_id=runtime.tool_call_id,
                **({'artifact': {SUBJECT_KEY: title}} if title else {}),
            )
        ],
    }
    if 'subgraph_outputs' in runtime.state:
        kept_outputs = [output for output in runtime.state['subgraph_outputs'] if output['source_node'] != node_id]
        update['subgraph_outputs'] = kept_outputs
        if len(kept_outputs) != len(runtime.state['subgraph_outputs']):
            update['subgraph_outputs_set'] = False
    return Command(update=update)


def _fix_edge(params: FixEdgeSchema | PatchEdgesSchema, runtime: ToolRuntime[ProjectContext]) -> Command:
    exist_nodes: list[BuildNode] = runtime.state.get('exist_nodes', [])
    exist_edges: list[BuildEdge] = runtime.state.get('exist_edges', [])

    if isinstance(params, PatchEdgesSchema):
        action = 'patch_edges'
        cleaned_edges = exist_edges.copy()
        for item in params.remove:
            edge = BuildEdge(**item.model_dump())
            if edge not in cleaned_edges:
                return _message(runtime, f'patch_edges rejected, edge not found: {edge}')
            cleaned_edges.remove(edge)
        additions = params.add
        removed_kind = 'specified'
    else:
        action = 'fix_edge'
        cleaned_edges = [] if params.replace_all else [e for e in exist_edges if e.target_node is not None]
        additions = params.edges
        removed_kind = 'existing' if params.replace_all else 'orphan'
    removed = len(exist_edges) - len(cleaned_edges)
    new_edges = [BuildEdge(**item.model_dump()) for item in additions]
    cleaned_edges.extend(new_edges)
    result = validate_workflow(
        workflow_document(runtime.state, nodes=exist_nodes, edges=cleaned_edges, project_id=runtime.context.project_id)
    )
    if not result.valid:
        return _message(runtime, f'{action} rejected, no changes applied:\n{result.message}')
    projected_nodes = effective_nodes(exist_nodes, cleaned_edges)

    added_lines = '\n'.join(
        f'  + {item.source_node}[{item.source_handle}] -> {item.target_node}[{item.target_handle}]'
        for item in additions
    )
    msg = f'Removed {removed} {removed_kind} edge(s). Added {len(new_edges)} new edge(s):\n{added_lines}'

    return Command(
        update={
            'exist_nodes': Overwrite(projected_nodes),
            'exist_edges': Overwrite(cleaned_edges),
            'messages': [ToolMessage(content=msg, tool_call_id=runtime.tool_call_id)],
        }
    )
