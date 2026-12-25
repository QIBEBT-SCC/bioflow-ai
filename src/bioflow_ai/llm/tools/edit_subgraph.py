"""Edit an embedded subgraph with the existing workflow editor managers."""

from typing import Any

import orjson
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command, Overwrite
from sqlalchemy.orm import Session

from bioflow_ai.infrastructure.database import engine
from bioflow_ai.llm.context import WorkflowEditorContext
from bioflow_ai.llm.middleware.frontend_progress import SUBJECT_KEY, node_card_title
from bioflow_ai.llm.states import BuildEdge, BuildNode, WorkflowEditorState
from bioflow_ai.llm.workflow_editor.drafts import get_workflow_drafts
from bioflow_ai.llm.workflow_editor.graphs import workflow_document
from bioflow_ai.llm.workflow_editor.loading import load_workflow_draft
from bioflow_ai.llm.workflow_editor.serialization import build_workflow_definition, to_execution_scope
from bioflow_ai.llm.workflow_editor.subgraphs import (
    INPUT_NODE_ID,
    input_source,
)
from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.services.workflow.validation.adapters import subgraph_graph


def _reply(
    runtime: ToolRuntime[WorkflowEditorContext, WorkflowEditorState],
    message: str,
    *,
    artifact: dict[str, Any] | None = None,
    **update: Any,
) -> Command:
    return Command(
        update={
            'messages': [
                ToolMessage(
                    content=message,
                    tool_call_id=runtime.tool_call_id,
                    **({'artifact': artifact} if artifact else {}),
                )
            ],
            **update,
        }
    )


def _panel(frame: dict[str, Any]) -> dict[str, Any]:
    return {
        'exist_nodes': Overwrite(
            [node if isinstance(node, BuildNode) else BuildNode.model_validate(node) for node in frame['nodes']]
        ),
        'exist_edges': Overwrite(
            [edge if isinstance(edge, BuildEdge) else BuildEdge.model_validate(edge) for edge in frame['edges']]
        ),
        'next_node_index': frame['next_node_index'],
    }


def _load(runtime: ToolRuntime[WorkflowEditorContext, WorkflowEditorState], node_id: str) -> Command:
    nodes = runtime.state.get('exist_nodes', [])
    node = next((item for item in nodes if item.id == node_id and item.type == 'subgraph'), None)
    if node is None:
        return _reply(runtime, f'Subgraph node {node_id!r} is not on the current panel.')
    child = WorkflowDefinition.model_validate(node.data['workflow'])
    if child.interface is None:
        return _reply(runtime, f'Subgraph {node_id} has no interface.')
    stack = list(runtime.state.get('subgraph_stack', []))
    parent_path = stack[-1]['path'] if stack else []
    active_id = runtime.state.get('active_workflow_id') or ''
    draft = get_workflow_drafts(runtime.state).get(active_id)
    if draft is None:
        return _reply(runtime, 'Open a workflow first.')
    original_id = runtime.state.get('editor_originals', {}).get(active_id, {}).get('mapping', {})
    reverse = {value: key for key, value in original_id.items()}
    path = [*parent_path, reverse.get(node_id, node_id) if not stack else node_id]
    with Session(engine) as session:
        loaded = load_workflow_draft(
            child,
            name=str(node.data.get('name') or 'Subgraph'),
            description=str(node.data.get('description') or ''),
            execution_scope=to_execution_scope(draft.execution_scope),
            session=session,
            preserve_ids=True,
        )
    ports = [port.model_dump(mode='json') for port in child.interface.inputs]
    virtual = input_source(
        [{'id': port['id'], 'name': port['name'], 'description': port['description']} for port in ports]
    )
    boundary_edges = [
        BuildEdge(
            source_node=INPUT_NODE_ID,
            source_handle=port['id'],
            target_node=target['node_id'],
            target_handle=target['handle'],
        )
        for port in ports
        for target in port['targets']
    ]
    frame = {
        'node_id': node_id,
        'path': path,
        'nodes': list(nodes),
        'edges': list(runtime.state.get('exist_edges', [])),
        'next_node_index': runtime.state.get('next_node_index', len(nodes) + 1),
        'original_child': child.model_dump(mode='json'),
        'outputs': [port.model_dump(mode='json') for port in child.interface.outputs],
    }
    title = node_card_title(node)
    return _reply(
        runtime,
        orjson.dumps(
            {
                'path': path,
                'nodes': [item.id for item in loaded.draft.nodes],
                'inputs': ports,
                'outputs': frame['outputs'],
            }
        ).decode(),
        artifact={SUBJECT_KEY: title} if title else None,
        exist_nodes=Overwrite([virtual, *loaded.draft.nodes]),
        exist_edges=Overwrite([*loaded.draft.edges, *boundary_edges]),
        next_node_index=loaded.draft.next_node_index,
        subgraph_stack=[*stack, frame],
    )


def _save(runtime: ToolRuntime[WorkflowEditorContext, WorkflowEditorState]) -> Command:
    stack = list(runtime.state.get('subgraph_stack', []))
    if not stack:
        return _reply(runtime, 'No subgraph is loaded.')
    frame = stack[-1]
    nodes: list[BuildNode] = list(runtime.state.get('exist_nodes', []))
    edges: list[BuildEdge] = list(runtime.state.get('exist_edges', []))
    original = WorkflowDefinition.model_validate(frame['original_child'])
    if original.interface is None:
        return _reply(runtime, 'Cannot save subgraph without an interface.')
    outputs = frame['outputs']
    graph = subgraph_graph(nodes, edges, outputs)
    document = workflow_document(runtime.state, graph=graph, project_id=runtime.context.project_id, fresh=True)
    result = validate_workflow(document)
    if not result.valid:
        return _reply(runtime, result.message)
    interface = WorkflowDefinition.model_validate(
        {**graph, 'nodes': [{**node, 'dragHandle': '', 'zIndex': 0} for node in graph['nodes']]}
    ).interface
    real_nodes = [node for node in nodes if node.id != INPUT_NODE_ID]
    original_nodes = {node.id: node for node in original.nodes}
    definition = build_workflow_definition(
        real_nodes, [edge for edge in edges if edge.source_node != INPUT_NODE_ID], interface
    )
    definition.nodes = [
        node.model_copy(update={'position': old.position, 'dragHandle': old.dragHandle, 'zIndex': old.zIndex})
        if (old := original_nodes.get(node.id)) is not None
        else node
        for node in definition.nodes
    ]
    parent_nodes = [BuildNode.model_validate(node).model_copy(deep=True) for node in frame['nodes']]
    target = next(node for node in parent_nodes if node.id == frame['node_id'])
    target.data['workflow'] = definition.model_dump(mode='json')
    parent_state = {**runtime.state, 'exist_nodes': parent_nodes, 'exist_edges': frame['edges']}
    parent_result = validate_workflow(workflow_document(parent_state, project_id=runtime.context.project_id))
    if not parent_result.valid:
        return _reply(runtime, parent_result.message)
    changed = definition.model_dump(mode='json') != frame['original_child']
    return _reply(
        runtime,
        f'Saved subgraph {"/".join(frame["path"])} to the parent panel.' if changed else 'Subgraph was unchanged.',
        **_panel({**frame, 'nodes': parent_nodes}),
        subgraph_stack=stack[:-1],
    )


def edit_embedded(
    runtime: ToolRuntime[WorkflowEditorContext, WorkflowEditorState],
    action: str,
    *,
    node_id: str | None = None,
    port_id: str | None = None,
    source_node: str | None = None,
    source_handle: str | None = None,
) -> Command:
    """Edit one level of the embedded graph, never the source catalog entry."""
    if action == 'load':
        return _load(runtime, node_id or '')
    stack = list(runtime.state.get('subgraph_stack', []))
    if not stack:
        return _reply(runtime, 'No subgraph is loaded.')
    frame = stack[-1]
    if action == 'cancel':
        return _reply(runtime, 'Subgraph edits discarded.', **_panel(frame), subgraph_stack=stack[:-1])
    if action == 'view_interface':
        ports = next(node.data['ports'] for node in runtime.state.get('exist_nodes', []) if node.id == INPUT_NODE_ID)
        return _reply(runtime, orjson.dumps({'inputs': ports, 'outputs': frame['outputs']}).decode())
    if action == 'set_output':
        outputs = [dict(item) for item in frame['outputs']]
        chosen = next((item for item in outputs if item['id'] == port_id), None)
        if chosen is None:
            return _reply(runtime, f'Output port {port_id!r} does not exist.')
        chosen['source'] = {'node_id': source_node, 'handle': source_handle}
        result = validate_workflow(
            workflow_document(runtime.state, outputs=outputs, project_id=runtime.context.project_id)
        )
        if not result.valid:
            return _reply(runtime, result.message)
        stack[-1] = {**frame, 'outputs': outputs}
        return _reply(runtime, f'Output {port_id} now maps to {source_node}.{source_handle}.', subgraph_stack=stack)
    if action == 'save':
        return _save(runtime)
    return _reply(runtime, 'Unknown embedded subgraph action.')
