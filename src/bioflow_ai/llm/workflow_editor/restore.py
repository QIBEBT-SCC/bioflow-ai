"""Restore a saved workflow's persistent identities after editing."""

from bioflow_ai.llm.states import BuildEdge, BuildNode
from bioflow_ai.llm.workflow_editor.node_ids import compose_node_id_mappings
from bioflow_ai.llm.workflow_editor.serialization import build_workflow_definition
from bioflow_ai.llm.workflow_editor.subgraphs import remap_interface
from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.utils.uid_mapper import generate_char_index


def _preserve_canvas_metadata(
    definition: WorkflowDefinition,
    original: WorkflowDefinition,
    saved_to_original_ids: dict[str, str],
) -> WorkflowDefinition:
    original_nodes = {node.id: node for node in original.nodes}
    nodes = []
    for node in definition.nodes:
        original_id = saved_to_original_ids.get(node.id)
        previous = original_nodes.get(original_id) if original_id is not None else None
        if previous is None:
            nodes.append(node)
            continue
        nodes.append(
            node.model_copy(
                update={
                    'position': previous.position,
                    'dragHandle': previous.dragHandle,
                    'zIndex': previous.zIndex,
                }
            )
        )
    return definition.model_copy(update={'nodes': nodes})


def _preserve_node_ids(
    nodes: list[BuildNode],
    edges: list[BuildEdge],
    original_to_editing: dict[str, str],
) -> tuple[list[BuildNode], list[BuildEdge], dict[str, str]]:
    """Restore IDs of surviving nodes and allocate new IDs without reusing old ones."""
    editing_to_original = {editing: original for original, editing in original_to_editing.items()}
    occupied = set(original_to_editing)
    mapping: dict[str, str] = {}
    next_index = 1
    for node in nodes:
        if node.id in editing_to_original:
            mapping[node.id] = editing_to_original[node.id]
            continue
        while (candidate := generate_char_index(next_index)) in occupied:
            next_index += 1
        mapping[node.id] = candidate
        occupied.add(candidate)
        next_index += 1
    saved_nodes = [node.model_copy(deep=True) for node in nodes]
    for node in saved_nodes:
        node.id = mapping[node.id]
        if node.type == 'note' and node.data.get('anchor_node_id') in mapping:
            node.data['anchor_node_id'] = mapping[node.data['anchor_node_id']]
    saved_edges = [edge.model_copy(deep=True) for edge in edges]
    for edge in saved_edges:
        edge.source_node = mapping[edge.source_node]
        if edge.target_node is not None:
            edge.target_node = mapping[edge.target_node]
    return saved_nodes, saved_edges, mapping


def restore_workflow_definition(
    nodes: list[BuildNode], edges: list[BuildEdge], original: WorkflowDefinition, original_to_editing: dict[str, str]
) -> tuple[WorkflowDefinition, dict[str, str]]:
    """Serialize an existing draft with its original node identities and layout."""
    saved_nodes, saved_edges, editing_to_saved = _preserve_node_ids(nodes, edges, original_to_editing)
    saved_to_original = compose_node_id_mappings(original_to_editing, editing_to_saved)
    definition = _preserve_canvas_metadata(
        build_workflow_definition(
            saved_nodes,
            saved_edges,
            remap_interface(
                original.interface,
                {
                    original_id: editing_to_saved[editing_id]
                    for original_id, editing_id in original_to_editing.items()
                    if editing_id in editing_to_saved
                },
            ),
        ),
        original,
        saved_to_original,
    )
    return definition, editing_to_saved
