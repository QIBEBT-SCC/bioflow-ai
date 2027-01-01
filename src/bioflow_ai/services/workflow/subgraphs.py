"""Validation, expansion and presentation helpers for snapshot subgraphs."""

from collections.abc import Sequence
from copy import deepcopy
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from bioflow_ai.schemas.react_flow import Node, WorkflowDefinition
from bioflow_ai.schemas.workflow_config import SwitchDecision
from bioflow_ai.schemas.workflow_run import NodeRunStatus, SubgraphRunState

if TYPE_CHECKING:
    from bioflow_ai.models.workflow import NodeRun

MAX_SUBGRAPH_DEPTH = 32


class SubgraphError(ValueError):
    """A subgraph interface cannot be resolved."""


def definition_id(path: tuple[str, ...]) -> str:
    """Keep legacy root IDs; namespace descendants without delimiter collisions."""
    return path[0] if len(path) == 1 else '@subgraph/' + '/'.join(quote(part, safe='') for part in path)


def enter_subgraphs(workflow: WorkflowDefinition, path: list[str]) -> tuple[WorkflowDefinition, list[Node]]:
    """Walk nested subgraph node IDs and return the innermost graph with the entered containers."""
    graph, containers = workflow, []
    for segment in path:
        container = next((node for node in graph.nodes if node.id == segment and node.type == 'subgraph'), None)
        if container is None:
            message = f'Subgraph path not found: {path}'
            raise SubgraphError(message)
        containers.append(container)
        graph = WorkflowDefinition.model_validate(container.data['workflow'])
    return graph, containers


def flatten_workflow(workflow: WorkflowDefinition) -> WorkflowDefinition:
    """Expand an already-validated document into executable node identities."""
    from bioflow_ai.services.workflow.validation._expansion import _flatten_workflow

    return _flatten_workflow(workflow)


def output_source(
    graph: WorkflowDefinition,
    node_id: str,
    handle: str,
    path: tuple[str, ...] = (),
) -> tuple[str, str]:
    """Resolve a declared output through nested ordinary subgraphs."""
    node = next(candidate for candidate in graph.nodes if candidate.id == node_id)
    if node.type != 'subgraph' or node.data.get('foreach'):
        return definition_id((*path, node_id)), handle
    child = WorkflowDefinition.model_validate(node.data['workflow'])
    if child.interface is None:
        message = f'Subgraph {node_id} has no interface'
        raise ValueError(message)
    port = next(candidate for candidate in child.interface.outputs if candidate.id == handle)
    return output_source(child, port.source.node_id, port.source.handle, (*path, node_id))


def aggregate_status(statuses: list[str]) -> str:
    """Aggregate executable descendants; failure remains visible during other work."""
    for status in ('failed', 'blocked'):
        if status in statuses:
            return status
    if statuses and all(s == 'skipped' for s in statuses):
        return 'skipped'
    if all(s in {'skipped', 'succeeded'} for s in statuses):
        return 'succeeded'
    if 'running' in statuses:
        return 'running'
    if 'cancelled' in statuses and all(s in {'succeeded', 'skipped', 'cancelled'} for s in statuses):
        return 'cancelled'
    if 'succeeded' in statuses:
        return 'running'
    return next((s for s in ('queued', 'ready') if s in statuses), 'pending')


def project_run_graph_state(
    workflow: WorkflowDefinition, nodes: Sequence['NodeRun']
) -> tuple[dict[str, dict[str, NodeRunStatus]], dict[str, SubgraphRunState]]:
    """Project real switch outputs and collapsed subgraph ports without synthetic runs."""
    by_id = {node.definition_node_id: node for node in nodes}
    outputs: dict[str, dict[str, NodeRunStatus]] = {}
    groups: dict[str, SubgraphRunState] = {}

    def visit(graph: WorkflowDefinition, path: tuple[str, ...]) -> list[str]:
        statuses = []
        for node in graph.nodes:
            child_path = (*path, node.id)
            key = definition_id(child_path)
            if node.type == 'subgraph' and not node.data.get('foreach'):
                child = WorkflowDefinition.model_validate(node.data['workflow'])
                descendants = visit(child, child_path)
                statuses.extend(descendants)
                ports = {}
                if child.interface:
                    for port in child.interface.outputs:
                        uid, handle = output_source(child, port.source.node_id, port.source.handle, child_path)
                        if source := by_id.get(uid):
                            ports[port.id] = outputs.get(uid, {}).get(handle, source.status)
                groups[key] = SubgraphRunState(status=NodeRunStatus(aggregate_status(descendants)), output_states=ports)
            elif current := by_id.get(key):
                statuses.append(current.status)
                if node.type == 'switch':
                    decision = current.tool_output.control if current.tool_output else None
                    outputs[key] = {
                        case['id']: NodeRunStatus.SKIPPED
                        if current.status == NodeRunStatus.SUCCEEDED
                        and isinstance(decision, SwitchDecision)
                        and case['id'] != decision.selected_case
                        else current.status
                        for case in node.data['cases']
                    }
        return statuses

    visit(workflow, ())
    return outputs, groups


def inject_run_data(
    workflow: WorkflowDefinition,
    by_definition: dict[str, dict[str, Any]],
    preview_by_definition: dict[str, dict[str, Any]] | None = None,
    subgraph_states: dict[str, SubgraphRunState] | None = None,
) -> list[dict]:
    """Decorate the immutable run snapshot, including all nested descendants."""

    def visit(graph: dict, path: tuple[str, ...]) -> list[str]:
        statuses = []
        for node in graph['nodes']:
            node_path = (*path, node['id'])
            node['data'].pop('run_data', None)
            node['data'].pop('preview_data', None)
            if preview := (preview_by_definition or {}).get(definition_id(node_path)):
                node['data']['preview_data'] = preview
            if node['type'] == 'subgraph' and definition_id(node_path) not in by_definition:
                descendants = visit(node['data']['workflow'], node_path)
                group = (subgraph_states or {}).get(definition_id(node_path))
                node['data']['run_data'] = (
                    group.model_dump(mode='json') if group else {'status': aggregate_status(descendants)}
                )
                statuses.extend(descendants)
            elif data := by_definition.get(definition_id(node_path)):
                node['data']['run_data'] = data
                statuses.append(data['status'])
        return statuses

    graph = deepcopy(workflow.model_dump(mode='json'))
    visit(graph, ())
    return graph['nodes']
