"""Transform subgraph nodes with ``foreach`` config into batch control nodes."""

from bioflow_ai.schemas.react_flow import WorkflowDefinition


def lower_batch_subgraphs(workflow: WorkflowDefinition) -> WorkflowDefinition:
    """Keep saved graphs visual while compiling their validated batch boundaries."""
    graph = workflow.model_copy(deep=True)
    for node in graph.nodes:
        if node.type != 'subgraph':
            continue
        if foreach_cfg := node.data.get('foreach'):
            node.type = 'foreach'
            node.data['item_port_id'] = foreach_cfg['input_port_id']
            node.data['pattern'] = foreach_cfg['pattern']
        else:
            node.data['workflow'] = lower_batch_subgraphs(
                WorkflowDefinition.model_validate(node.data['workflow'])
            ).model_dump(mode='json')
    return graph
