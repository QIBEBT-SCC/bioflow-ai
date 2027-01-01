"""Pure dynamic-port and editing-boundary checks."""

from collections.abc import Sequence

from bioflow_ai.schemas.react_flow import InterfaceOutput, WorkflowDefinition
from bioflow_ai.schemas.tools import Handle
from bioflow_ai.schemas.workflow_build import BuildEdge, BuildNode
from bioflow_ai.schemas.workflow_nodes import PROCESSORS, RuleSwitchConfig, SwitchSchema, ValueRule
from bioflow_ai.utils.file.paths import to_safe_path_segment


def processor_handles(kind: str, data: dict) -> tuple[list[Handle], list[Handle]]:
    """Resolve processor ports for validation and editor tools."""
    schema = PROCESSORS[kind]
    inputs = list(schema['input_handles'])
    if kind != 'switch':
        return inputs, schema['output_handles']
    config = SwitchSchema.model_validate(data).root
    if isinstance(config, RuleSwitchConfig) and isinstance(config.rule, ValueRule):
        inputs.append(Handle(name='value', description='Text or numeric observation'))
    return inputs, [Handle(name=c.id, description=c.description or c.label or c.id) for c in config.cases]


def output_folder_segment(port: InterfaceOutput) -> str:
    """Return the sanitized directory segment for one subgraph output port."""
    return to_safe_path_segment(port.name, fallback=to_safe_path_segment(port.id, fallback='output'))


def assign_output_folders(outputs: Sequence[InterfaceOutput]) -> dict[str, str]:
    """Map each subgraph output port ID to a unique, sanitized directory name."""
    used: set[str] = set()
    folders: dict[str, str] = {}
    for port in outputs:
        base = output_folder_segment(port)
        candidate = base
        if candidate in used:
            port_tag = to_safe_path_segment(port.id, fallback='output')
            candidate = f'{base}_{port_tag}'
        suffix = 1
        while candidate in used:
            candidate = f'{base}_{suffix}'
            suffix += 1
        used.add(candidate)
        folders[port.id] = candidate
    return folders


def batch_output_handles(outputs: Sequence[InterfaceOutput]) -> list[Handle]:
    """Project subgraph output ports onto per-item batch folder handles."""
    return [
        Handle(
            name=port.id,
            description=(
                f'Batch directory for {port.name} containing one subfolder per item (<item_name>/<file_or_contents>).'
                + (f' {port.description}' if port.description else '')
            ),
        )
        for port in outputs
    ]


def effective_nodes(nodes: list[BuildNode], edges: list[BuildEdge] | None = None) -> list[BuildNode]:
    """Project output handles for subgraph nodes (batch vs ordinary)."""
    del edges
    result: list[BuildNode] = []
    for node in nodes:
        if node.type == 'switch':
            inputs, outputs = processor_handles(node.type, node.data)
            result.append(node.model_copy(update={'input_handles': inputs, 'output_handles': outputs}))
            continue
        if node.type != 'subgraph':
            result.append(node)
            continue
        child = WorkflowDefinition.model_validate(node.data['workflow'])
        if child.interface is None:
            message = f'Subgraph {node.id} has no interface'
            raise ValueError(message)
        is_batch = bool(node.data.get('foreach'))
        output_handles = (
            batch_output_handles(child.interface.outputs)
            if is_batch
            else [Handle(name=port.id, description=port.description) for port in child.interface.outputs]
        )
        result.append(node.model_copy(update={'output_handles': output_handles}, deep=True))
    return result
