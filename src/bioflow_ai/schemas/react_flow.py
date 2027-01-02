from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Position(BaseModel):
    x: float
    y: float


class NodeBase(BaseModel):
    id: str
    type: str
    data: dict[str, Any] = Field(default_factory=dict)


class Node(NodeBase):
    @model_validator(mode='after')
    def validate_subgraph(self) -> 'Node':
        """Validate embedded definitions while retaining ordinary node-specific data."""
        self.data.pop('preview_data', None)
        if self.type in {'subgraph', 'foreach'}:
            self.data = SubgraphData.model_validate(self.data).model_dump(mode='json')
        return self

    position: Position | None = None
    dragHandle: str  # noqa: N815
    zIndex: int  # noqa: N815


class EdgeBase(BaseModel):
    source: str
    sourceHandle: str  # noqa: N815
    target: str
    targetHandle: str  # noqa: N815


class Edge(EdgeBase):
    id: str
    animated: bool | None = True


class PortTarget(BaseModel):
    node_id: str = Field(min_length=1)
    handle: str = Field(min_length=1)


class InterfaceInput(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ''
    targets: list[PortTarget] = Field(min_length=1)


class InterfaceOutput(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ''
    source: PortTarget


class InterfacePositions(BaseModel):
    inputs: Position
    outputs: Position


class WorkflowInterface(BaseModel):
    positions: InterfacePositions | None = None
    inputs: list[InterfaceInput] = Field(default_factory=list)
    outputs: list[InterfaceOutput] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique_ids(self) -> 'WorkflowInterface':
        """Port identities are independent of their editable display names."""
        for ports in (self.inputs, self.outputs):
            if len({port.id for port in ports}) != len(ports):
                message = 'Duplicate interface ID'
                raise ValueError(message)
        return self


class WorkflowDefinition(BaseModel):
    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    interface: WorkflowInterface | None = None


class TaskInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_uid: str
    source_k: str
    read_only: bool = False


class TaskNode(BaseModel):
    id: str
    type: str
    data: dict[str, Any]
    kwarg: dict[str, TaskInput | list[TaskInput]] = Field(default_factory=dict)


class SubgraphForeachConfig(BaseModel):
    """Per-item batch iteration settings stored on a subgraph node."""

    input_port_id: str = Field(min_length=1)
    pattern: str = Field(min_length=1)

    @field_validator('pattern')
    @classmethod
    def validate_pattern(cls, pattern: str) -> str:
        """Require a non-empty relative glob staying inside the bound directory."""
        cleaned = pattern.strip()
        if not cleaned:
            message = 'pattern must be a non-empty glob string'
            raise ValueError(message)
        candidate = Path(cleaned)
        if candidate.is_absolute() or '..' in candidate.parts or '\\' in cleaned:
            message = f'Pattern must stay inside the input directory: {pattern}'
            raise ValueError(message)
        return cleaned


class SubgraphData(BaseModel):
    model_config = ConfigDict(extra='allow')

    name: str = 'Subgraph'
    source_uid: str | None = None
    workflow: WorkflowDefinition
    foreach: SubgraphForeachConfig | None = None
