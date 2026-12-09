"""Pure-stdlib data structures for downstream workflow graphs, signatures, and validation."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

NODE_TYPES: tuple[str, ...] = (
    'ds_sample_collection',
    'ds_project_file',
    'ds_transform',
    'ds_plot',
    'ds_export',
    'ds_code',
)
ENTRY_NODE_TYPES: frozenset[str] = frozenset({'ds_sample_collection', 'ds_project_file'})
FUNCTION_NODE_TYPES: frozenset[str] = frozenset({'ds_transform', 'ds_plot', 'ds_export', 'ds_code'})

type NodeType = Literal[
    'ds_sample_collection',
    'ds_project_file',
    'ds_transform',
    'ds_plot',
    'ds_export',
    'ds_code',
]
type HandleKind = Literal['table', 'path', 'image']
type ParamKind = Literal['bool', 'int', 'float', 'str', 'select']
type ReturnKind = Literal['table', 'image', 'path', 'none']
type FreshnessStatus = Literal['fresh', 'stale', 'missing', 'failed']


@dataclass(frozen=True)
class HandleSpec:
    """One statically parsed input or output handle on a downstream node."""

    name: str
    kind: HandleKind
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ParamSpec:
    """One scalar form parameter parsed from a node's ``run(...)`` signature."""

    name: str
    kind: ParamKind
    required: bool
    default: Any = None
    options: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            'name': self.name,
            'kind': self.kind,
            'required': self.required,
            'default': self.default,
            'options': list(self.options),
        }


@dataclass(frozen=True)
class Diagnostic:
    """Structured signature or graph validation diagnostic."""

    level: Literal['error', 'warning']
    code: str
    message: str
    node_id: str | None = None
    line: int | None = None
    column: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SignatureResult:
    """Parsed contract of a single downstream node."""

    input_handles: tuple[HandleSpec, ...] = ()
    output_handles: tuple[HandleSpec, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    has_output_dir: bool = False
    return_kind: ReturnKind = 'none'
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Return whether the parsed signature contains no error diagnostics."""
        return not any(diag.level == 'error' for diag in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            'input_handles': [handle.to_dict() for handle in self.input_handles],
            'output_handles': [handle.to_dict() for handle in self.output_handles],
            'params': [param.to_dict() for param in self.params],
            'has_output_dir': self.has_output_dir,
            'return_kind': self.return_kind,
            'diagnostics': [diag.to_dict() for diag in self.diagnostics],
            'is_valid': self.is_valid,
        }


@dataclass(frozen=True)
class NodeSpec:
    """Declarative node entry parsed from ``graph.toml``."""

    id: str
    type: str
    mark_name: str | None = None
    keyword: str | None = None
    output: str | None = None
    label: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            'id': self.id,
            'type': self.type,
            'mark_name': self.mark_name,
            'keyword': self.keyword,
            'output': self.output,
            'label': self.label,
            'params': dict(self.params),
        }


@dataclass(frozen=True)
class EdgeSpec:
    """Directed data-flow edge between two node handles."""

    source_node: str
    source_handle: str
    target_node: str
    target_handle: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class GraphSpec:
    """Complete downstream DAG loaded from ``graph.toml``."""

    nodes: tuple[NodeSpec, ...] = ()
    edges: tuple[EdgeSpec, ...] = ()

    def node_map(self) -> dict[str, NodeSpec]:
        """Return a mapping from node ID to node specification."""
        return {node.id: node for node in self.nodes}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            'nodes': [node.to_dict() for node in self.nodes],
            'edges': [edge.to_dict() for edge in self.edges],
        }


@dataclass(frozen=True)
class AvailableInputInfo:
    """Host-resolved project input asset available to downstream entry nodes."""

    kind: Literal['sample_collection', 'project_mark', 'project_file']
    name: str
    rel_path: str
    is_dir: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating a downstream workspace."""

    graph: GraphSpec | None
    signatures: dict[str, SignatureResult] = field(default_factory=dict)
    topo_order: tuple[str, ...] = ()
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Return whether workspace validation passed with no error diagnostics."""
        return not any(diag.level == 'error' for diag in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            'is_valid': self.is_valid,
            'topo_order': list(self.topo_order),
            'diagnostics': [diag.to_dict() for diag in self.diagnostics],
            'signatures': {node_id: sig.to_dict() for node_id, sig in self.signatures.items()},
        }
