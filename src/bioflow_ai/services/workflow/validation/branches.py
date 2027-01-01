"""Port-level guard analysis on expanded execution graphs."""

from collections import defaultdict
from itertools import combinations

from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.services.workflow.branch_semantics import Guard, intersect_guards, merge_guards, mutually_exclusive
from bioflow_ai.services.workflow.subgraphs import flatten_workflow, output_source
from bioflow_ai.services.workflow.validation._rules import MARK_NODE_TYPES, TEXT_VALUE_NODE_TYPES
from bioflow_ai.services.workflow.validation._topology import order_nodes
from bioflow_ai.services.workflow.validation.registry import PRESENTATION_NODE_TYPES
from bioflow_ai.services.workflow.validation.types import Diagnostic


def branch_guards(
    graph: WorkflowDefinition,
    diagnostics: list[Diagnostic],
    *,
    foreach: WorkflowDefinition | None = None,
    declared: set[str] | None = None,
) -> dict[str, Guard]:
    """Compute node guards and validate typed bindings, merges and conditional publications."""
    nodes = {n.id: n for n in graph.nodes if n.type not in PRESENTATION_NODE_TYPES}
    incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for edge in graph.edges:
        if edge.target in nodes and edge.source in nodes:
            incoming[edge.target].append(
                (
                    edge.source,
                    edge.sourceHandle.removeprefix(f'{edge.source}-out-'),
                    edge.targetHandle.removeprefix(f'{edge.target}-in-'),
                )
            )
    order = order_nodes(list(nodes), [(s, t) for t, bindings in incoming.items() for s, _, _ in bindings])
    cases = {n.id: frozenset(c['id'] for c in n.data['cases']) for n in nodes.values() if n.type == 'switch'}
    guards: dict[str, Guard] = {}
    marks: dict[str, list[str]] = defaultdict(list)
    for node in nodes.values():
        if node.type in MARK_NODE_TYPES:
            prefix = 'sample' if node.type == 'sample_mark' else 'proj'
            marks[f'{prefix}:{node.data["mark_name"]}'].append(node.id)
    own = set(marks) if declared is None else declared

    def report(uid: str, message: str) -> None:
        diagnostics.append(Diagnostic(code='branch.contract', node_id=uid, message=message))

    def output(uid: str, handle: str) -> Guard:
        return guards[uid] | {uid: frozenset([handle])} if uid in cases else guards[uid]

    for uid in order:
        node = nodes[uid]
        data = node.data
        if node.type == 'foreach':
            child = WorkflowDefinition.model_validate(data['workflow'])
            issues: list[Diagnostic] = []
            branch_guards(flatten_workflow(child), issues, foreach=child, declared=own)
            for issue in issues:
                report(uid, f'ForEach node {issue.node_id}: {issue.message}')
        if foreach and node.type == 'switch' and data['mode'] == 'llm':
            report(uid, 'LLM switches are unavailable inside ForEach')
        refs = []
        if node.type == 'resource_file':
            refs = [data['file_path']]
        elif node.type == 'resource_sequence':
            refs = [data['r1'], data['r2']]
        elif node.type == 'resource_sample_mark_collection':
            refs = [f'sample:{data["mark_name"]}']
        for ref in refs:
            if ref.strip() in own:
                report(uid, f'Cannot consume mark {ref} produced by this workflow')
        parents = []
        for source, handle, target in incoming[uid]:
            parents.append(output(source, handle))
            kind = nodes[source].type
            if node.type not in {'switch', 'merge'} or kind == 'subgraph_inputs':
                continue
            if target == 'value':
                if kind not in TEXT_VALUE_NODE_TYPES:
                    report(uid, 'Switch value requires value_string or read_file_content')
            elif kind in TEXT_VALUE_NODE_TYPES or kind in {'optional_file', 'collect_mount_dirs', 'bind_param'}:
                report(uid, f'{target} requires a file or directory, got {kind}')
        try:
            guards[uid] = merge_guards(parents, cases) if node.type == 'merge' else intersect_guards(parents)
        except ValueError as error:
            report(uid, str(error))
            guards[uid] = {}

    for ref, producers in marks.items():
        for left, right in combinations(producers, 2):
            if not mutually_exclusive(guards[left], guards[right]):
                report(right, f'Duplicate mark {ref} on {left} and {right} requires mutually exclusive branches')
    if foreach and foreach.interface:
        for port in foreach.interface.outputs:
            source, handle = output_source(foreach, port.source.node_id, port.source.handle)
            if source in guards and output(source, handle):
                report(source, f'ForEach output {port.name} must cover all cases')
    return guards


def branch_diagnostics(graph: WorkflowDefinition, *, foreach: WorkflowDefinition | None = None) -> list[Diagnostic]:
    """Validate an expanded graph, resolving ForEach outputs against its original interface."""
    issues: list[Diagnostic] = []
    branch_guards(graph, issues, foreach=foreach)
    return issues
