"""Persistence helpers for workflow-editor drafts."""

import datetime

from bioflow_ai.llm.states import WorkflowDraft
from bioflow_ai.llm.workflow_editor.node_ids import canonicalize_build_graph, has_canonical_node_ids
from bioflow_ai.llm.workflow_editor.serialization import build_workflow_definition, to_execution_scope
from bioflow_ai.models.workflow import ProjectWorkflow
from bioflow_ai.schemas.react_flow import WorkflowDefinition


def new_workflow(
    draft: WorkflowDraft, project_id: int, now: datetime.datetime, graph: WorkflowDefinition | None = None
) -> ProjectWorkflow:
    """Build a project workflow without committing the caller's transaction."""
    if graph is None:
        nodes, edges = draft.nodes, draft.edges
        if not has_canonical_node_ids(nodes):
            nodes, edges, _ = canonicalize_build_graph(nodes, edges)
        graph = build_workflow_definition(nodes, edges, draft.interface)
    return ProjectWorkflow(
        name=f'{now.strftime("%y%m%d")}_{draft.name}(AI)',
        description=draft.description,
        project_id=project_id,
        execution_scope=to_execution_scope(draft.execution_scope),
        workflow=graph,
    )
