"""Persistence helpers for workflow-editor drafts."""

import datetime

from bioflow_ai.llm.states import WorkflowDraft
from bioflow_ai.llm.workflow_editor.node_ids import canonicalize_build_graph, has_canonical_node_ids
from bioflow_ai.llm.workflow_editor.serialization import build_workflow_definition, to_execution_scope
from bioflow_ai.models.workflow import Workflow
from bioflow_ai.schemas.workflow_config import WorkflowType


def new_workflow(draft: WorkflowDraft, user_id: int, now: datetime.datetime) -> Workflow:
    """Build a new template without committing the caller's transaction."""
    if has_canonical_node_ids(draft.nodes):
        nodes = draft.nodes
        edges = draft.edges
    else:
        nodes, edges, _ = canonicalize_build_graph(draft.nodes, draft.edges)
    workflow_define = build_workflow_definition(nodes, edges, draft.interface)
    return Workflow(
        name=f'{now.strftime("%y%m%d")}_{draft.name}(AI)',
        description=draft.description,
        owner_id=user_id,
        wf_type=WorkflowType.TEMPLATE,
        execution_scope=to_execution_scope(draft.execution_scope),
        workflow=workflow_define,
        public=False,
    )
