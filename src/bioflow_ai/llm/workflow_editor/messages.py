"""Message formatting helpers for workflow-editor tools."""

from bioflow_ai.llm.workflow_editor.serialization import format_execution_scope
from bioflow_ai.models.workflow import ProjectWorkflow


def format_saved_workflows(workflows: list[ProjectWorkflow]) -> str:
    """Format saved workflow records for the tool response."""
    saved_lines = '\n'.join(
        f'- {workflow.name} (`{format_execution_scope(workflow.execution_scope)}`): `{workflow.uid}`'
        for workflow in workflows
    )
    return f'## Saved Workflows ({len(workflows)})\n{saved_lines}'
