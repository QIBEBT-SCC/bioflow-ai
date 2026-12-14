"""Project workflow orchestration services."""

import uuid

from sqlalchemy.orm import Session

from bioflow_ai.crud import project_workflow as project_workflow_crud
from bioflow_ai.crud import workflow as wf_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.models.workflow import ProjectWorkflow
from bioflow_ai.schemas.project_workflow import ProjectWorkflowPublic
from bioflow_ai.services._transaction import committing

_WORKFLOW_NOT_FOUND = 'Workflow not found'
_WORKFLOW_CONFLICT = 'Workflow already exists in this project'
_PROJECT_WORKFLOW_NOT_FOUND = 'Workflow not found in this project'


class ProjectWorkflowError(Exception):
    """Base exception for project-workflow application services."""


class ProjectWorkflowNotFoundError(ProjectWorkflowError):
    """A requested workflow or project association does not exist."""


class ProjectWorkflowConflictError(ProjectWorkflowError):
    """A workflow is already associated with the project."""


def add_workflow_to_project(
    session: Session,
    project_id: int,
    workflow_uid: uuid.UUID,
) -> ProjectWorkflowPublic:
    """Associate an existing workflow template with a project."""
    workflow = wf_crud.get(session, workflow_uid)
    if workflow is None:
        raise ProjectWorkflowNotFoundError(_WORKFLOW_NOT_FOUND)
    if project_workflow_crud.exists(session, project_id, workflow_uid):
        raise ProjectWorkflowConflictError(_WORKFLOW_CONFLICT)

    with committing(session):
        association = project_workflow_crud.insert(
            session,
            ProjectWorkflow(project_id=project_id, workflow_uid=workflow_uid),
        )

    return ProjectWorkflowPublic(
        workflow_uid=workflow.uid,
        workflow_name=workflow.name,
        execution_scope=workflow.execution_scope,
        import_time=association.import_time,
        enabled=association.enabled,
    )


def list_project_workflows(
    session: Session,
    project_id: int,
    limit: int = 20,
    offset: int = 0,
) -> list[ProjectWorkflowPublic]:
    """Return workflow templates imported into a project."""
    rows = project_workflow_crud.list_with_workflows(
        session,
        project_id,
        limit,
        offset,
    )
    active_counts = run_crud.count_active_by_workflow(
        session,
        project_id,
        [association.workflow_uid for association, _ in rows],
    )
    return [
        ProjectWorkflowPublic(
            workflow_uid=association.workflow_uid,
            workflow_name=workflow.name,
            execution_scope=workflow.execution_scope,
            import_time=association.import_time,
            enabled=association.enabled,
            active_run_count=active_counts.get(association.workflow_uid, (0, 0))[0],
            cancelling_run_count=active_counts.get(association.workflow_uid, (0, 0))[1],
        )
        for association, workflow in rows
    ]


def remove_workflow_from_project(session: Session, project_id: int, workflow_uid: uuid.UUID) -> None:
    """Remove a workflow from a project and clean up its run data."""
    with committing(session):
        if project_workflow_crud.get(session, project_id, workflow_uid, lock=True) is None:
            raise ProjectWorkflowNotFoundError(_PROJECT_WORKFLOW_NOT_FOUND)
        run_crud.delete_for_workflow(session, project_id, workflow_uid)
        project_workflow_crud.delete(session, project_id, workflow_uid)
