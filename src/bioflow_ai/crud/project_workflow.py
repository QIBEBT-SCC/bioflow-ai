from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.models.workflow import ProjectWorkflow
from bioflow_ai.utils.identifiers import UUIDLike, as_uuid


def get(session: Session, project_id: int, workflow_uid: UUIDLike, *, lock: bool = False) -> ProjectWorkflow | None:
    """Return a project workflow, optionally locking it for the transaction."""
    statement = select(ProjectWorkflow).where(
        ProjectWorkflow.project_id == project_id,
        ProjectWorkflow.uid == as_uuid(workflow_uid),
    )
    return session.scalar(statement.with_for_update().execution_options(populate_existing=True) if lock else statement)


def insert(session: Session, project_workflow: ProjectWorkflow) -> ProjectWorkflow:
    """Insert a project workflow."""
    session.add(project_workflow)
    session.flush()
    session.refresh(project_workflow)
    return project_workflow


def list_for_project(
    session: Session, project_id: int, limit: int | None = None, offset: int = 0
) -> Sequence[ProjectWorkflow]:
    """List project definitions in stable creation order."""
    return session.scalars(
        select(ProjectWorkflow)
        .where(ProjectWorkflow.project_id == project_id)
        .order_by(ProjectWorkflow.create_time, ProjectWorkflow.uid)
        .offset(offset)
        .limit(limit)
    ).all()


def exists(session: Session, project_id: int, workflow_uid: UUIDLike) -> bool:
    """Return whether a workflow belongs to a project."""
    return get(session, project_id, workflow_uid) is not None
