import shutil
from pathlib import Path

from sqlalchemy.orm import Session

from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import project as project_crud
from bioflow_ai.crud import projetc_tag as tag_crud
from bioflow_ai.models.project import Project, ProjectTag
from bioflow_ai.schemas.project import ProjectCreateProp, ProjectUpdate, TagProp
from bioflow_ai.services._transaction import committing

STORAGE_PATH = get_settings().persistent.storage.STORAGE_PATH


class ProjectServiceError(ValueError):
    """Base error for project application operations."""


class ProjectNotFoundError(ProjectServiceError):
    """Raised when a requested project does not exist."""


class ProjectPermissionError(ProjectServiceError):
    """Raised when a user cannot mutate a project."""


def create_tag(session: Session, data: TagProp) -> ProjectTag:
    """Create and commit a project tag."""
    tag = ProjectTag(name=data.name, color=data.color)
    with committing(session):
        tag_crud.insert(session, tag)
    return tag


def create_project(session: Session, data: ProjectCreateProp, owner_id: int) -> Project:
    """Create a project, commit it, then create its storage directory."""
    with committing(session):
        project = stage_project(session, data, owner_id)
    create_project_storage(session, project.id)
    return project


def stage_project(session: Session, data: ProjectCreateProp, owner_id: int) -> Project:
    """Stage a project in the caller's transaction and populate its ID."""
    tags = list(tag_crud.get_all_by_id(session, data.tag_ids))
    project = Project(
        owner_id=owner_id,
        name=data.name,
        description=data.description,
        public=data.public,
        tags=tags,
    )
    return project_crud.insert(session, project)


def create_project_storage(session: Session, project_id: int) -> None:
    """Compensate a failed directory creation by deleting the new project and its graphs."""
    project_path = Path(STORAGE_PATH) / 'proj' / str(project_id)
    try:
        project_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        with committing(session):
            project_crud.delete(session, project_id)
        raise


def update_project(
    session: Session,
    project_id: int,
    data: ProjectUpdate,
    *,
    current_user_id: int,
    is_admin: bool = False,
) -> Project:
    """Authorize, update, and commit project metadata."""
    project = session.get(Project, project_id)
    if project is None:
        raise ProjectNotFoundError
    if project.owner_id != current_user_id and not is_admin:
        raise ProjectPermissionError
    with committing(session):
        updated = project_crud.update(session, project_id, data)
    if updated is None:
        raise ProjectNotFoundError
    return updated


def delete_project(session: Session, project_id: int) -> None:
    """Delete a project, commit it, then remove its storage directory."""
    with committing(session):
        project_crud.delete(session, project_id)
    project_path = Path(STORAGE_PATH) / 'proj' / str(project_id)
    shutil.rmtree(project_path)


def star_project(session: Session, user_id: int, project_id: int) -> None:
    """Commit an idempotent project star operation."""
    with committing(session):
        project_crud.star_project(session, user_id, project_id)


def unstar_project(session: Session, user_id: int, project_id: int) -> None:
    """Commit an idempotent project unstar operation."""
    with committing(session):
        project_crud.unstar_project(session, user_id, project_id)
