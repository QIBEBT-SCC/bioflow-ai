"""Project-owned graphs and explicit snapshot transfer."""

import re
import uuid
from typing import TYPE_CHECKING, cast

from sqlalchemy.orm import Session

from bioflow_ai.crud import project_workflow as crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.models.project import Project
from bioflow_ai.models.workflow import ProjectWorkflow, WorkflowTemplate
from bioflow_ai.schemas.project_workflow import ProjectWorkflowCreate, ProjectWorkflowPublic, ProjectWorkflowUpdate
from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.workflow import catalog, runs
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.services.workflow.validation.resolution import graph_nodes, project_draft_marks, resolve_workflow

if TYPE_CHECKING:
    from bioflow_ai.services.workflow.validation.types import ExecutionScopeName


class InvalidWorkflowError(ValueError):
    """A graph cannot be saved or published."""


def get_workflow(session: Session, project_id: int, uid: uuid.UUID, revision: int | None = None) -> ProjectWorkflow:
    """Read the project record, locking and comparing the reviewed revision on writes."""
    row = crud.get(session, project_id, uid, lock=revision is not None)
    if row is None:
        msg = 'Workflow not found in this project'
        raise runs.WorkflowRunNotFoundError(msg)
    if revision is not None and revision != row.revision:
        msg = 'Workflow changed. Reload before saving or sharing.'
        raise runs.WorkflowRunConflictError(msg)
    return row


def _validate(session: Session, row: ProjectWorkflow, draft_marks: set[str] | None = None) -> None:
    if draft_marks is None:
        draft_marks = project_draft_marks(session, row.project_id, row.uid)
    result = validate_workflow(
        resolve_workflow(
            row.workflow,
            session,
            project_id=row.project_id,
            workflow_uid=row.uid,
            execution_scope=cast('ExecutionScopeName', row.execution_scope.name.lower()),
            fresh=True,
            draft_marks=draft_marks,
        )
    )
    if not result.valid:
        raise InvalidWorkflowError(result.message)


def create_workflow(session: Session, project_id: int, data: ProjectWorkflowCreate) -> ProjectWorkflow:
    """Save a new project graph without indexing it."""
    with committing(session):
        session.get(Project, project_id, with_for_update=True)
        return stage_workflow(session, project_id, data)


def stage_workflow(
    session: Session,
    project_id: int,
    data: ProjectWorkflowCreate,
    *,
    enabled: bool = True,
    draft_marks: set[str] | None = None,
) -> ProjectWorkflow:
    """Validate and stage a graph in the caller's transaction."""
    row = ProjectWorkflow(
        project_id=project_id,
        name=data.name.strip(),
        description=data.description,
        execution_scope=data.execution_scope,
        workflow=data.workflow.model_copy(deep=True),
        enabled=enabled,
    )
    _validate(session, row, draft_marks)
    return crud.insert(session, row)


def update_workflow(session: Session, project_id: int, uid: uuid.UUID, data: ProjectWorkflowUpdate) -> ProjectWorkflow:
    """Apply a revision-checked edit to one project workflow."""
    with committing(session):
        session.get(Project, project_id, with_for_update=True)
        row = get_workflow(session, project_id, uid, data.revision)
        enabling = not row.enabled and data.enabled
        for key in data.model_fields_set - {'revision'}:
            if (value := getattr(data, key)) is not None:
                setattr(row, key, value)
        if enabling or data.model_fields_set - {'revision', 'enabled'}:
            _validate(session, row)
    return row


def import_template(session: Session, project_id: int, uid: uuid.UUID) -> ProjectWorkflow:
    """Only a shared snapshot can supply an import."""
    template = session.get(WorkflowTemplate, uid, with_for_update={'read': True})
    if template is None:
        msg = 'Shared template not found'
        raise runs.WorkflowRunNotFoundError(msg)
    return create_workflow(session, project_id, ProjectWorkflowCreate.model_validate(template, from_attributes=True))


_PRIVATE_KEYS = {
    'project_id',
    'sample_uid',
    'sample_name',
    'run_uid',
    'workflow_uid',
    'base_dir',
    'output_dir',
    'token',
    'password',
    'secret',
    'api_key',
    'access_key',
    'authorization',
}
_PRIVATE_VALUE = re.compile(
    r'(?i)(?:file://|(?:^|[\s="\x27])(?:/[^/\s]|~/|[a-z]:[\\/])|(?:password|secret|api[_-]?key|token)\s*[:=]|bearer\s+\S+|://[^/\s]+:[^/\s]+@)'
)


def _check_content(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in _PRIVATE_KEYS and child:
                msg = f'Remove private field {key} before sharing.'
                raise InvalidWorkflowError(msg)
            _check_content(child)
    elif isinstance(value, list):
        for child in value:
            _check_content(child)
    elif isinstance(value, str) and _PRIVATE_VALUE.search(value):
        msg = 'Remove local paths or credentials before sharing.'
        raise InvalidWorkflowError(msg)


async def share_workflow(
    session: Session, project_id: int, uid: uuid.UUID, revision: int, user_id: int
) -> WorkflowTemplate:
    """Publish exactly the reviewed persisted graph, with detached embedded snapshots."""
    row = get_workflow(session, project_id, uid, revision)
    _validate(session, row)
    graph = row.workflow.model_dump(mode='json')
    _check_content([row.name, row.description, graph])
    for node in graph_nodes(graph):
        data = node['data']
        refs = [data.get(k) for k in ('file_path', 'r1', 'r2') if data.get(k)]
        if node['type'] in {'resource_db', 'resource_frozen_path'} or any(
            not re.fullmatch(r'(sample|proj):[\w.-]+', str(ref)) for ref in refs
        ):
            msg = f'Node {node["id"]} requires a local resource. Use a logical sample or project binding.'
            raise InvalidWorkflowError(msg)

    def detach(value: object) -> None:
        if isinstance(value, dict):
            if value.get('type') in ('subgraph', 'foreach') and isinstance(value.get('data'), dict):
                value['data'].pop('source_uid', None)
            for child in value.values():
                detach(child)
        elif isinstance(value, list):
            for child in value:
                detach(child)

    detach(graph)
    template = WorkflowTemplate(
        owner_id=user_id,
        name=row.name,
        description=row.description,
        execution_scope=row.execution_scope,
        workflow=WorkflowDefinition.model_validate(graph),
    )
    return await catalog.create_workflow(session, template)


def list_project_workflows(
    session: Session, project_id: int, limit: int = 20, offset: int = 0
) -> list[ProjectWorkflowPublic]:
    """Return project summaries and generation activity."""
    rows = crud.list_for_project(session, project_id, limit, offset)
    counts = run_crud.count_active_by_workflow(session, project_id, [row.uid for row in rows])
    return [
        ProjectWorkflowPublic(
            workflow_uid=row.uid,
            workflow_name=row.name,
            execution_scope=row.execution_scope,
            create_time=row.create_time,
            update_time=row.update_time,
            revision=row.revision,
            enabled=row.enabled,
            active_run_count=counts.get(row.uid, (0, 0))[0],
            cancelling_run_count=counts.get(row.uid, (0, 0))[1],
        )
        for row in rows
    ]


def remove_workflow_from_project(session: Session, project_id: int, workflow_uid: uuid.UUID) -> None:
    """Remove a settled workflow and its project-local outputs under one lock."""
    runs.reset_project_workflow_runs(session, project_id, workflow_uid, delete_definition=True)
