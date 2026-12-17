import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.schemas.workflow_config import ExecutionScope


class ProjectWorkflowCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, pattern=r'\S')
    description: str = ''
    execution_scope: ExecutionScope
    workflow: WorkflowDefinition


class Revision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=1)


class ProjectWorkflowUpdate(Revision):
    name: str | None = Field(None, min_length=1, pattern=r'\S')
    description: str | None = None
    execution_scope: ExecutionScope | None = None
    workflow: WorkflowDefinition | None = None
    enabled: bool | None = None


class ProjectWorkflowDetail(ProjectWorkflowCreate):
    model_config = ConfigDict(from_attributes=True)
    uid: uuid.UUID
    project_id: int
    enabled: bool
    revision: int
    create_time: datetime
    update_time: datetime


class ProjectWorkflowImport(BaseModel):
    template_uid: uuid.UUID


class ProjectWorkflowPublic(BaseModel):
    workflow_uid: uuid.UUID
    workflow_name: str
    execution_scope: ExecutionScope
    create_time: datetime
    update_time: datetime
    revision: int
    enabled: bool
    active_run_count: int = 0
    cancelling_run_count: int = 0


class WorkflowRunResult(BaseModel):
    run_uids: list[uuid.UUID]
    count: int


class WorkflowRunCancelResult(BaseModel):
    run_uids: list[uuid.UUID]
    count: int
