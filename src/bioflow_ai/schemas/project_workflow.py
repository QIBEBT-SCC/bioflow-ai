import uuid
from datetime import datetime

from pydantic import BaseModel

from bioflow_ai.schemas.workflow_config import ExecutionScope


class ProjectWorkflowAdd(BaseModel):
    workflow_uid: uuid.UUID


class ProjectWorkflowPublic(BaseModel):
    workflow_uid: uuid.UUID
    workflow_name: str
    execution_scope: ExecutionScope
    import_time: datetime
    enabled: bool
    active_run_count: int = 0
    cancelling_run_count: int = 0


class WorkflowRunResult(BaseModel):
    run_uids: list[uuid.UUID]
    count: int


class WorkflowRunCancelResult(BaseModel):
    run_uids: list[uuid.UUID]
    count: int
