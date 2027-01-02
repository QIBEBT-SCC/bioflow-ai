"""Schemas and states owned by the durable workflow runtime."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.schemas.react_flow import Edge, WorkflowInterface
from bioflow_ai.schemas.workflow_config import ToolOutput


class RunStatus(StrEnum):
    """User-visible outcome of a workflow run."""

    PENDING = 'pending'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


class NodeRunStatus(StrEnum):
    """Persistent lifecycle of one executable graph node."""

    PENDING = 'pending'
    READY = 'ready'
    QUEUED = 'queued'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    SKIPPED = 'skipped'
    BLOCKED = 'blocked'
    CANCELLED = 'cancelled'


TERMINAL_NODE_STATUSES = {
    NodeRunStatus.SUCCEEDED,
    NodeRunStatus.FAILED,
    NodeRunStatus.SKIPPED,
    NodeRunStatus.BLOCKED,
    NodeRunStatus.CANCELLED,
}

ACTIVE_NODE_STATUSES = {
    NodeRunStatus.PENDING,
    NodeRunStatus.READY,
    NodeRunStatus.QUEUED,
    NodeRunStatus.RUNNING,
}


class NodeRunStatistics(BaseModel):
    """Status counts for the current run generation."""

    total: int = 0
    pending: int = 0
    ready: int = 0
    queued: int = 0
    running: int = 0
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    blocked: int = 0
    cancelled: int = 0
    reused: int = 0


class NodeRunData(BaseModel):
    """Runtime information injected into a workflow node."""

    uid: uuid.UUID
    run_uid: uuid.UUID | None = None
    status: NodeRunStatus
    reused: bool = False
    create_time: datetime | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    control: dict[str, Any] | None = None
    output_states: dict[str, NodeRunStatus] | None = None
    item_statistics: dict[str, int] | None = None


class WorkflowRunRecord(BaseModel):
    """Compact workflow-run response."""

    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    generation: int
    name: str
    owner_id: int
    project_id: int | None
    workflow_uid: uuid.UUID | None
    sample_uid: uuid.UUID | None
    parent_node_uid: uuid.UUID | None = None
    parent_run_uid: uuid.UUID | None = None
    parent_run_name: str | None = None
    parent_node_name: str | None = None
    item_key: str | None = None
    item_name: str | None = None
    base_dir: str
    status: RunStatus
    settled: bool
    cancel_requested: bool = False
    create_time: datetime | None
    start_time: datetime | None
    end_time: datetime | None


class WorkflowRunSummary(WorkflowRunRecord):
    """Lightweight workflow-run response for paginated listings."""

    node_statistics: NodeRunStatistics = Field(default_factory=NodeRunStatistics)
    reused_duration_seconds: float = 0.0


class SubgraphRunState(BaseModel):
    status: NodeRunStatus
    output_states: dict[str, NodeRunStatus] | None = None


class WorkflowRunPublic(WorkflowRunSummary):
    """Run response with graph progress for the current generation."""

    subgraph_states: dict[str, SubgraphRunState] = Field(default_factory=dict)
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    interface: WorkflowInterface | None = None


class WorkflowRunPatch(BaseModel):
    """Incremental runtime patch emitted over SSE without static graph topology."""

    uid: uuid.UUID
    generation: int
    status: RunStatus
    settled: bool
    cancel_requested: bool = False
    start_time: datetime | None = None
    end_time: datetime | None = None
    node_statistics: NodeRunStatistics = Field(default_factory=NodeRunStatistics)
    reused_duration_seconds: float = 0.0
    subgraph_states: dict[str, SubgraphRunState] = Field(default_factory=dict)
    node_runs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    preview_data: dict[str, dict[str, str | int]] = Field(default_factory=dict)


class TimelineTask(BaseModel):
    """Fields displayed by a single timeline row."""

    uid: uuid.UUID
    name: str
    run_name: str
    owner_username: str
    status: NodeRunStatus
    create_time: datetime
    start_time: datetime | None
    end_time: datetime | None


class TaskTimeline(BaseModel):
    """Most recent visible tasks and whether the window was truncated."""

    data: list[TimelineTask]
    has_more: bool


class NodeRunRecord(BaseModel):
    """Task-center projection for one current-generation node execution."""

    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    run_uid: uuid.UUID
    run_name: str
    generation: int
    definition_node_id: str
    node_type: str
    name: str
    track_progress: bool = True
    status: NodeRunStatus
    reused: bool = False
    owner_id: int
    owner_username: str
    project_id: int | None
    workflow_uid: uuid.UUID | None
    sample_uid: uuid.UUID | None
    parent_node_uid: uuid.UUID | None = None
    item_name: str | None = None
    create_time: datetime | None
    start_time: datetime | None
    end_time: datetime | None


class NodeRunPublic(NodeRunRecord):
    """Detailed public state for one current-generation node execution."""

    tool_uid: uuid.UUID | None
    tool_name: str | None
    tool_description: str | None
    base_dir: str | None
    commands: str | None
    error_message: str | None
    tool_output: ToolOutput | None
    system: str | None
    hostname: str | None
    worker_id: str | None
    queued_at: datetime | None
    heartbeat_at: datetime | None


class PaginatedNodeRuns(BaseModel):
    """Paginated current-generation node executions."""

    total: int
    offset: int
    limit: int
    has_more: bool
    data: list[NodeRunRecord]


class PaginatedWorkflowRuns(BaseModel):
    """Paginated workflow runs."""

    total: int
    offset: int
    limit: int
    has_more: bool
    data: list[WorkflowRunSummary]


class WorkflowRunStatistics(BaseModel):
    """Aggregate counts for workflow runs."""

    total: int = 0
    pending: int = 0
    running: int = 0
    succeeded: int = 0
    failed: int = 0
    cancelled: int = 0


class ProjectWorkflowRunRequest(BaseModel):
    """Project execution request; retries and auto-summary are intentionally absent."""

    model_config = ConfigDict(extra='forbid')

    sample_uids: list[uuid.UUID] | None = None
    run_name_prefix: str | None = None


class FilePreviewMetaRequest(BaseModel):
    """Metadata lookup for one file in the active run generation."""

    model_config = ConfigDict(extra='forbid')

    path: str = Field(min_length=1, max_length=4096)
    generation: int = Field(ge=1)
    query: str = Field(default='', max_length=100)


class FilePreviewRegionRequest(BaseModel):
    """A 0-based, half-open genomic viewport."""

    model_config = ConfigDict(extra='forbid')

    path: str = Field(min_length=1, max_length=4096)
    generation: int = Field(ge=1)
    chrom: str = Field(min_length=1, max_length=255)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    bins: int = Field(default=512, ge=1, le=512)
    chrom2: str | None = Field(default=None, min_length=1, max_length=255)
    start2: int | None = Field(default=None, ge=0)
    end2: int | None = Field(default=None, gt=0)
    resolution: int | None = Field(default=None, gt=0)


class FileTablePreviewMetaRequest(BaseModel):
    """Metadata lookup for a CSV or TSV in the active run generation."""

    model_config = ConfigDict(extra='forbid')

    path: str = Field(min_length=1, max_length=4096)
    generation: int = Field(ge=1)


class TablePreviewSort(BaseModel):
    """One server-side table sort key."""

    model_config = ConfigDict(extra='forbid')

    column: str = Field(min_length=1, max_length=1024)
    direction: Literal['asc', 'desc']


class TablePreviewFilter(BaseModel):
    """One bounded, type-aware table filter."""

    model_config = ConfigDict(extra='forbid')

    column: str = Field(min_length=1, max_length=1024)
    operator: Literal['contains', 'equals', 'not_equals', 'gt', 'gte', 'lt', 'lte', 'is_null', 'is_not_null']
    value: str | None = Field(default=None, max_length=1024)


class TablePreviewQueryRequest(BaseModel):
    """A projected, paginated table-preview query."""

    model_config = ConfigDict(extra='forbid')

    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1)
    columns: list[str] = Field(min_length=1)
    sort: TablePreviewSort | None = None
    filters: list[TablePreviewFilter] = Field(default_factory=list)


class TablePreviewProfileRequest(BaseModel):
    """On-demand summary for one table column."""

    model_config = ConfigDict(extra='forbid')

    column: str = Field(min_length=1, max_length=1024)
    filters: list[TablePreviewFilter] = Field(default_factory=list)


class FileTablePreviewQueryRequest(FileTablePreviewMetaRequest, TablePreviewQueryRequest):
    """Query a table in one run generation."""


class FileTablePreviewProfileRequest(FileTablePreviewMetaRequest, TablePreviewProfileRequest):
    """Profile a table in one run generation."""


class FileVcfPreviewMetaRequest(BaseModel):
    """Metadata lookup for a VCF in the active run generation."""

    model_config = ConfigDict(extra='forbid')

    path: str = Field(min_length=1, max_length=4096)
    generation: int = Field(ge=1)


class FileVcfPreviewQueryRequest(FileVcfPreviewMetaRequest):
    """A filtered page of VCF records in file order."""

    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1)
    contig: str | None = Field(default=None, min_length=1, max_length=1024)
    variant_type: Literal['all', 'snp', 'mnv', 'indel', 'sv', 'mixed', 'other'] = 'all'
    filter_status: Literal['all', 'pass', 'filtered', 'unfiltered'] = 'all'
    search: str = Field(default='', max_length=1024)
    min_qual: float | None = None


class FileVcfPreviewDetailRequest(FileVcfPreviewMetaRequest):
    """One VCF record selected by its zero-based body index."""

    record_index: int = Field(ge=0)


class OutputFileItem(BaseModel):
    """One output file in a workflow-run file tree."""

    type: Literal['file'] = 'file'
    path: str
    name: str


class OutputFolderItem(BaseModel):
    """One output folder in a workflow-run file tree."""

    type: Literal['folder'] = 'folder'
    path: str
    name: str
    children: list['OutputFileNode'] = Field(default_factory=list)


OutputFileNode = Annotated[OutputFileItem | OutputFolderItem, Field(discriminator='type')]
OutputFolderItem.model_rebuild()


class NodeRunUpdate(BaseModel):
    """Executor-owned metadata that may be persisted while a node is running."""

    commands: str | None = None
    base_dir: str | None = None
    system: str | None = None
    hostname: str | None = None


class MonitorPublic(BaseModel):
    """Transient container resource sample exposed by the node-run API."""

    model_config = ConfigDict(from_attributes=True)

    cpu_usage: float
    mem_usage: float
    mem_used: float
    io_in: float
    io_out: float
    time: datetime


class MonitorPatch(BaseModel):
    """Replace affected timeline entries and update visible top-level run summaries."""

    changed: list[uuid.UUID]
    tasks: list[TimelineTask]
    runs: list[WorkflowRunSummary]
    statistics: WorkflowRunStatistics | None = None
