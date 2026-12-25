"""Pydantic schemas and enums for the downstream analysis subsystem."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.downstream_runtime.models import FreshnessStatus, HandleKind, ParamKind, ReturnKind
from bioflow_ai.schemas.workflow_run import OutputFileNode, TablePreviewFilter, TablePreviewSort


class DownstreamTriggerMode(StrEnum):
    """How a downstream workflow run was triggered."""

    FULL = 'full'
    SINGLE_NODE = 'single_node'
    FROM_NODE = 'from_node'
    AGENT_STEP = 'agent_step'


class DownstreamRunStatus(StrEnum):
    """Lifecycle status of a downstream workflow run."""

    PENDING = 'pending'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


class DownstreamNodeRunStatus(StrEnum):
    """Execution outcome of one node within a downstream run."""

    PENDING = 'pending'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    CACHED = 'cached'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


TERMINAL_DOWNSTREAM_RUN_STATUSES = frozenset(
    {
        DownstreamRunStatus.SUCCEEDED,
        DownstreamRunStatus.FAILED,
        DownstreamRunStatus.CANCELLED,
    }
)
ACTIVE_DOWNSTREAM_RUN_STATUSES = frozenset(
    {
        DownstreamRunStatus.PENDING,
        DownstreamRunStatus.RUNNING,
    }
)


class DownstreamHandlePublic(BaseModel):
    """Input or output handle exposed by a downstream node."""

    name: str
    kind: HandleKind
    required: bool = True


class DownstreamParamPublic(BaseModel):
    """Scalar parameter parsed from a node's ``run(...)`` signature."""

    name: str
    kind: ParamKind
    required: bool
    default: Any = None
    options: list[Any] = Field(default_factory=list)


class DownstreamDiagnosticPublic(BaseModel):
    """Validation or AST signature diagnostic."""

    level: Literal['error', 'warning']
    code: str
    message: str
    node_id: str | None = None
    line: int | None = None
    column: int | None = None


class ParseSignatureRequest(BaseModel):
    """Stateless AST signature inspection request."""

    model_config = ConfigDict(extra='forbid')

    node_type: Literal['ds_sample_collection', 'ds_project_file', 'ds_transform', 'ds_plot', 'ds_export', 'ds_code']
    code: str = ''


class ParseSignatureResponse(BaseModel):
    """Stateless AST signature inspection result."""

    input_handles: list[DownstreamHandlePublic] = Field(default_factory=list)
    output_handles: list[DownstreamHandlePublic] = Field(default_factory=list)
    params: list[DownstreamParamPublic] = Field(default_factory=list)
    has_output_dir: bool = False
    return_kind: ReturnKind = 'none'
    diagnostics: list[DownstreamDiagnosticPublic] = Field(default_factory=list)
    is_valid: bool = True


class AvailableSampleCollection(BaseModel):
    """Materialized ``sample_mark`` collection available for downstream input."""

    mark_name: str
    sample_count: int
    rel_path: str


class AvailableProjectFile(BaseModel):
    """Registered project file or materialized dynamic ``project_mark``."""

    keyword: str
    description: str = ''
    is_dynamic: bool
    is_dir: bool
    rel_path: str
    producer_workflow_uid: uuid.UUID | None = None
    producer_run_uid: uuid.UUID | None = None


class AvailableInputsResponse(BaseModel):
    """Project-level upstream outputs and static files visible to downstream workflows."""

    sample_collections: list[AvailableSampleCollection] = Field(default_factory=list)
    project_marks: list[AvailableProjectFile] = Field(default_factory=list)
    project_files: list[AvailableProjectFile] = Field(default_factory=list)


class DownstreamNodePosition(BaseModel):
    """Canvas coordinates for one downstream node."""

    model_config = ConfigDict(extra='forbid')

    x: float
    y: float


class DownstreamNodePayload(BaseModel):
    """Full node payload accepted by ``PUT /{wf_uid}``."""

    model_config = ConfigDict(extra='forbid')

    id: str = Field(min_length=1, max_length=128)
    type: Literal['ds_sample_collection', 'ds_project_file', 'ds_transform', 'ds_plot', 'ds_export', 'ds_code']
    mark_name: str | None = None
    keyword: str | None = None
    output: str | None = None
    label: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    code: str | None = None


class DownstreamEdgePayload(BaseModel):
    """Directed edge between two downstream node handles."""

    model_config = ConfigDict(extra='forbid')

    source_node: str = Field(min_length=1, max_length=128)
    source_handle: str = Field(min_length=1, max_length=128)
    target_node: str = Field(min_length=1, max_length=128)
    target_handle: str = Field(min_length=1, max_length=128)


class DownstreamWorkflowCreate(BaseModel):
    """Request body to initialize a new downstream workflow workspace."""

    model_config = ConfigDict(extra='forbid')

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default='', max_length=2000)
    init_env: bool = True


class DownstreamWorkflowReplace(BaseModel):
    """Full replacement payload for ``PUT /{wf_uid}`` (protected by ``If-Match``)."""

    model_config = ConfigDict(extra='forbid')

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    nodes: list[DownstreamNodePayload] = Field(default_factory=list)
    edges: list[DownstreamEdgePayload] = Field(default_factory=list)
    ui_layout: dict[str, DownstreamNodePosition] | None = None
    pyproject_toml: str | None = None


class DownstreamNodePatch(BaseModel):
    """Fine-grained node update payload for ``PATCH /{wf_uid}/nodes/{node_id}``."""

    model_config = ConfigDict(extra='forbid')

    code: str | None = None
    params: dict[str, Any] | None = None
    output: str | None = None
    label: str | None = None
    mark_name: str | None = None
    keyword: str | None = None


class DownstreamLayoutPatch(BaseModel):
    """Update canvas node positions without modifying workspace files."""

    model_config = ConfigDict(extra='forbid')

    ui_layout: dict[str, DownstreamNodePosition]


class DownstreamExecuteRequest(BaseModel):
    """Request body to dispatch a downstream execution run."""

    model_config = ConfigDict(extra='forbid')

    mode: Literal['full', 'single_node', 'from_node'] = 'full'
    target_node_id: str | None = None


class DownstreamNodeRunPublic(BaseModel):
    """Persisted execution record for one node in one run."""

    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    run_uid: uuid.UUID
    node_id: str
    node_type: str
    status: DownstreamNodeRunStatus
    fingerprint: str | None = None
    output_kind: ReturnKind = 'none'
    output_path: str | None = None
    extra_outputs: dict[str, Any] = Field(default_factory=dict)
    log_path: str | None = None
    error_message: str | None = None
    duration_ms: int = 0
    update_time: datetime


class DownstreamRunPublic(BaseModel):
    """Summary of one downstream workflow run."""

    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    workflow_uid: uuid.UUID
    project_id: int
    owner_id: int
    trigger_mode: DownstreamTriggerMode
    target_node_id: str | None = None
    status: DownstreamRunStatus
    celery_task_id: str | None = None
    env_hash: str | None = None
    error_message: str | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    create_time: datetime


class DownstreamRunDetail(DownstreamRunPublic):
    """Run record with per-node statuses and log paths."""

    node_runs: list[DownstreamNodeRunPublic] = Field(default_factory=list)


class DownstreamNodePublic(BaseModel):
    """Live AST-parsed node state returned in ``GET /{wf_uid}``."""

    id: str
    type: str
    mark_name: str | None = None
    keyword: str | None = None
    output: str | None = None
    label: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    code: str | None = None
    input_handles: list[DownstreamHandlePublic] = Field(default_factory=list)
    output_handles: list[DownstreamHandlePublic] = Field(default_factory=list)
    params_spec: list[DownstreamParamPublic] = Field(default_factory=list)
    has_output_dir: bool = False
    return_kind: ReturnKind = 'none'
    freshness: FreshnessStatus = 'missing'
    fingerprint: str | None = None
    artifact_summary: dict[str, Any] | None = None
    diagnostics: list[DownstreamDiagnosticPublic] = Field(default_factory=list)


class DownstreamWorkflowSummary(BaseModel):
    """Summary card item returned by ``GET /downstream``."""

    uid: uuid.UUID
    project_id: int
    owner_id: int
    name: str
    description: str
    node_count: int = 0
    latest_run: DownstreamRunPublic | None = None
    outputs_preview: list[str] = Field(default_factory=list)
    create_time: datetime
    update_time: datetime


class DownstreamWorkflowDetail(BaseModel):
    """Full live-parsed downstream workflow view returned by ``GET /{wf_uid}``."""

    uid: uuid.UUID
    project_id: int
    owner_id: int
    name: str
    description: str
    ui_layout: dict[str, DownstreamNodePosition] = Field(default_factory=dict)
    nodes: list[DownstreamNodePublic] = Field(default_factory=list)
    edges: list[DownstreamEdgePayload] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    dev_dependencies: list[str] = Field(default_factory=list)
    pyproject_toml: str = ''
    env_hash: str
    revision: str
    diagnostics: list[DownstreamDiagnosticPublic] = Field(default_factory=list)
    latest_run: DownstreamRunPublic | None = None
    is_locked: bool = False
    create_time: datetime
    update_time: datetime


class DownstreamNodePatchResponse(BaseModel):
    """Response from ``PATCH /{wf_uid}/nodes/{node_id}``."""

    node: DownstreamNodePublic
    revision: str
    freshness: FreshnessStatus
    diagnostics: list[DownstreamDiagnosticPublic] = Field(default_factory=list)


class DownstreamEnvSyncResponse(BaseModel):
    """Response from ``POST /{wf_uid}/env/sync``."""

    synced: bool
    env_hash: str
    log: str


class DownstreamNodeLogResponse(BaseModel):
    """Log contents for one node in a historical run."""

    run_uid: uuid.UUID
    node_id: str
    log_path: str
    content: str
    offset: int
    start_offset: int = 0
    total_bytes: int = 0
    truncated: bool = False


class DownstreamTableQueryRequest(BaseModel):
    """Filter/sort/page request against a node's cached Parquet table."""

    model_config = ConfigDict(extra='forbid')

    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=50, ge=1, le=500)
    columns: list[str] | None = None
    sort: TablePreviewSort | None = None
    filters: list[TablePreviewFilter] = Field(default_factory=list)


class DownstreamTableProfileRequest(BaseModel):
    """Column profiling request against a node's cached Parquet table."""

    model_config = ConfigDict(extra='forbid')

    column: str = Field(min_length=1, max_length=1024)
    filters: list[TablePreviewFilter] = Field(default_factory=list)


class DownstreamOutputsListResponse(BaseModel):
    """File tree under the workflow's ``outputs/`` directory."""

    items: list[OutputFileNode] = Field(default_factory=list)
