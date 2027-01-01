import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

MAX_IMAGES = 4
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_EDGE = 2048
MAX_PDF_BYTES = 20 * 1024 * 1024


class AgentName(StrEnum):
    AUTO = 'auto'
    AUTO_EXECUTOR = 'auto-executor'
    WORKFLOW_EDITOR = 'workflow-editor'
    WORKFLOW_ASSISTANT = 'workflow-assistant'
    DOWNSTREAM_BUILDER = 'downstream-builder'
    PROJECT_PLANNER = 'project-planner'
    TOOL_GENERATOR = 'tool-generator'


NODE_SUPPORTED_AGENTS = frozenset(
    {AgentName.AUTO, AgentName.AUTO_EXECUTOR, AgentName.WORKFLOW_EDITOR, AgentName.WORKFLOW_ASSISTANT}
)


class UserLanguage(StrEnum):
    ZH = 'zh'
    EN = 'en'


class AgentRunStatus(StrEnum):
    QUEUED = 'queued'
    RUNNING = 'running'
    WAITING_INPUT = 'waiting_input'
    CANCEL_REQUESTED = 'cancel_requested'
    CANCELLED = 'cancelled'
    COMPLETED = 'completed'
    FAILED = 'failed'


ACTIVE_AGENT_RUN_STATUSES = frozenset(
    {
        AgentRunStatus.QUEUED,
        AgentRunStatus.RUNNING,
        AgentRunStatus.WAITING_INPUT,
        AgentRunStatus.CANCEL_REQUESTED,
    }
)
TERMINAL_AGENT_RUN_STATUSES = frozenset({AgentRunStatus.CANCELLED, AgentRunStatus.COMPLETED, AgentRunStatus.FAILED})


class AgentEventType(StrEnum):
    QUEUED = 'run.queued'
    STARTED = 'run.started'
    PROGRESS = 'run.progress'
    USAGE = 'run.usage'
    INTERRUPTED = 'run.interrupted'
    RESOURCE_CHANGED = 'resource.changed'
    CANCEL_REQUESTED = 'run.cancel_requested'
    CANCELLED = 'run.cancelled'
    COMPLETED = 'run.completed'
    FAILED = 'run.failed'
    INPUT_QUEUED = 'run.input_queued'
    INPUT_APPLIED = 'run.input_applied'
    INPUT_CLOSED = 'run.input_closed'


class TextMessagePart(BaseModel):
    type: Literal['text'] = 'text'
    text: str


class ImageMessagePart(BaseModel):
    """Snapshot metadata with a file preview URL."""

    type: Literal['image'] = 'image'
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), min_length=1, max_length=64)
    url: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 128)
    media_type: Literal['image/png', 'image/jpeg', 'image/webp']
    filename: str = Field(default='image', max_length=255)
    width: int = Field(ge=1, le=MAX_IMAGE_EDGE)
    height: int = Field(ge=1, le=MAX_IMAGE_EDGE)
    source_format: Literal['PNG', 'JPEG', 'WEBP', 'TIFF', 'SVG']
    page: int = Field(default=1, ge=1)
    page_count: int = Field(default=1, ge=1)
    conversion_note: str | None = Field(default=None, max_length=500)


class PDFMessagePart(BaseModel):
    """A PDF attachment referencing the existing file registry and its S3 object."""

    type: Literal['pdf'] = 'pdf'
    id: int = Field(ge=1)
    file_id: str = Field(min_length=1, max_length=512)
    filename: str = Field(min_length=1, max_length=255)


class WorkflowNodeReference(BaseModel):
    """Address one node in the saved graph of one run generation."""

    run_uid: uuid.UUID
    generation: int = Field(ge=1)
    subgraph_path: list[Annotated[str, Field(min_length=1, max_length=512)]] = Field(
        default_factory=list, max_length=32
    )
    node_id: str = Field(min_length=1, max_length=512)


class WorkflowNodeMessagePart(WorkflowNodeReference):
    """A node reference with server-resolved display labels, without result snapshots."""

    type: Literal['workflow_node'] = 'workflow_node'
    name: str
    node_type: str
    subgraph_labels: list[str] = Field(default_factory=list)


class FileReferencePart(BaseModel):
    """Public metadata for an assistant file, without the stored source locator."""

    type: Literal['file_ref'] = 'file_ref'
    id: str
    href: str
    filename: str
    label: str
    kind: Literal['image', 'markdown', 'table', 'pdf', 'json', 'text', 'file']
    size: int


class AgentMessagePublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    session_uid: uuid.UUID
    run_uid: uuid.UUID
    role: Literal['user', 'assistant']
    parts: list[TextMessagePart | ImageMessagePart | PDFMessagePart | WorkflowNodeMessagePart | FileReferencePart]
    create_time: datetime


class AgentRunPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    session_uid: uuid.UUID
    project_id: int | None
    agent_name: AgentName
    status: AgentRunStatus
    interrupt_payload: dict[str, Any] | None
    result_payload: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    cancel_requested: bool
    heartbeat_at: datetime | None
    retry_of_uid: uuid.UUID | None
    create_time: datetime
    start_time: datetime | None
    end_time: datetime | None
    update_time: datetime


class AgentSessionPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    uid: uuid.UUID
    owner_id: int
    project_id: int | None
    title: str
    create_time: datetime
    update_time: datetime
    latest_run: AgentRunPublic | None = None
    has_waiting_execution: bool = False


class AgentSessionPage(BaseModel):
    limit: int
    has_more: bool
    next_cursor: datetime | None
    data: list[AgentSessionPublic]


class AgentSessionCreate(BaseModel):
    project_id: int | None = None
    title: str = Field(default='', max_length=200)


class AgentSessionUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class AgentLanguagePreference(BaseModel):
    language: UserLanguage | None = None

    @field_validator('language', mode='before')
    @classmethod
    def normalize_empty_language(cls, value: Any) -> Any:
        """Treat an omitted or blank language as no language preference."""
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value


class AgentRunCreate(AgentLanguagePreference):
    agent_name: AgentName = AgentName.AUTO
    text: str = Field(default='', max_length=100_000)
    images: list[ImageMessagePart] = Field(default_factory=list, max_length=MAX_IMAGES)
    pdfs: list[PDFMessagePart] = Field(default_factory=list, max_length=MAX_IMAGES)
    node: WorkflowNodeReference | None = None
    workflow_uid: uuid.UUID | None = None
    source_run_uid: uuid.UUID | None = None
    downstream_workflow_uid: uuid.UUID | None = None
    retry_of_uid: uuid.UUID | None = None

    @field_validator('agent_name', mode='before')
    @classmethod
    def normalize_empty_agent_name(cls, value: Any) -> Any:
        """Default omitted or blank agent names to automatic routing."""
        if value is None:
            return AgentName.AUTO
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or AgentName.AUTO
        return value

    @model_validator(mode='after')
    def validate_request(self) -> 'AgentRunCreate':
        """Require non-empty text for every run and restrict node/downstream attachments to supported agents."""
        if not self.text.strip():
            message = 'A non-empty text request is required'
            raise ValueError(message)
        if self.node is not None and self.agent_name not in NODE_SUPPORTED_AGENTS:
            message = (
                'Node attachments are only supported by auto, auto-executor, workflow-assistant and workflow-editor.'
            )
            raise ValueError(message)
        if self.workflow_uid is not None and (
            self.agent_name not in {AgentName.AUTO, AgentName.AUTO_EXECUTOR, AgentName.WORKFLOW_EDITOR}
            or self.source_run_uid is not None
            or self.downstream_workflow_uid is not None
        ):
            message = 'workflow_uid requires auto, auto-executor or workflow-editor without another target.'
            raise ValueError(message)
        if self.source_run_uid is not None and self.downstream_workflow_uid is not None:
            message = 'source_run_uid and downstream_workflow_uid cannot both be provided.'
            raise ValueError(message)
        if self.downstream_workflow_uid is not None and self.agent_name not in {
            AgentName.AUTO,
            AgentName.AUTO_EXECUTOR,
            AgentName.DOWNSTREAM_BUILDER,
        }:
            message = 'downstream_workflow_uid is only supported by auto, auto-executor and downstream-builder.'
            raise ValueError(message)
        return self


class AgentRunInput(BaseModel):
    """One idempotent text correction for an active workflow edit."""

    message_uid: uuid.UUID
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100_000)]


class AgentRunResume(AgentLanguagePreference):
    approved: bool = False
    feedback: str | None = Field(default=None, max_length=100_000)

    @model_validator(mode='after')
    def validate_resume_input(self) -> 'AgentRunResume':
        """Require either explicit approval or non-empty feedback, never both."""
        has_feedback = bool(self.feedback and self.feedback.strip())
        if self.approved and has_feedback:
            message = 'feedback cannot be provided when approved is true'
            raise ValueError(message)
        if not self.approved and not has_feedback:
            message = 'feedback is required when approved is false'
            raise ValueError(message)
        return self


class AgentRunRetry(AgentLanguagePreference):
    pass


class AgentEventPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_uid: uuid.UUID
    event_type: AgentEventType
    payload: dict[str, Any]
    create_time: datetime


class AgentRunDispatchResponse(BaseModel):
    run: AgentRunPublic
