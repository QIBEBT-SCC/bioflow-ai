import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Enum, ForeignKey, Index, UniqueConstraint, false, text, true
from sqlalchemy.orm import Mapped, mapped_column, relationship

from bioflow_ai.models.base import Base
from bioflow_ai.models.decorator.special_field import IntEnumType, PydanticJson
from bioflow_ai.models.project import Project
from bioflow_ai.models.resource import Sample
from bioflow_ai.models.tools import ToolDefine
from bioflow_ai.models.user import User
from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.schemas.workflow_config import ExecutionScope, ToolOutput, WorkflowType
from bioflow_ai.schemas.workflow_run import NodeRunStatus, RunStatus
from bioflow_ai.utils.system import random_uid, utc_now


class GraphFields:
    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    name: Mapped[str]
    description: Mapped[str]
    execution_scope: Mapped[ExecutionScope] = mapped_column(
        IntEnumType(ExecutionScope), default=ExecutionScope.SAMPLE_LEVEL
    )
    workflow: Mapped[WorkflowDefinition] = mapped_column(PydanticJson(WorkflowDefinition))
    create_time: Mapped[datetime] = mapped_column(default=utc_now)


class WorkflowTemplate(GraphFields, Base):
    """Public snapshot, independent of its publishing project."""

    __tablename__ = 'workflow_templates'
    __table_args__ = (Index('ix_workflow_templates_created', 'create_time', 'uid'),)
    owner_id: Mapped[int] = mapped_column(ForeignKey(User.id), index=True)
    wf_type = WorkflowType.TEMPLATE
    public = True


class Subgraph(GraphFields, Base):
    __tablename__ = 'subgraphs'
    __table_args__ = (Index('ix_subgraphs_created', 'create_time', 'uid'),)
    owner_id: Mapped[int] = mapped_column(ForeignKey(User.id), index=True)
    public: Mapped[bool] = mapped_column(default=False)
    wf_type = WorkflowType.SUBMODULE


class ProjectWorkflow(GraphFields, Base):
    __tablename__ = 'project_workflows'
    __table_args__ = (
        Index('ix_project_workflows_created', 'project_id', 'create_time', 'uid'),
        UniqueConstraint('project_id', 'storage_uid', name='uq_project_workflow_storage'),
    )
    project_id: Mapped[int] = mapped_column(ForeignKey(Project.id, ondelete='CASCADE'))
    storage_uid: Mapped[uuid.UUID] = mapped_column(default=random_uid)
    enabled: Mapped[bool] = mapped_column(default=True)
    update_time: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now)
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {'version_id_col': revision}  # noqa: RUF012


class WorkflowRun(Base):
    """One reusable project/sample run identity and its active generation."""

    __tablename__ = 'workflow_runs'
    __table_args__ = (
        Index('ix_workflow_runs_owner_created', 'owner_id', 'create_time'),
        Index('uq_workflow_runs_foreach_item', 'parent_node_uid', 'item_key', unique=True),
        Index(
            'uq_workflow_runs_sample',
            'project_id',
            'workflow_uid',
            'sample_uid',
            unique=True,
            postgresql_where=text('sample_uid IS NOT NULL'),
        ),
        Index(
            'uq_workflow_runs_project',
            'project_id',
            'workflow_uid',
            unique=True,
            postgresql_where=text('sample_uid IS NULL AND project_id IS NOT NULL AND workflow_uid IS NOT NULL'),
        ),
    )

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    generation: Mapped[int] = mapped_column(default=1, nullable=False)
    name: Mapped[str]
    owner_id: Mapped[int] = mapped_column(ForeignKey(User.id))
    project_id: Mapped[int | None] = mapped_column(ForeignKey(Project.id, ondelete='CASCADE'), default=None)
    workflow_uid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey(ProjectWorkflow.uid, ondelete='SET NULL'),
        default=None,
    )
    sample_uid: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(Sample.uid, ondelete='SET NULL'), default=None)
    parent_node_uid: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey('workflow_node_runs.uid', ondelete='CASCADE'), default=None
    )
    item_key: Mapped[str | None] = mapped_column(default=None)
    item_index: Mapped[int | None] = mapped_column(default=None)
    item_name: Mapped[str | None] = mapped_column(default=None)
    base_dir: Mapped[str]
    workflow: Mapped[WorkflowDefinition] = mapped_column(PydanticJson(WorkflowDefinition), nullable=False)
    status: Mapped[RunStatus] = mapped_column(
        Enum(RunStatus, native_enum=False, length=16),
        default=RunStatus.PENDING,
        nullable=False,
    )
    settled: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    cancel_requested: Mapped[bool] = mapped_column(default=False, server_default=false(), nullable=False)
    create_time: Mapped[datetime] = mapped_column(default=utc_now)
    start_time: Mapped[datetime | None] = mapped_column(default=None)
    end_time: Mapped[datetime | None] = mapped_column(default=None)

    node_runs: Mapped[list['NodeRun']] = relationship(
        back_populates='run',
        foreign_keys='NodeRun.run_uid',
        cascade='all, delete-orphan',
        passive_deletes=True,
    )


class NodeRun(Base):
    """Execution state for one executable node in one run generation."""

    __tablename__ = 'workflow_node_runs'
    __table_args__ = (
        UniqueConstraint('run_uid', 'definition_node_id', name='uq_node_run_definition'),
        Index('ix_node_runs_run_status', 'run_uid', 'status'),
        Index('ix_node_runs_heartbeat', 'status', 'heartbeat_at'),
    )

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    run_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(WorkflowRun.uid, ondelete='CASCADE'), nullable=False)
    definition_node_id: Mapped[str]
    node_type: Mapped[str]
    name: Mapped[str]
    position_index: Mapped[int]
    track_progress: Mapped[bool] = mapped_column(default=True, server_default=true(), nullable=False)
    prepared_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[NodeRunStatus] = mapped_column(
        Enum(NodeRunStatus, native_enum=False, length=16),
        default=NodeRunStatus.PENDING,
        nullable=False,
    )
    tool_uid: Mapped[uuid.UUID | None] = mapped_column(ForeignKey(ToolDefine.uid), default=None)
    base_dir: Mapped[str | None] = mapped_column(default=None)
    commands: Mapped[str | None] = mapped_column(default=None)
    error_message: Mapped[str | None] = mapped_column(default=None)
    tool_output: Mapped[ToolOutput | None] = mapped_column(PydanticJson(ToolOutput), default=None, nullable=True)
    system: Mapped[str | None] = mapped_column(default=None)
    hostname: Mapped[str | None] = mapped_column(default=None)
    worker_id: Mapped[str | None] = mapped_column(default=None)
    create_time: Mapped[datetime] = mapped_column(default=utc_now)
    queued_at: Mapped[datetime | None] = mapped_column(default=None)
    start_time: Mapped[datetime | None] = mapped_column(default=None)
    heartbeat_at: Mapped[datetime | None] = mapped_column(default=None)
    end_time: Mapped[datetime | None] = mapped_column(default=None)

    run: Mapped[WorkflowRun] = relationship(back_populates='node_runs', foreign_keys=[run_uid])


class NodeDependency(Base):
    """One data-binding edge between two node runs."""

    __tablename__ = 'workflow_node_dependencies'
    __table_args__ = (
        UniqueConstraint(
            'run_uid',
            'source_node_uid',
            'source_handle',
            'target_node_uid',
            'target_handle',
            name='uq_node_dependency_binding',
        ),
        Index('ix_node_dependencies_target', 'target_node_uid'),
        Index('ix_node_dependencies_source', 'source_node_uid'),
    )

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    run_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(WorkflowRun.uid, ondelete='CASCADE'), nullable=False)
    source_node_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(NodeRun.uid, ondelete='CASCADE'), nullable=False)
    target_node_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(NodeRun.uid, ondelete='CASCADE'), nullable=False)
    source_handle: Mapped[str]
    target_handle: Mapped[str]
