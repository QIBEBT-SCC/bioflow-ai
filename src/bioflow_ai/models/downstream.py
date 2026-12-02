"""Lightweight SQLAlchemy ORM models for downstream workflows and run history."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Enum, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from bioflow_ai.models.base import Base
from bioflow_ai.models.project import Project
from bioflow_ai.models.user import User
from bioflow_ai.schemas.downstream import DownstreamNodeRunStatus, DownstreamRunStatus, DownstreamTriggerMode
from bioflow_ai.utils.system import random_uid, utc_now


class DownstreamWorkflow(Base):
    """Lightweight index, canvas layout, and workspace pointer for a downstream workflow."""

    __tablename__ = 'downstream_workflows'
    __table_args__ = (Index('ix_downstream_workflows_project', 'project_id', 'update_time'),)

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    project_id: Mapped[int] = mapped_column(ForeignKey(Project.id, ondelete='CASCADE'), nullable=False)
    owner_id: Mapped[int] = mapped_column(ForeignKey(User.id), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default='', nullable=False)
    workspace_dir: Mapped[str] = mapped_column(String(500), nullable=False)
    ui_layout: Mapped[dict[str, dict[str, float]]] = mapped_column(JSON, default=dict, nullable=False)
    latest_run_uid: Mapped[uuid.UUID | None] = mapped_column(default=None)
    create_time: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)
    update_time: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)

    runs: Mapped[list['DownstreamRun']] = relationship(
        back_populates='workflow',
        cascade='all, delete-orphan',
        passive_deletes=True,
    )


class DownstreamRun(Base):
    """Execution history and active run state for a downstream workflow."""

    __tablename__ = 'downstream_runs'
    __table_args__ = (Index('ix_downstream_runs_workflow_created', 'workflow_uid', 'create_time'),)

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    workflow_uid: Mapped[uuid.UUID] = mapped_column(
        ForeignKey(DownstreamWorkflow.uid, ondelete='CASCADE'), nullable=False
    )
    project_id: Mapped[int] = mapped_column(ForeignKey(Project.id, ondelete='CASCADE'), nullable=False)
    owner_id: Mapped[int] = mapped_column(ForeignKey(User.id), nullable=False)
    trigger_mode: Mapped[DownstreamTriggerMode] = mapped_column(
        Enum(DownstreamTriggerMode, native_enum=False, length=24),
        default=DownstreamTriggerMode.FULL,
        nullable=False,
    )
    target_node_id: Mapped[str | None] = mapped_column(String(128), default=None)
    status: Mapped[DownstreamRunStatus] = mapped_column(
        Enum(DownstreamRunStatus, native_enum=False, length=16),
        default=DownstreamRunStatus.PENDING,
        nullable=False,
    )
    celery_task_id: Mapped[str | None] = mapped_column(String(128), default=None)
    env_hash: Mapped[str | None] = mapped_column(String(64), default=None)
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    start_time: Mapped[datetime | None] = mapped_column(default=None)
    end_time: Mapped[datetime | None] = mapped_column(default=None)
    create_time: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)

    workflow: Mapped[DownstreamWorkflow] = relationship(back_populates='runs')
    node_runs: Mapped[list['DownstreamNodeRun']] = relationship(
        back_populates='run',
        cascade='all, delete-orphan',
        passive_deletes=True,
    )


class DownstreamNodeRun(Base):
    """Per-node execution state, fingerprint, output pointer, and log path within one run."""

    __tablename__ = 'downstream_node_runs'
    __table_args__ = (
        UniqueConstraint('run_uid', 'node_id', name='uq_downstream_node_run'),
        Index('ix_downstream_node_runs_run', 'run_uid'),
    )

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    run_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(DownstreamRun.uid, ondelete='CASCADE'), nullable=False)
    node_id: Mapped[str] = mapped_column(String(128), nullable=False)
    node_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[DownstreamNodeRunStatus] = mapped_column(
        Enum(DownstreamNodeRunStatus, native_enum=False, length=16),
        default=DownstreamNodeRunStatus.PENDING,
        nullable=False,
    )
    fingerprint: Mapped[str | None] = mapped_column(String(64), default=None)
    output_kind: Mapped[str] = mapped_column(String(16), default='none', nullable=False)
    output_path: Mapped[str | None] = mapped_column(String(500), default=None)
    extra_outputs: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    log_path: Mapped[str | None] = mapped_column(String(500), default=None)
    error_message: Mapped[str | None] = mapped_column(Text, default=None)
    duration_ms: Mapped[int] = mapped_column(default=0, nullable=False)
    update_time: Mapped[datetime] = mapped_column(default=utc_now, onupdate=utc_now, nullable=False)

    run: Mapped[DownstreamRun] = relationship(back_populates='node_runs')
