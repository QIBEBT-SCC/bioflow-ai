"""The execution ledger outlives individual agent turns and workflow generations."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Enum, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from bioflow_ai.models.base import Base
from bioflow_ai.schemas.execution import BatchStatus, ExecutionStatus
from bioflow_ai.utils.system import random_uid, utc_now


class ProjectExecution(Base):
    __tablename__ = 'project_executions'

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    project_id: Mapped[int] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'))
    session_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey('agent_sessions.uid', ondelete='CASCADE'), index=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey('users.id'))
    status: Mapped[ExecutionStatus] = mapped_column(
        Enum(ExecutionStatus, native_enum=False, values_callable=list), default=ExecutionStatus.ACTIVE, index=True
    )
    goal: Mapped[str]
    max_repair_rounds: Mapped[int] = mapped_column(default=3)
    repair_rounds_used: Mapped[int] = mapped_column(default=0)
    active_batch_uid: Mapped[uuid.UUID | None]
    state_summary: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    create_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    update_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class ExecutionBatch(Base):
    __tablename__ = 'execution_batches'

    uid: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=random_uid)
    execution_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(ProjectExecution.uid, ondelete='CASCADE'), index=True)
    workflow_uid: Mapped[uuid.UUID]
    workflow_revision: Mapped[int]
    is_pilot: Mapped[bool] = mapped_column(default=False)
    status: Mapped[BatchStatus] = mapped_column(
        Enum(BatchStatus, native_enum=False, values_callable=list), default=BatchStatus.RUNNING
    )
    idempotency_key: Mapped[str] = mapped_column(unique=True)
    create_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ExecutionRunBinding(Base):
    """Keep the original identifiers even if the user resets or deletes the run."""

    __tablename__ = 'execution_run_bindings'

    batch_uid: Mapped[uuid.UUID] = mapped_column(ForeignKey(ExecutionBatch.uid, ondelete='CASCADE'), primary_key=True)
    workflow_run_uid: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    generation: Mapped[int]
    sample_uid: Mapped[uuid.UUID | None]
    final_status: Mapped[str | None]
