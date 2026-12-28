"""Durable project execution and workflow batch outcomes."""

from enum import StrEnum


class ExecutionStatus(StrEnum):
    ACTIVE = 'active'
    WAITING_WORKFLOW = 'waiting_workflow'
    PAUSED = 'paused'
    COMPLETED = 'completed'
    FAILED = 'failed'


class BatchStatus(StrEnum):
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'
    SUPERSEDED = 'superseded'
