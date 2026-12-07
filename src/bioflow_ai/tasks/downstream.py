"""Celery task for executing a downstream analysis workflow run."""

import uuid

from celery import Task

from bioflow_ai.runtime.celery_app import celery_app
from bioflow_ai.services.downstream.execution import execute_downstream_run_sync


@celery_app.task(
    bind=True,
    name='bioflow_ai.tasks.downstream.execute_downstream_run',
    serializer='json',
    ignore_result=True,
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=0,
)
def execute_downstream_run(self: Task, run_uid: str) -> None:
    """Claim and run one downstream workflow execution inside a single container."""
    del self
    execute_downstream_run_sync(uuid.UUID(run_uid))
