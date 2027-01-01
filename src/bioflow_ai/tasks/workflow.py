"""Single generic Celery task for workflow-node execution."""

import threading
import time
import uuid

from celery import Task
from loguru import logger

from bioflow_ai.infrastructure.containers import ContainerCancelledError
from bioflow_ai.runtime.celery_app import celery_app
from bioflow_ai.services.workflow import runtime
from bioflow_ai.services.workflow.execution_context import node_execution_context
from bioflow_ai.services.workflow.executors import execute_prepared_node

HEARTBEAT_INTERVAL_SECONDS = 30.0
CANCEL_POLL_INTERVAL_SECONDS = 2.0


def _heartbeat_and_watch_cancel(
    node_uid: uuid.UUID,
    stop: threading.Event,
    cancel_event: threading.Event,
) -> None:
    last_heartbeat = time.monotonic()
    while not stop.wait(CANCEL_POLL_INTERVAL_SECONDS):
        try:
            if runtime.is_node_cancel_requested(node_uid):
                cancel_event.set()
                return
        except Exception:
            logger.exception(f'Failed to check cancel state for node {node_uid}')
        now = time.monotonic()
        if now - last_heartbeat >= HEARTBEAT_INTERVAL_SECONDS:
            last_heartbeat = now
            try:
                if not runtime.heartbeat_node(node_uid):
                    return
            except Exception:
                logger.exception(f'Failed to heartbeat node {node_uid}')


@celery_app.task(
    bind=True,
    name='bioflow_ai.tasks.workflow.execute_node',
    serializer='json',
    ignore_result=True,
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=0,
)
def execute_node(self: Task, node_run_id: str) -> None:
    """Claim and execute one ready node; duplicate or stale messages ACK as no-ops."""
    node_uid = uuid.UUID(node_run_id)
    worker_id = getattr(self.request, 'hostname', None)
    prepared_data = runtime.claim_node(node_uid, worker_id)
    if prepared_data is None:
        logger.info(f'Ignoring duplicate or stale message for node {node_uid}')
        return

    cancel_event = threading.Event()
    stop_monitor = threading.Event()
    monitor = threading.Thread(
        target=_heartbeat_and_watch_cancel,
        args=(node_uid, stop_monitor, cancel_event),
        name=f'workflow-heartbeat-{node_uid}',
        daemon=True,
    )
    monitor.start()
    try:
        try:
            with node_execution_context(node_uid, cancel_event):
                output = execute_prepared_node(prepared_data)
            runtime.mark_node_succeeded(node_uid, output)
        except ContainerCancelledError:
            runtime.mark_node_cancelled(node_uid)
            logger.info(f'Node {node_uid} cancelled')
            return
        except Exception as error:
            if cancel_event.is_set() or runtime.is_node_cancel_requested(node_uid):
                runtime.mark_node_cancelled(node_uid)
                logger.info(f'Node {node_uid} cancelled during execution')
                return
            runtime.persist_failure_log(node_uid, error)
            runtime.mark_node_failed(node_uid, error)
            logger.exception(f'Node {node_uid} failed')
            raise
    finally:
        stop_monitor.set()
        monitor.join(timeout=1)
