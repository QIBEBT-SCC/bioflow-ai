"""Transactional state machine for the DAG runtime."""

import platform
import socket
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import suppress
from datetime import timedelta
from pathlib import Path
from typing import Any

from loguru import logger
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session

from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import node_dependency as dependency_crud
from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.infrastructure.redis.client import sync_monitor_redis_client
from bioflow_ai.models.workflow import NodeRun, WorkflowRun
from bioflow_ai.schemas.passthrough import inherited_log_path
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.schemas.workflow_run import ACTIVE_NODE_STATUSES, TERMINAL_NODE_STATUSES, NodeRunStatus, RunStatus
from bioflow_ai.services.workflow.branch_semantics import (
    BindingState,
    classify_binding,
    decide_merge_node,
    decide_ordinary_node,
)
from bioflow_ai.utils.system import utc_now

_DB_RETRY_DELAYS_SECONDS = (0.05, 0.1, 0.2, 0.4)
_CANCEL_REDIS_TTL_SECONDS = 3600


def node_cancel_redis_key(node_uid: uuid.UUID) -> str:
    """Return the transient Redis key signaling cancellation for a running node."""
    return f'workflow-cancel-node-{node_uid}'


def signal_nodes_cancelled(node_uids: Sequence[uuid.UUID]) -> None:
    """Emit best-effort Redis cancellation flags so running workers abort promptly."""
    for node_uid in node_uids:
        with suppress(Exception):
            sync_monitor_redis_client.setex(node_cancel_redis_key(node_uid), _CANCEL_REDIS_TTL_SECONDS, '1')


def _is_transient_db_error(error: BaseException) -> bool:
    return isinstance(error, OperationalError) or (isinstance(error, DBAPIError) and error.connection_invalidated)


def _run_with_db_retry[T](operation: Callable[[], T]) -> T:
    """Retry short database transactions on transient deadlocks or connection resets."""
    for attempt, delay in enumerate(_DB_RETRY_DELAYS_SECONDS, start=1):
        try:
            return operation()
        except DBAPIError as exc:
            if not _is_transient_db_error(exc):
                raise
            logger.warning(f'Transient workflow database error on attempt {attempt}; retrying in {delay}s: {exc}')
            time.sleep(delay)
    return operation()


class WorkflowRuntimeInvariantError(RuntimeError):
    """Durable workflow state violates an execution invariant."""


def node_log_path(node: NodeRun) -> Path | None:
    """Locate a node's durable log, including a pass-through Tool writing into an inherited workspace."""
    if node.status == NodeRunStatus.SKIPPED:
        return None
    if node.tool_output is not None and node.tool_output.log:
        return Path(node.tool_output.log)
    if not node.base_dir:
        return None
    # The executor replaces base_dir with the inherited workspace; the frozen plan keeps the node's own directory.
    node_dir = (node.prepared_data or {}).get('kwargs', {}).get('output_dir')
    if node.node_type == 'tool' and node_dir and Path(node_dir).resolve() != Path(node.base_dir).resolve():
        return inherited_log_path(node.base_dir, node_dir)
    return Path(node.base_dir) / '11_run.log'


def persist_failure_log(node_run_uid: uuid.UUID, error: BaseException) -> None:
    """Write an execution error into the node log when a directory exists."""
    with Session(engine) as session:
        node = node_run_crud.get(session, node_run_uid)
        log_path = node_log_path(node) if node is not None else None
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8') as log_file:
            log_file.write(f'\n[workflow failure]\n{type(error).__name__}: {error}\n')
    except OSError:
        logger.exception(f'Failed to persist node error log for {node_run_uid}')


def claim_node(node_run_uid: uuid.UUID, worker_id: str | None) -> dict[str, Any] | None:
    """Atomically claim QUEUED -> RUNNING and return the frozen plan.

    Duplicate or stale messages return ``None``.
    """

    def _claim() -> dict[str, Any] | None:
        now = utc_now()
        with Session(engine) as session, session.begin():
            run_uid = node_run_crud.get_run_uid(session, node_run_uid)
            if run_uid is None:
                return None
            # Lock the owning WorkflowRun before updating NodeRun so FK checks never invert lock order.
            run = run_crud.get(session, run_uid, lock=True)
            if run is None:
                raise ValueError
            if run.cancel_requested or run.settled:
                return None
            claimed = node_run_crud.update_if_status(
                session,
                [node_run_uid],
                [NodeRunStatus.QUEUED],
                {
                    'status': NodeRunStatus.RUNNING,
                    'start_time': now,
                    'heartbeat_at': now,
                    'worker_id': worker_id,
                    'system': platform.platform(),
                    'hostname': socket.gethostname(),
                },
            )
            if not claimed:
                return None
            node = node_run_crud.get(session, node_run_uid)
            if node is None:
                raise ValueError

            if run.status == RunStatus.PENDING:
                run.status = RunStatus.RUNNING
                run.start_time = run.start_time or now
            return node.prepared_data

    return _run_with_db_retry(_claim)


def heartbeat_node(node_run_uid: uuid.UUID) -> bool:
    """Refresh the heartbeat only while the node is still running."""
    with Session(engine) as session, session.begin():
        return bool(
            node_run_crud.update_if_status(
                session, [node_run_uid], [NodeRunStatus.RUNNING], {'heartbeat_at': utc_now()}
            )
        )


def is_node_cancel_requested(node_run_uid: uuid.UUID) -> bool:
    """Return whether cancellation was requested for the node's owning run."""
    with suppress(Exception):
        if sync_monitor_redis_client.get(node_cancel_redis_key(node_run_uid)):
            return True
    with Session(engine) as session:
        row = session.execute(
            select(WorkflowRun.cancel_requested, NodeRun.status)
            .join(WorkflowRun, WorkflowRun.uid == NodeRun.run_uid)
            .where(NodeRun.uid == node_run_uid)
        ).first()
    if row is None:
        return True
    cancel_requested, status = row
    return bool(cancel_requested) or status != NodeRunStatus.RUNNING


def settle_run_if_complete(session: Session, run: WorkflowRun) -> bool:
    """Settle a run once all child runs and active nodes reach terminal states."""
    # Waiting ForEach items are persisted before the coordinator compiles their nodes.
    if run.parent_node_uid is not None and run.start_time is None and not run.cancel_requested:
        return False
    if run_crud.count_unsettled_children(session, run.uid):
        return False
    if node_run_crud.count_by_status(session, run.uid, ACTIVE_NODE_STATUSES):
        return False
    run.settled = True
    run.end_time = utc_now()
    if run.cancel_requested:
        run.status = RunStatus.CANCELLED
    else:
        has_failed = run.status == RunStatus.FAILED or bool(
            node_run_crud.count_by_status(session, run.uid, [NodeRunStatus.FAILED])
        )
        run.status = RunStatus.FAILED if has_failed else RunStatus.SUCCEEDED
    return True


def mark_node_succeeded(node_run_uid: uuid.UUID, output: ToolOutput) -> bool:
    """Commit output, then independently unlock every newly-ready direct successor."""

    def _mark() -> bool:
        now = utc_now()
        with Session(engine) as session, session.begin():
            run_uid = node_run_crud.get_run_uid(session, node_run_uid)
            if run_uid is None:
                return False
            # Always lock WorkflowRun before any NodeRun inside the run.
            run = run_crud.get(session, run_uid, lock=True)
            if run is None:
                raise ValueError
            node = node_run_crud.get(session, node_run_uid, lock=True)
            if node is None or node.status != NodeRunStatus.RUNNING:
                return False
            node.tool_output = output
            node.status = NodeRunStatus.SUCCEEDED
            node.heartbeat_at = now
            node.end_time = now
            session.flush()

            propagate_run_state(session, run, [node.uid])
        return True

    return _run_with_db_retry(_mark)


def propagate_run_state(session: Session, run: WorkflowRun, changed_node_uids: Sequence[uuid.UUID]) -> bool:
    """Converge pending nodes in topological order under the owning run lock."""
    from bioflow_ai.services.workflow.fingerprint import effective_fingerprint

    now = utc_now()
    if run.cancel_requested:
        node_run_crud.update_for_runs_if_status(
            session,
            [run.uid],
            [NodeRunStatus.PENDING, NodeRunStatus.READY, NodeRunStatus.QUEUED],
            {'status': NodeRunStatus.CANCELLED, 'end_time': now},
        )
        return settle_run_if_complete(session, run)

    rows = node_run_crud.propagation_nodes(session, run.uid)
    by_uid = {row.node.uid: row for row in rows}
    incoming = defaultdict(list)
    for edge in dependency_crud.list_bindings(session, run.uid):
        incoming[edge.target_node_uid].append(edge)
    for row in rows:
        node = row.node
        completed = node.uid in changed_node_uids and node.status == NodeRunStatus.SUCCEEDED
        if not completed and node.status != NodeRunStatus.PENDING:
            continue
        edges = incoming[node.uid]
        states = []
        for edge in edges:
            source = by_uid[edge.source_node_uid]
            states.append(classify_binding(source.node.status, edge.source_handle, source.selected_case))
        if completed:
            if config_hash := node.prepared_data.get('merge_config_hash'):
                inputs = [
                    (edge.target_handle, by_uid[edge.source_node_uid].fingerprint, edge.source_handle)
                    for edge, state in zip(edges, states, strict=True)
                    if state == BindingState.ACTIVE
                ]
                node.prepared_data = {
                    **node.prepared_data,
                    'effective_fingerprint': effective_fingerprint(config_hash, inputs),
                }
            continue

        guard = row.guard or {}
        undecided = False
        inactive = False
        for key, allowed in guard.items():
            switch = by_uid[uuid.UUID(key)]
            undecided |= switch.node.status in ACTIVE_NODE_STATUSES
            inactive |= switch.node.status == NodeRunStatus.SKIPPED or (
                switch.node.status == NodeRunStatus.SUCCEEDED and switch.selected_case not in allowed
            )
        if inactive:
            status = NodeRunStatus.SKIPPED
        elif node.node_type == 'merge':
            status = NodeRunStatus.PENDING if undecided else NodeRunStatus(decide_merge_node(states))
        else:
            status = NodeRunStatus(decide_ordinary_node(states, undecided=undecided))
        if status == NodeRunStatus.PENDING:
            continue
        node.status = status
        if status in TERMINAL_NODE_STATUSES:
            node.end_time = now
        if status == NodeRunStatus.SKIPPED:
            node.base_dir = None
        if status == NodeRunStatus.FAILED:
            node.error_message = 'Merge has multiple active candidates'
    session.flush()
    return settle_run_if_complete(session, run)


def mark_node_failed(
    node_run_uid: uuid.UUID,
    error: BaseException | str,
    *,
    output: ToolOutput | None = None,
) -> bool:
    """Fail one node, block only its descendants, and leave independent branches active."""

    def _mark() -> bool:
        now = utc_now()
        with Session(engine) as session, session.begin():
            run_uid = node_run_crud.get_run_uid(session, node_run_uid)
            if run_uid is None:
                return False
            # Always lock WorkflowRun before any NodeRun inside the run.
            run = run_crud.get(session, run_uid, lock=True)
            if run is None:
                raise ValueError
            node = node_run_crud.get(session, node_run_uid, lock=True)
            if node is None:
                return False
            # ForEach nodes are coordinated by the dispatcher and can fail before they start running.
            failable = (
                {NodeRunStatus.RUNNING, NodeRunStatus.READY} if node.node_type == 'foreach' else {NodeRunStatus.RUNNING}
            )
            if node.status not in failable:
                return False

            node.status = NodeRunStatus.FAILED
            node.error_message = str(error)[:4000]
            node.heartbeat_at = now
            node.end_time = now
            if output is not None:
                node.tool_output = output
            session.flush()
            if node.node_type == 'foreach':
                run_crud.update_unstarted_children(
                    session, node.uid, {'status': RunStatus.FAILED, 'settled': True, 'end_time': now}
                )

            propagate_run_state(session, run, [node.uid])
        return True

    return _run_with_db_retry(_mark)


def mark_node_cancelled(
    node_run_uid: uuid.UUID,
    reason: str = 'Cancelled by user',
) -> bool:
    """Mark a running or active node as cancelled and settle its run if complete."""

    def _mark() -> bool:
        now = utc_now()
        with Session(engine) as session, session.begin():
            run_uid = node_run_crud.get_run_uid(session, node_run_uid)
            if run_uid is None:
                return False
            # Always lock WorkflowRun before any NodeRun inside the run.
            run = run_crud.get(session, run_uid, lock=True)
            if run is None:
                raise ValueError
            node = node_run_crud.get(session, node_run_uid, lock=True)
            if node is None or node.status in TERMINAL_NODE_STATUSES:
                return False

            node.status = NodeRunStatus.CANCELLED
            node.error_message = reason[:4000]
            node.heartbeat_at = now
            node.end_time = now
            session.flush()

            if run.cancel_requested:
                node_run_crud.update_for_runs_if_status(
                    session,
                    [run.uid],
                    [NodeRunStatus.PENDING, NodeRunStatus.READY, NodeRunStatus.QUEUED],
                    {'status': NodeRunStatus.CANCELLED, 'end_time': now},
                )
            settle_run_if_complete(session, run)
        return True

    return _run_with_db_retry(_mark)


def cancel_run_in_session(session: Session, run: WorkflowRun) -> list[uuid.UUID]:
    """Cancel queued/pending work for an already-locked top-level run and return running node UIDs."""
    now = utc_now()
    run.cancel_requested = True

    node_run_crud.update_for_runs_if_status(
        session,
        [run.uid],
        [NodeRunStatus.PENDING, NodeRunStatus.READY, NodeRunStatus.QUEUED],
        {'status': NodeRunStatus.CANCELLED, 'end_time': now},
    )

    running_foreach_uids = list(
        session.scalars(
            select(NodeRun.uid)
            .where(
                NodeRun.run_uid == run.uid,
                NodeRun.node_type == 'foreach',
                NodeRun.status == NodeRunStatus.RUNNING,
            )
            .order_by(NodeRun.uid)
        )
    )

    started_unsettled_child_uids: list[uuid.UUID] = []
    if running_foreach_uids:
        children = run_crud.list_children_for_nodes(session, running_foreach_uids, lock=True)
        started_children: list[WorkflowRun] = []
        for child in children:
            if child.settled:
                continue
            child.cancel_requested = True
            if child.start_time is None:
                child.status = RunStatus.CANCELLED
                child.settled = True
                child.end_time = now
            else:
                started_children.append(child)
                started_unsettled_child_uids.append(child.uid)

        if started_unsettled_child_uids:
            node_run_crud.update_for_runs_if_status(
                session,
                started_unsettled_child_uids,
                [NodeRunStatus.PENDING, NodeRunStatus.READY, NodeRunStatus.QUEUED],
                {'status': NodeRunStatus.CANCELLED, 'end_time': now},
            )
            for child in started_children:
                settle_run_if_complete(session, child)

        for foreach_node in node_run_crud.get_all_by_uid(session, running_foreach_uids, lock=True):
            if (
                foreach_node.status == NodeRunStatus.RUNNING
                and run_crud.count_unsettled_children_for_node(session, foreach_node.uid) == 0
            ):
                foreach_node.status = NodeRunStatus.CANCELLED
                foreach_node.error_message = 'Cancelled by user'
                foreach_node.end_time = now

    settle_run_if_complete(session, run)
    return node_run_crud.list_running_uids_for_runs(session, [run.uid, *started_unsettled_child_uids])


def _reconcile_unsettled_run(run_uid: uuid.UUID) -> bool:
    def _reconcile() -> bool:
        with Session(engine) as session, session.begin():
            run = run_crud.get(session, run_uid, lock=True)
            if run is None or run.settled:
                return False
            if propagate_run_state(session, run, []):
                return True
            if (
                not run.cancel_requested
                and run.status == RunStatus.FAILED
                and node_run_crud.count_by_status(session, run.uid, [NodeRunStatus.FAILED]) > 0
            ):
                run.status = RunStatus.RUNNING if run.start_time is not None else RunStatus.PENDING
            return False

    return _run_with_db_retry(_reconcile)


def recover_runtime() -> None:
    """Fail stale workers and settle converged runs.

    The settle sweep also catches parents of a failed ForEach whose started children finish later.
    """
    stale = 0
    settled = 0
    stale_after = timedelta(seconds=get_settings().worker.execution.HEARTBEAT_TIMEOUT)
    cutoff = utc_now() - stale_after

    with Session(engine) as session:
        stale_nodes = node_run_crud.list_stale_uids(session, cutoff)

    for node_uid in stale_nodes:
        if is_node_cancel_requested(node_uid):
            if mark_node_cancelled(node_uid, f'Cancelled after worker heartbeat timed out ({stale_after})'):
                stale += 1
        elif mark_node_failed(node_uid, f'Worker heartbeat timed out after {stale_after}'):
            stale += 1

    with Session(engine) as session:
        unsettled_uids = run_crud.list_unsettled_uids(session)

    for run_uid in unsettled_uids:
        try:
            if _reconcile_unsettled_run(run_uid):
                settled += 1
        except OperationalError:
            logger.exception(f'Transient database failure while reconciling run {run_uid}')
    if stale or settled:
        logger.info(f'Workflow recovery: stale={stale}, settled={settled}')
