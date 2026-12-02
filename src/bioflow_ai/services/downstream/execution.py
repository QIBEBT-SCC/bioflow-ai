"""Host-side container execution orchestration, live event tailing, and crash recovery."""

import contextlib
import json
import shlex
import threading
import uuid
from pathlib import Path
from typing import Any

from loguru import logger
from sqlalchemy.orm import Session

import bioflow_ai.crud.downstream as downstream_crud
from bioflow_ai.downstream_runtime.fingerprint import compute_env_hash, compute_workspace_revision
from bioflow_ai.downstream_runtime.graph_io import load_graph
from bioflow_ai.infrastructure.containers import ContainerCommandTimeoutError, run_command
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.models.downstream import DownstreamRun
from bioflow_ai.schemas.downstream import (
    ACTIVE_DOWNSTREAM_RUN_STATUSES,
    DownstreamNodeRunStatus,
    DownstreamRunStatus,
    DownstreamTriggerMode,
)
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.downstream.events import (
    publish_downstream_event,
    publish_workspace_changed,
    workflow_mutex,
)
from bioflow_ai.services.downstream.workspace import (
    DOWNSTREAM_PYTHON_IMAGE,
    build_downstream_mounts,
    needs_env_sync,
    sync_downstream_env,
)
from bioflow_ai.utils.system import utc_now

_DEFAULT_RUN_TIMEOUT_SECONDS = 1800
_TAIL_POLL_INTERVAL_SECONDS = 0.25

_EVENT_TO_NODE_STATUS: dict[str, DownstreamNodeRunStatus] = {
    'node_started': DownstreamNodeRunStatus.RUNNING,
    'node_succeeded': DownstreamNodeRunStatus.SUCCEEDED,
    'node_cached': DownstreamNodeRunStatus.CACHED,
    'node_failed': DownstreamNodeRunStatus.FAILED,
    'node_cancelled': DownstreamNodeRunStatus.CANCELLED,
}

_RESULT_STATUS_MAP: dict[str, DownstreamNodeRunStatus] = {
    'pending': DownstreamNodeRunStatus.PENDING,
    'running': DownstreamNodeRunStatus.RUNNING,
    'succeeded': DownstreamNodeRunStatus.SUCCEEDED,
    'cached': DownstreamNodeRunStatus.CACHED,
    'failed': DownstreamNodeRunStatus.FAILED,
    'cancelled': DownstreamNodeRunStatus.CANCELLED,
}


def _apply_event_to_db(session: Session, run_uid: uuid.UUID, workflow_uid: uuid.UUID, event: dict[str, Any]) -> None:
    event_type = str(event.get('event') or '')
    status = _EVENT_TO_NODE_STATUS.get(event_type)
    node_id = event.get('node_id')
    if status is not None and isinstance(node_id, str) and node_id:
        downstream_crud.upsert_node_run(
            session,
            run_uid,
            node_id,
            node_type=str(event.get('node_type') or 'unknown'),
            status=status,
            fingerprint=event.get('fingerprint'),
            output_kind=str(event.get('output_kind') or 'none'),
            output_path=event.get('output_path'),
            extra_outputs=dict(event.get('extra_outputs') or {}),
            log_path=event.get('log_path'),
            error_message=event.get('error_message'),
            duration_ms=int(event.get('duration_ms') or 0),
        )
    publish_downstream_event(
        workflow_uid,
        event_type,
        {k: v for k, v in event.items() if k != 'event'},
    )


class _EventTailerThread(threading.Thread):
    def __init__(self, events_path: Path, run_uid: uuid.UUID, workflow_uid: uuid.UUID) -> None:
        super().__init__(name=f'ds-tail-{run_uid}', daemon=True)
        self._events_path = events_path
        self._run_uid = run_uid
        self._workflow_uid = workflow_uid
        self._stop_event = threading.Event()
        self._offset = 0

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=3.0)

    def _drain_once(self) -> None:
        if not self._events_path.is_file():
            return
        with self._events_path.open('r', encoding='utf-8') as handle:
            handle.seek(self._offset)
            lines = handle.readlines()
            self._offset = handle.tell()

        events: list[dict[str, Any]] = []
        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and parsed.get('run_uid') in {None, str(self._run_uid)}:
                events.append(parsed)

        if not events:
            return

        with Session(engine) as session, committing(session):
            for event in events:
                _apply_event_to_db(session, self._run_uid, self._workflow_uid, event)

    def run(self) -> None:
        while not self._stop_event.wait(_TAIL_POLL_INTERVAL_SECONDS):
            try:
                self._drain_once()
            except Exception:
                logger.exception('Error tailing downstream events for run {}', self._run_uid)
        with contextlib.suppress(Exception):
            self._drain_once()


def _parse_events_jsonl(events_path: Path, run_uid: uuid.UUID) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    if not events_path.is_file():
        return nodes
    for raw_line in events_path.read_text(encoding='utf-8', errors='replace').splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get('run_uid') not in {None, str(run_uid)}:
            continue
        status = _EVENT_TO_NODE_STATUS.get(str(event.get('event') or ''))
        node_id = event.get('node_id')
        if status is None or not isinstance(node_id, str) or not node_id:
            continue
        entry = nodes.setdefault(node_id, {})
        entry['node_id'] = node_id
        entry['node_type'] = str(event.get('node_type') or entry.get('node_type') or 'unknown')
        entry['status'] = status
        if event.get('fingerprint') is not None:
            entry['fingerprint'] = event.get('fingerprint')
        if event.get('output_kind') is not None:
            entry['output_kind'] = str(event.get('output_kind'))
        if 'output_path' in event:
            entry['output_path'] = event.get('output_path')
        if event.get('extra_outputs') is not None:
            entry['extra_outputs'] = dict(event.get('extra_outputs') or {})
        if event.get('log_path') is not None:
            entry['log_path'] = event.get('log_path')
        if event.get('error_message') is not None:
            entry['error_message'] = event.get('error_message')
        if event.get('duration_ms') is not None:
            entry['duration_ms'] = int(event.get('duration_ms') or 0)
    return nodes


def _build_crash_message(
    *,
    exit_code: int | None,
    container_output: str,
    timed_out: bool,
    cancelled: bool,
) -> str:
    if timed_out:
        base = 'Downstream execution exceeded timeout limit and was terminated.'
    elif cancelled:
        base = 'Downstream execution was cancelled.'
    elif exit_code == 137:  # noqa: PLR2004
        base = 'Downstream container terminated with exit code 137 (SIGKILL / possible OOM).'
    elif exit_code is not None and exit_code != 0:
        base = f'Downstream container exited unexpectedly with code {exit_code} without writing _run_result.json.'
    else:
        base = 'Downstream container exited without writing _run_result.json.'

    tail = container_output.strip()[-800:]
    return f'{base}\n{tail}' if tail else base


def ingest_run_result(
    session: Session,
    run_uid: uuid.UUID,
    workspace: Path,
    *,
    exit_code: int | None = None,
    container_output: str = '',
    timed_out: bool = False,
    cancelled: bool = False,
    keep_running: bool = False,
) -> DownstreamRun:
    """Persist ``_run_result.json`` (or fallback ``_run_events.jsonl`` crash recovery) into DB."""
    run = downstream_crud.get_run(session, run_uid)
    if run is None:
        msg = f'Downstream run {run_uid} not found.'
        raise KeyError(msg)
    workflow = downstream_crud.get_workflow(session, run.workflow_uid)
    if workflow is None:
        msg = f'Downstream workflow {run.workflow_uid} not found.'
        raise KeyError(msg)

    result_path = workspace / '.logs' / '_run_result.json'
    parsed_result: dict[str, Any] | None = None
    if result_path.is_file():
        try:
            candidate = json.loads(result_path.read_text(encoding='utf-8'))
            if isinstance(candidate, dict) and candidate.get('run_uid') == str(run_uid):
                parsed_result = candidate
        except (OSError, json.JSONDecodeError):
            parsed_result = None

    if parsed_result is not None and not timed_out and not cancelled:
        raw_nodes = parsed_result.get('nodes') or {}
        if isinstance(raw_nodes, dict):
            for node_id, node_info in raw_nodes.items():
                if not isinstance(node_info, dict):
                    continue
                status_val = _RESULT_STATUS_MAP.get(
                    str(node_info.get('status') or 'failed'),
                    DownstreamNodeRunStatus.FAILED,
                )
                downstream_crud.upsert_node_run(
                    session,
                    run_uid,
                    str(node_id),
                    node_type=str(node_info.get('node_type') or 'unknown'),
                    status=status_val,
                    fingerprint=node_info.get('fingerprint'),
                    output_kind=str(node_info.get('output_kind') or 'none'),
                    output_path=node_info.get('output_path'),
                    extra_outputs=dict(node_info.get('extra_outputs') or {}),
                    log_path=node_info.get('log_path'),
                    error_message=node_info.get('error_message'),
                    duration_ms=int(node_info.get('duration_ms') or 0),
                )
        run_status_str = str(parsed_result.get('status') or 'failed')
        run.env_hash = parsed_result.get('env_hash') or compute_env_hash(workspace)
        run.error_message = parsed_result.get('error_message')
        if keep_running:
            run.status = DownstreamRunStatus.RUNNING
        else:
            run.status = DownstreamRunStatus.SUCCEEDED if run_status_str == 'succeeded' else DownstreamRunStatus.FAILED
            run.end_time = utc_now()
        workflow.latest_run_uid = run.uid
        workflow.update_time = utc_now()
        session.flush()
        return run

    # Fallback crash / OOM / timeout / cancellation recovery via _run_events.jsonl
    crash_msg = _build_crash_message(
        exit_code=exit_code,
        container_output=container_output,
        timed_out=timed_out,
        cancelled=cancelled,
    )
    events_nodes = _parse_events_jsonl(workspace / '.logs' / '_run_events.jsonl', run_uid)

    for node_id, info in events_nodes.items():
        node_status = info['status']
        node_err = info.get('error_message')
        if node_status == DownstreamNodeRunStatus.RUNNING:
            node_status = DownstreamNodeRunStatus.FAILED
            node_err = crash_msg
        downstream_crud.upsert_node_run(
            session,
            run_uid,
            node_id,
            node_type=info['node_type'],
            status=node_status,
            fingerprint=info.get('fingerprint'),
            output_kind=info.get('output_kind', 'none'),
            output_path=info.get('output_path'),
            extra_outputs=info.get('extra_outputs'),
            log_path=info.get('log_path'),
            error_message=node_err,
            duration_ms=info.get('duration_ms', 0),
        )

    graph, _ = load_graph(workspace)
    if graph is not None:
        for node in graph.nodes:
            if node.id in events_nodes:
                continue
            downstream_crud.upsert_node_run(
                session,
                run_uid,
                node.id,
                node_type=node.type,
                status=DownstreamNodeRunStatus.CANCELLED,
            )

    run.env_hash = compute_env_hash(workspace)
    run.error_message = crash_msg
    if keep_running and not cancelled:
        run.status = DownstreamRunStatus.RUNNING
    else:
        run.status = DownstreamRunStatus.CANCELLED if cancelled else DownstreamRunStatus.FAILED
        run.end_time = utc_now()
    workflow.latest_run_uid = run.uid
    workflow.update_time = utc_now()
    session.flush()
    return run


def finalize_agent_step_run(
    session: Session,
    run_uid: uuid.UUID,
    workspace: Path,
    *,
    cancelled: bool = False,
    error_message: str | None = None,
) -> DownstreamRun | None:
    """Finalize an interactive ``agent_step`` ``DownstreamRun`` when the agent session finishes."""
    run = downstream_crud.get_run(session, run_uid)
    if run is None:
        return None
    workflow = downstream_crud.get_workflow(session, run.workflow_uid)
    if cancelled:
        run.status = DownstreamRunStatus.CANCELLED
        run.error_message = error_message or 'Agent run was cancelled.'
    elif error_message:
        run.status = DownstreamRunStatus.FAILED
        run.error_message = error_message
    else:
        graph, _ = load_graph(workspace)
        current_node_ids = {node.id for node in graph.nodes} if graph is not None else set()
        node_runs = downstream_crud.list_node_runs(session, run_uid)
        relevant_runs = [nr for nr in node_runs if not current_node_ids or nr.node_id in current_node_ids]
        failed_runs = [nr for nr in relevant_runs if nr.status == DownstreamNodeRunStatus.FAILED]
        if failed_runs:
            run.status = DownstreamRunStatus.FAILED
            run.error_message = run.error_message or failed_runs[0].error_message
        else:
            incomplete_runs = [
                nr
                for nr in relevant_runs
                if nr.status not in {DownstreamNodeRunStatus.SUCCEEDED, DownstreamNodeRunStatus.CACHED}
            ]
            if incomplete_runs:
                run.status = DownstreamRunStatus.FAILED
                incomplete_ids = ', '.join(sorted(nr.node_id for nr in incomplete_runs))
                run.error_message = run.error_message or f'Downstream nodes did not complete: {incomplete_ids}.'
            else:
                run.status = DownstreamRunStatus.SUCCEEDED
                run.error_message = None
    run.env_hash = compute_env_hash(workspace)
    run.end_time = utc_now()
    if workflow is not None:
        workflow.latest_run_uid = run.uid
        workflow.update_time = utc_now()
    session.flush()
    return run


def _build_cli_command(run: DownstreamRun) -> str:
    cmd = ['/workspace/.venv/bin/python', '/opt/bioflow-ds/cli.py', 'run']
    if run.trigger_mode == DownstreamTriggerMode.SINGLE_NODE and run.target_node_id:
        cmd.append(run.target_node_id)
    elif run.trigger_mode == DownstreamTriggerMode.FROM_NODE and run.target_node_id:
        cmd.extend(['--from', run.target_node_id])
    else:
        cmd.append('--all')
    cmd.extend(['--run-uid', str(run.uid)])
    return shlex.join(cmd)


def execute_downstream_run_sync(run_uid: uuid.UUID) -> None:
    """Execute one queued ``DownstreamRun`` inside a single container process."""
    with Session(engine) as session:
        run = downstream_crud.get_run(session, run_uid)
        if run is None or run.status not in ACTIVE_DOWNSTREAM_RUN_STATUSES:
            return
        workflow_uid = run.workflow_uid

    with workflow_mutex(workflow_uid):
        with Session(engine) as session:
            run = downstream_crud.get_run(session, run_uid)
            workflow = downstream_crud.get_workflow(session, workflow_uid)
            if run is None or workflow is None or run.status not in ACTIVE_DOWNSTREAM_RUN_STATUSES:
                return
            workspace = Path(workflow.workspace_dir)
            project_id = workflow.project_id
            with committing(session):
                run.status = DownstreamRunStatus.RUNNING
                run.start_time = utc_now()
                workflow.latest_run_uid = run.uid

        publish_downstream_event(
            workflow_uid,
            'run_started',
            {'run_uid': str(run_uid), 'workflow_uid': str(workflow_uid)},
        )

        # Ensure environment is synced if uv.lock / pyproject.toml changed.
        if needs_env_sync(workspace):
            try:
                sync_downstream_env(workspace)
            except Exception as error:
                with Session(engine) as session, committing(session):
                    run = downstream_crud.get_run(session, run_uid)
                    workflow = downstream_crud.get_workflow(session, workflow_uid)
                    if run is not None:
                        run.status = DownstreamRunStatus.FAILED
                        run.error_message = str(error)
                        run.end_time = utc_now()
                    if workflow is not None:
                        workflow.latest_run_uid = run_uid
                publish_downstream_event(
                    workflow_uid,
                    'run_finished',
                    {'run_uid': str(run_uid), 'status': 'failed', 'error_message': str(error)},
                )
                return

        with Session(engine) as session:
            run = downstream_crud.get_run(session, run_uid)
            if run is None:
                return
            graph, _ = load_graph(workspace)
            mounts, _ = build_downstream_mounts(
                session,
                project_id,
                workspace,
                graph=graph,
                include_runtime=True,
                include_uv=False,
            )
            command = _build_cli_command(run)

        logs_dir = workspace / '.logs'
        logs_dir.mkdir(parents=True, exist_ok=True)
        events_path = logs_dir / '_run_events.jsonl'
        result_path = logs_dir / '_run_result.json'
        events_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)

        tailer = _EventTailerThread(events_path, run_uid, workflow_uid)
        tailer.start()
        exit_code: int | None = None
        output = ''
        timed_out = False
        try:
            exit_code, output = run_command(
                DOWNSTREAM_PYTHON_IMAGE,
                mounts,
                command,
                workdir='/workspace',
                timeout=_DEFAULT_RUN_TIMEOUT_SECONDS,
            )
        except ContainerCommandTimeoutError as error:
            timed_out = True
            output = error.output
        except Exception as error:
            output = f'{type(error).__name__}: {error}'
            logger.exception('Unexpected error executing downstream run {}', run_uid)
        finally:
            tailer.stop()

        with Session(engine) as session, committing(session):
            persisted = ingest_run_result(
                session,
                run_uid,
                workspace,
                exit_code=exit_code,
                container_output=output,
                timed_out=timed_out,
            )
            final_status = persisted.status.value
            final_error = persisted.error_message

        revision = compute_workspace_revision(workspace)
        publish_downstream_event(
            workflow_uid,
            'run_finished',
            {
                'run_uid': str(run_uid),
                'workflow_uid': str(workflow_uid),
                'status': final_status,
                'error_message': final_error,
            },
        )
        publish_workspace_changed(workflow_uid, revision, reason='run_finished')
