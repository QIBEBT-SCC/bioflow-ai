import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path as FilePath
from typing import Any, cast

import orjson
from loguru import logger

from bioflow_ai.utils.observability.trajectories import iter_trajectory_files

TRAJECTORY_DATASET_DIRECTORY = 'agent_datasets/trajectories'
TRAJECTORY_INSERT_BATCH_SIZE = 500


def default_trajectory_dataset_path() -> str:
    """Return the configured persistent destination for exported trajectory datasets."""
    from bioflow_ai.core.config import get_settings

    storage_root = FilePath(get_settings().persistent.storage.STORAGE_PATH).expanduser().resolve()
    return str(storage_root / TRAJECTORY_DATASET_DIRECTORY)


def _parse_trajectory_line(raw_line: bytes) -> dict[str, Any]:
    event = orjson.loads(raw_line)
    if not isinstance(event, dict):
        msg = 'Top-level JSON value must be an object.'
        raise TypeError(msg)
    return event


def _trajectory_event_row(
    event: dict[str, Any],
    *,
    seq: int,
    source_file: FilePath,
) -> tuple[Any, ...]:
    """Convert one v2 trajectory event to the stable offline dataset schema."""
    required_fields = ('schema_version', 'trace_id', 'span_id', 'agent', 'event_type', 'started_at')
    missing_fields = [field for field in required_fields if event.get(field) is None]
    if missing_fields:
        msg = f'Missing required field(s): {", ".join(missing_fields)}'
        raise ValueError(msg)

    return (
        event['schema_version'],
        event['trace_id'],
        event['span_id'],
        event.get('parent_span_id'),
        seq,
        event['agent'],
        event.get('thread_id'),
        event.get('user_id'),
        event['event_type'],
        event.get('started_at'),
        event.get('duration_ms'),
        orjson.dumps(event.get('payload')).decode(),
        orjson.dumps(event.get('error')).decode() if event.get('error') is not None else None,
        str(source_file),
    )


def export_trajectories(
    input_dir: str,
    output_dir: str,
    agents: tuple[str, ...],
    *,
    skip_invalid: bool,
    overwrite: bool,
) -> None:
    """Validate v2 JSONL trajectory events and export them into Parquet datasets."""
    import duckdb

    source_root = FilePath(input_dir).resolve()
    destination = FilePath(output_dir).resolve()
    if not source_root.is_dir():
        msg = f'Trajectory directory does not exist: {source_root}'
        raise ValueError(msg)
    if destination.exists() and not overwrite:
        msg = f'Output directory already exists: {destination}. Use --overwrite to replace it.'
        raise ValueError(msg)

    trajectory_files = list(iter_trajectory_files(source_root))
    if not trajectory_files:
        msg = f'No trajectory events found: {source_root}'
        raise ValueError(msg)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_output = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.tmp')
    temp_output.mkdir()
    con = duckdb.connect()
    invalid_lines: list[dict[str, str]] = []
    selected_count = 0

    try:
        con.execute("""
            CREATE TABLE trajectory_events (
                schema_version INTEGER,
                trace_id VARCHAR NOT NULL,
                span_id VARCHAR NOT NULL,
                parent_span_id VARCHAR,
                seq INTEGER NOT NULL,
                agent VARCHAR NOT NULL,
                thread_id VARCHAR,
                user_id BIGINT,
                event_type VARCHAR NOT NULL,
                started_at TIMESTAMPTZ,
                duration_ms DOUBLE,
                payload JSON,
                error JSON,
                source_file VARCHAR NOT NULL,
                PRIMARY KEY (trace_id, seq)
            )
        """)
        insert_sql = 'INSERT INTO trajectory_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
        batch: list[tuple[Any, ...]] = []
        for trajectory_file in trajectory_files:
            rel_file = trajectory_file.relative_to(source_root)
            with trajectory_file.open('rb') as stream:
                for line_number, raw_line in enumerate(stream, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        event = _parse_trajectory_line(stripped)
                        if agents and event.get('agent') not in agents:
                            continue
                        batch.append(_trajectory_event_row(event, seq=line_number, source_file=rel_file))
                        selected_count += 1
                        if len(batch) >= TRAJECTORY_INSERT_BATCH_SIZE:
                            con.executemany(insert_sql, batch)
                            batch.clear()
                    except Exception as error:
                        invalid_lines.append({'location': f'{trajectory_file}:{line_number}', 'error': str(error)})
                        if not skip_invalid:
                            msg = f'Invalid trajectory line {trajectory_file}:{line_number}: {error}'
                            raise ValueError(msg) from error
        if batch:
            con.executemany(insert_sql, batch)

        if selected_count == 0:
            selected_agents = ', '.join(agents) if agents else '(all)'
            msg = f'No events match the agent filter: {selected_agents}'
            _raise_export_error(msg)

        events_path = temp_output / 'events.parquet'
        runs_path = temp_output / 'runs.parquet'
        con.execute(
            """
            COPY (
                SELECT *
                FROM trajectory_events
                ORDER BY trace_id, seq
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [str(events_path)],
        )
        con.execute(
            """
            COPY (
                SELECT
                    trace_id,
                    span_id,
                    any_value(parent_span_id) AS parent_span_id,
                    agent,
                    any_value(thread_id) AS thread_id,
                    any_value(user_id) AS user_id,
                    min(started_at) AS started_at,
                    max(started_at) AS last_event_at,
                    CASE
                        WHEN arg_max(event_type, seq) = 'agent_end' THEN 'completed'
                        WHEN count(*) FILTER (WHERE error IS NOT NULL) > 0 THEN 'failed'
                        ELSE 'incomplete'
                    END AS status,
                    count(*) AS event_count,
                    count(*) FILTER (WHERE event_type = 'agent_start') AS agent_start_count,
                    count(*) FILTER (WHERE event_type = 'model_call') AS model_call_count,
                    count(*) FILTER (WHERE event_type = 'tool_call') AS tool_call_count,
                    count(*) FILTER (WHERE event_type = 'agent_end') AS agent_end_count,
                    count(*) FILTER (WHERE error IS NOT NULL) AS error_count,
                    min(schema_version) AS min_schema_version,
                    max(schema_version) AS max_schema_version
                FROM trajectory_events
                GROUP BY trace_id, span_id, agent
                ORDER BY trace_id, min(seq)
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """,
            [str(runs_path)],
        )

        trace_count_row = con.execute('SELECT count(DISTINCT trace_id) FROM trajectory_events').fetchone()
        trace_count = cast('tuple[int]', trace_count_row)[0]
        span_count_row = con.execute('SELECT count(DISTINCT (trace_id, span_id)) FROM trajectory_events').fetchone()
        span_count = cast('tuple[int]', span_count_row)[0]
        agent_counts = {
            row[0]: row[1]
            for row in con.execute(
                'SELECT agent, count(DISTINCT (trace_id, span_id)) FROM trajectory_events GROUP BY agent ORDER BY agent'
            ).fetchall()
        }
        metadata = {
            'schema_version': 2,
            'generated_at': datetime.now(UTC).isoformat(),
            'source_root': str(source_root),
            'agent_filter': list(agents),
            'event_count': selected_count,
            'trace_count': trace_count,
            'span_count': span_count,
            'run_count': span_count,
            'run_count_by_agent': agent_counts,
            'invalid_line_count': len(invalid_lines),
            'invalid_lines': invalid_lines,
        }
        (temp_output / 'metadata.json').write_bytes(
            orjson.dumps(metadata, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE)
        )
    except Exception:
        shutil.rmtree(temp_output, ignore_errors=True)
        raise
    finally:
        con.close()

    backup = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.backup')
    try:
        if destination.exists():
            destination.replace(backup)
        temp_output.replace(destination)
    except Exception:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    finally:
        if backup.exists():
            shutil.rmtree(backup)

    logger.success(
        f'Trajectory export complete: {selected_count} events, {trace_count} traces, '
        f'{span_count} spans, {len(invalid_lines)} invalid lines; output directory: {destination}'
    )


def _raise_export_error(message: str) -> None:
    raise ValueError(message)
