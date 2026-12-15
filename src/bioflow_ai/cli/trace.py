from pathlib import Path as FilePath
from typing import TYPE_CHECKING

import click
from loguru import logger
from rich import box
from rich.console import Console
from rich.table import Table

from bioflow_ai.cli.errors import handle_service_errors

if TYPE_CHECKING:
    from bioflow_ai.services.development.trajectory_viewer import RecentAgentRun

_KB_BYTES = 1024
_MB_BYTES = 1024 * 1024


def _compact_timestamp(value: str | None) -> str:
    if not value:
        return '-'
    return value.split('.', 1)[0].split('+', 1)[0].replace('T', ' ')


def _format_file_size(size_bytes: int) -> str:
    if size_bytes < _KB_BYTES:
        return f'{size_bytes} B'
    if size_bytes < _MB_BYTES:
        return f'{size_bytes / _KB_BYTES:.1f} KB'
    return f'{size_bytes / _MB_BYTES:.1f} MB'


def _render_recent_traces(runs: list['RecentAgentRun']) -> None:
    """Display recent agent runs with short IDs and local JSONL trace file sizes."""
    console = Console()
    if not runs:
        console.print('[dim]No recent agent runs found.[/dim]')
        return

    table = Table(title='Recent Agent Traces', box=box.ROUNDED)
    table.add_column('Agent', style='cyan', no_wrap=True)
    table.add_column('Short ID', style='bold green', no_wrap=True)
    table.add_column('Status', no_wrap=True)
    table.add_column('Trace', no_wrap=True)
    table.add_column('Project', justify='right', no_wrap=True)
    table.add_column('Updated', style='dim', no_wrap=True)

    for run in runs:
        status_style = (
            'green'
            if run.status == 'completed'
            else 'red'
            if run.status == 'failed'
            else 'cyan'
            if run.status == 'local'
            else 'yellow'
        )
        trace_text = (
            f'[green]{_format_file_size(run.file_size_bytes)}[/green]'
            if run.file_size_bytes is not None
            else '[dim]missing[/dim]'
        )
        table.add_row(
            run.agent_name,
            run.short_id,
            f'[{status_style}]{run.status}[/{status_style}]',
            trace_text,
            str(run.project_id) if run.project_id is not None else '-',
            _compact_timestamp(run.updated_at),
        )

    console.print(table)
    console.print('[dim]Tip: bioflow-ai trace render <short-id> [--agent <agent>][/dim]')


@click.group()
def cli() -> None:
    """Inspect, render, and export local agent traces."""
    from bioflow_ai.infrastructure.logging import init_logging

    init_logging()


@cli.command(name='list')
@click.option(
    '--agent',
    '-a',
    'agents',
    multiple=True,
    help='Filter by agent name (repeatable; defaults to all tracked agents).',
)
@click.option(
    '--limit',
    '-n',
    type=click.IntRange(min=1),
    default=3,
    show_default=True,
    help='Number of recent runs to show per agent.',
)
@click.option(
    '--input-dir',
    type=click.Path(file_okay=False, path_type=FilePath),
    default=None,
    help='Saved v2 JSONL trajectory directory (default: persistent.storage.storage_path/agent_trajectories).',
)
@click.option(
    '--existing-only',
    is_flag=True,
    default=False,
    help='Show only runs that have a saved local trace file (hide missing).',
)
def list_traces_cmd(
    agents: tuple[str, ...],
    limit: int,
    input_dir: FilePath | None,
    *,
    existing_only: bool,
) -> None:
    """Show recent per-agent runs and short IDs for trace rendering."""
    from sqlalchemy.exc import SQLAlchemyError

    from bioflow_ai.services.development.trajectory_viewer import list_recent_agent_runs
    from bioflow_ai.utils.observability.trajectories import get_trajectory_root

    trajectory_root = input_dir or get_trajectory_root()
    try:
        runs = list_recent_agent_runs(
            trajectory_root,
            agents=agents,
            limit_per_agent=limit,
            existing_only=existing_only,
        )
    except (FileNotFoundError, OSError, SQLAlchemyError, ValueError) as error:
        logger.error('{}', error)
        raise click.exceptions.Exit(1) from error

    _render_recent_traces(runs)


@cli.command(name='render')
@click.argument('run_ref', type=str)
@click.option('--agent', '-a', 'agent_name', type=str, default=None, help='Filter or disambiguate by agent name.')
@click.option(
    '--input-dir',
    type=click.Path(file_okay=False, path_type=FilePath),
    default=None,
    help='Saved v2 JSONL trajectory directory (default: persistent.storage.storage_path/agent_trajectories).',
)
@click.option(
    '--output',
    '-o',
    type=click.Path(path_type=FilePath),
    default=None,
    help='Destination HTML file or directory (default: persistent.storage.storage_path/agent_trajectory_reports/<run>.html).',
)
@click.option(
    '--include-raw-events',
    is_flag=True,
    default=False,
    help='Include full un-deduplicated raw JSON payloads inside each event drawer.',
)
def render_trace_cmd(
    run_ref: str,
    agent_name: str | None,
    input_dir: FilePath | None,
    output: FilePath | None,
    *,
    include_raw_events: bool,
) -> None:
    """Render one saved agent trace to an inspectable HTML report."""
    from sqlalchemy.exc import SQLAlchemyError

    from bioflow_ai.services.development.trajectory_viewer import (
        TrajectoryNotFoundError,
        render_trajectory_html,
        resolve_trajectory_run,
    )
    from bioflow_ai.utils.observability.trajectories import get_trajectory_root

    trajectory_root = input_dir or get_trajectory_root()
    try:
        run = resolve_trajectory_run(run_ref, trajectory_root=trajectory_root, agent_name=agent_name)
        result = render_trajectory_html(run, output, include_raw_events=include_raw_events)
    except (TrajectoryNotFoundError, FileNotFoundError, OSError, SQLAlchemyError, TypeError, ValueError) as error:
        logger.error('{}', error)
        raise click.exceptions.Exit(1) from error

    tokens_info = f', {result.total_tokens:,} tokens' if result.total_tokens is not None else ''
    logger.success(
        'Rendered {} ({} events: {} model calls, {} tool calls, {} errors{}) to {}',
        result.run.run_id,
        result.event_count,
        result.model_call_count,
        result.tool_call_count,
        result.error_count,
        tokens_info,
        result.output,
    )


@cli.command(name='export')
@click.option(
    '--input-dir',
    type=click.Path(exists=True, file_okay=False, path_type=str),
    default=None,
    help='Saved v2 JSONL trajectory directory (default: persistent.storage.storage_path/agent_trajectories).',
)
@click.option(
    '--output-dir',
    type=click.Path(file_okay=False, path_type=str),
    default=None,
    help='Parquet dataset output directory (default: persistent.storage.storage_path/agent_datasets/trajectories).',
)
@click.option('--agent', '-a', 'agents', multiple=True, help='Include only the specified agent; may be repeated.')
@click.option('--skip-invalid', is_flag=True, help='Skip invalid JSONL lines and record them in metadata.json.')
@click.option('--overwrite', is_flag=True, help='Atomically replace an existing output directory.')
@handle_service_errors
def export_traces_cmd(
    input_dir: str | None,
    output_dir: str | None,
    agents: tuple[str, ...],
    *,
    skip_invalid: bool,
    overwrite: bool,
) -> None:
    """Export v2 JSONL agent traces into events/runs Parquet datasets."""
    from bioflow_ai.services.export.trajectories import default_trajectory_dataset_path, export_trajectories
    from bioflow_ai.utils.observability.trajectories import get_trajectory_root

    resolved_input = input_dir or str(get_trajectory_root())
    resolved_output = output_dir or default_trajectory_dataset_path()
    export_trajectories(resolved_input, resolved_output, agents, skip_invalid=skip_invalid, overwrite=overwrite)


if __name__ == '__main__':
    cli()
