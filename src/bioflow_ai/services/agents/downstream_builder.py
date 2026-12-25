# ruff: noqa: RUF001
"""Prepare three-stage same-session and fresh-session inputs for ``downstream-builder``."""

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session

from bioflow_ai.schemas.downstream import AvailableInputsResponse
from bioflow_ai.services.agents.project_documents import PLAN_FILENAME, SAMPLES_FILENAME
from bioflow_ai.services.downstream.workspace import list_available_inputs

DOWNSTREAM_BUILD_REQUEST = 'Now build, run, and verify the downstream analysis workflow in /workspace.'

MISSING_UPSTREAM_OUTPUTS_ZH = (
    '当前项目尚未产出可用于下游分析的动态结果（`sample_mark` 样本集合或已落盘的 `project_mark` 文件）。'
    '请先构建并运行上游工作流产出结果文件后，再开始下游统计分析与可视化。'
)
MISSING_UPSTREAM_OUTPUTS_EN = (
    'This project does not yet have any materialized upstream dynamic outputs '
    '(`sample_mark` collections or non-prefix `project_mark` files). '
    'Please run an upstream workflow first, then start downstream statistical analysis and visualization.'
)


def has_upstream_dynamic_outputs(session: Session, project_id: int) -> bool:
    """Return whether the project has at least one materialized ``sample_mark`` or ``project_mark``."""
    available = list_available_inputs(session, project_id)
    return bool(available.sample_collections or available.project_marks)


def missing_upstream_outputs_message(language: str | None) -> str:
    """Return a localized message guiding the user to run an upstream workflow first."""
    is_en = (language or '').strip().lower() == 'en'
    return MISSING_UPSTREAM_OUTPUTS_EN if is_en else MISSING_UPSTREAM_OUTPUTS_ZH


def format_available_inputs_block(available: AvailableInputsResponse) -> str:
    """Format available ``data/`` inputs concisely for the ``downstream-builder`` prompt."""
    lines: list[str] = ['### Dynamic sample_mark collections (mounted under `data/collections/`)']
    if available.sample_collections:
        lines.extend(
            f'- `mark_name="{col.mark_name}"` -> `{col.rel_path}` ({col.sample_count} samples)'
            for col in available.sample_collections
        )
    else:
        lines.append('- (none)')

    lines.append('')
    lines.append('### Dynamic project_mark files/dirs (mounted under `data/project_marks/`)')
    if available.project_marks:
        for mark in available.project_marks:
            desc = f' — {mark.description}' if mark.description else ''
            kind_tag = 'dir' if mark.is_dir else 'file'
            lines.append(f'- `keyword="proj:{mark.keyword}"` ({kind_tag}) -> `{mark.rel_path}`{desc}')
    else:
        lines.append('- (none)')

    lines.append('')
    lines.append('### Static project_files (mounted on demand under `data/project_files/` when referenced)')
    if available.project_files:
        for file_item in available.project_files:
            desc = f' — {file_item.description}' if file_item.description else ''
            kind_tag = 'dir' if file_item.is_dir else 'file'
            lines.append(f'- `keyword="proj:{file_item.keyword}"` ({kind_tag}) -> `{file_item.rel_path}`{desc}')
    else:
        lines.append('- (none)')

    return '\n'.join(lines)


def prepare_downstream_builder_input(
    history: list[BaseMessage],
    current_message: HumanMessage,
    project_root: Path,
    available: AvailableInputsResponse,
    *,
    workflow_uid: str,
    workflow_name: str,
    existing_graph_toml: str = '',
) -> dict[str, Any]:
    """Keep session history and inject ``SAMPLES.md``, ``PLAN.md``, and ``data/`` inventory."""
    previous = [message for message in history if message is not current_message]
    context_sections: list[str] = []

    samples_path = project_root / SAMPLES_FILENAME
    if samples_path.is_file():
        samples_text = samples_path.read_text(encoding='utf-8').strip()
        if samples_text:
            context_sections.append(f'<SampleInfo>\n{samples_text}\n</SampleInfo>')

    plan_path = project_root / PLAN_FILENAME
    if plan_path.is_file():
        plan_text = plan_path.read_text(encoding='utf-8').strip()
        if plan_text:
            context_sections.append(f'<Plan>\n{plan_text}\n</Plan>')

    context_sections.append(
        f'<AvailableDownstreamInputs>\n{format_available_inputs_block(available)}\n</AvailableDownstreamInputs>'
    )
    graph_preview = existing_graph_toml.strip() or '(empty)'
    context_sections.append(
        '<DownstreamWorkspaceInfo>\n'
        f'workflow_uid: {workflow_uid}\n'
        f'workflow_name: {workflow_name}\n'
        f'current_graph_toml:\n```toml\n{graph_preview}\n```\n'
        '</DownstreamWorkspaceInfo>'
    )

    handoff_messages: list[BaseMessage] = [
        AIMessage(
            content=(
                '[Process collapsed]\n'
                'Downstream analysis workspace context and available upstream outputs:\n'
                + '\n\n'.join(context_sections)
            )
        ),
        current_message or HumanMessage(content=DOWNSTREAM_BUILD_REQUEST),
    ]
    return {'messages': [*previous, *handoff_messages]}
