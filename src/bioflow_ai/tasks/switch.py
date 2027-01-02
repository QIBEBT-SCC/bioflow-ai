"""Executors for single-choice path routing and exclusive coalescing."""

from pathlib import Path
from typing import Any

from bioflow_ai.schemas.react_flow import TaskInput
from bioflow_ai.schemas.workflow_config import MergeSelection, SwitchDecision, ToolOutput
from bioflow_ai.services.workflow.branch_semantics import evaluate_rule_switch
from bioflow_ai.services.workflow.execution_context import active_merge_input, get_node_output, switch_run_context


def execute_switch(*, inputs: dict[str, TaskInput], config: dict[str, Any]) -> ToolOutput:
    """Forward the original path on exactly one output."""
    source = inputs['path']
    path, sample = get_node_output(source.source_uid, source.source_k)
    if config['mode'] == 'llm':
        from bioflow_ai.llm.agents.switch_agent import run_switch_agent

        if not Path(path).exists():
            raise FileNotFoundError(path)
        owner_id, thread_id, base_dir = switch_run_context()
        log = Path(base_dir) / '11_run.log' if base_dir else None
        decision = run_switch_agent(config, path, owner_id=owner_id, thread_id=thread_id, log=log)
        return ToolOutput(result={decision.selected_case: path}, log=log, sample_name=sample, control=decision)
    value = None
    if config['rule']['kind'] == 'value':
        if not Path(path).exists():
            raise FileNotFoundError(path)
        text = inputs['value']
        value, _ = get_node_output(text.source_uid, text.source_k)
    decision = SwitchDecision.model_validate(evaluate_rule_switch(config, folder=path, raw_value=value))
    return ToolOutput(result={decision.selected_case: path}, sample_name=sample, control=decision)


def execute_merge(*, inputs: dict[str, list[TaskInput]], output_kind: str) -> ToolOutput:
    """Forward the selected path without materializing a new workspace."""
    source = active_merge_input(inputs['candidates'])
    path, sample = get_node_output(source.source_uid, source.source_k)
    if not Path(path).exists():
        raise FileNotFoundError(path)
    if (output_kind == 'file' and not Path(path).is_file()) or (output_kind == 'directory' and not Path(path).is_dir()):
        msg = f'Merge expected {output_kind}: {path}'
        raise ValueError(msg)
    selection = MergeSelection(selected_source_uid=source.source_uid, selected_handle=source.source_k)
    return ToolOutput(result={'path': path}, sample_name=sample, control=selection)
