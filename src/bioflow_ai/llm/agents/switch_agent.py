"""Inspect a single workflow input and select one configured branch."""

import json
from pathlib import Path
from typing import Any, Literal

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import before_model
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from pydantic import Field, create_model

from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.containers import (
    ContainerCancelledError,
    ContainerCommandTimeoutError,
    ContainerMount,
    run_command,
)
from bioflow_ai.llm.context import BaseContext
from bioflow_ai.llm.llm_client import LLMMetadata
from bioflow_ai.llm.middleware import EndLoopMiddleware, RequireToolCallMiddleware, TokenStatisticMiddleware
from bioflow_ai.llm.models import get_model
from bioflow_ai.llm.tools.container import _format_timeout_notice, _resolve_timeout, _truncate_project_output
from bioflow_ai.models.setting import ModelRole
from bioflow_ai.schemas.workflow_config import SwitchDecision
from bioflow_ai.services.downstream.workspace import DOWNSTREAM_PYTHON_IMAGE
from bioflow_ai.services.workflow.execution_context import current_cancel_event
from bioflow_ai.utils.llm.structured_output import create_structured_output_tool, extract_structured_output


def run_switch_agent(
    config: dict[str, Any], path: str, *, owner_id: int, thread_id: str, log: Path | None
) -> SwitchDecision:
    """Select one case using a read-only shell and a constrained submission tool."""
    event = current_cancel_event()

    def check_cancelled() -> None:
        if event and event.is_set():
            raise ContainerCancelledError

    @before_model
    def check_step(state: AgentState, runtime: Runtime[BaseContext]) -> None:  # noqa: ARG001
        check_cancelled()

    def trace(message: str) -> None:
        if log:
            with log.open('a', encoding='utf-8') as stream:
                print(message, file=stream)

    check_cancelled()
    role = ModelRole.AGENT if config['model_role'] == 'agent' else ModelRole.SIMPLE
    model = get_model(role)
    metadata = model.metadata or {}
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    trace(f'role={role.value} model={metadata["model_name"]} image={DOWNSTREAM_PYTHON_IMAGE.get_image()}')
    mount = ContainerMount(source=path, target='/data/input', read_only=True)
    limits = get_settings().worker.agent.shell
    maximum = limits.INSPECTION_MAX_TIMEOUT

    @tool
    def shell(command: str, timeout: int | None = None) -> str:
        """Inspect /data/input with a shell command. Optional timeout in seconds."""
        check_cancelled()
        trace(f'$ {command}')
        seconds, error = _resolve_timeout(timeout, default=limits.INSPECTION_DEFAULT_TIMEOUT, maximum=maximum)
        if error:
            trace(error)
            return error
        try:
            code, output = run_command(
                DOWNSTREAM_PYTHON_IMAGE, [mount], command, '/data', timeout=seconds, cancel_event=event
            )
            result = f'Exit {code}\n{_truncate_project_output(output)}'
        except ContainerCommandTimeoutError as exc:
            result = _format_timeout_notice(
                timeout=exc.timeout,
                maximum=maximum,
                partial_output=_truncate_project_output(exc.output),
                mode='inspection',
            )
        trace(result)
        check_cancelled()
        return result

    cases = config['cases']
    ids = tuple(case['id'] for case in cases)
    schema = create_model(
        'BranchChoice',
        selected_case=(Literal[*ids], ...),  # ty: ignore[invalid-type-form]
        reason=(str, Field(min_length=1, description='Concise reason for the choice')),
    )
    agent = create_agent(
        model,
        [shell, create_structured_output_tool(schema)],
        system_prompt=(
            'Choose exactly one configured case. Inspect the read-only file or directory at /data/input '
            'using shell as needed. Finish by calling submit_structured_output once with the case ID and reason.'
        ),
        context_schema=BaseContext,
        middleware=[
            check_step,
            RequireToolCallMiddleware('Use shell or finish with submit_structured_output.'),
            EndLoopMiddleware(),
            TokenStatisticMiddleware('workflow_switch', **{k: metadata[k] for k in LLMMetadata.__required_keys__}),
        ],
    )
    choices = [{key: case[key] for key in ('id', 'label', 'description') if case.get(key)} for case in cases]
    prompt = f'{config["prompt"]}\nCases: {json.dumps(choices, ensure_ascii=False)}'
    output = agent.invoke(
        {'messages': [('user', prompt)]},
        config={'recursion_limit': 32, 'configurable': {'thread_id': thread_id}},
        context=BaseContext(user_id=owner_id),
    )
    check_cancelled()
    choice = extract_structured_output(output, schema)
    decision = SwitchDecision(
        mode='llm', model_id=metadata['model_id'], model_name=metadata['model_name'], **choice.model_dump()
    )
    trace(f'selected_case={decision.selected_case} reason={decision.reason}')
    return decision
