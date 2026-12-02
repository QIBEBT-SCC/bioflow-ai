# ruff: noqa: RUF001
"""Deterministic and lightweight LLM routing for project chat requests."""

import asyncio
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import orjson
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

import bioflow_ai.crud.agent as agent_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.llm.models import get_simple_model
from bioflow_ai.models.agent import AgentMessage, AgentRun
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.schemas.agent import AgentName
from bioflow_ai.services.agents.downstream_builder import (
    has_upstream_dynamic_outputs,
    missing_upstream_outputs_message,
)
from bioflow_ai.services.agents.workflow_builder import has_project_plan
from bioflow_ai.services.workflow.diagnosis import load_latest_diagnosis_report
from bioflow_ai.utils.observability.token_usage import store_token_usage

if TYPE_CHECKING:
    from bioflow_ai.llm.llm_client import LLMMetadata

ROUTER_TIMEOUT_SECONDS = 15.0
MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_CHARS = 600
MAX_CURRENT_TEXT_CHARS = 2000
AUTO_ROUTE_PROJECT_REQUIRED_ERROR = 'Auto-routing requires a project-scoped run.'

REDIRECT_WITH_RUNS_ZH = '请点进具体的运行实例页面后再针对该工作流运行进行提问或修复。'
REDIRECT_WITH_RUNS_EN = 'Please open a specific workflow run instance first, then ask questions or request fixes there.'
REDIRECT_NO_RUNS_ZH = (
    '当前项目还没有实际存在的运行记录，请至少先运行一个工作流，再点进对应的运行实例页面进行提问或修复。'
)
REDIRECT_NO_RUNS_EN = (
    'This project has no workflow run records yet. Please run a workflow first, '
    'then open that run instance to ask questions or request fixes.'
)

_PROJECT_ROOT_WITH_PLAN_SYSTEM_PROMPT = """You are a fast routing classifier for a bioinformatics workflow platform.
The user is chatting from the project root where both SAMPLES.md and PLAN.md already exist.
Classify the user's latest message into one of four routes and output valid JSON matching {"route": "<choice>"}:

1. "workflow-builder": The user clearly instructs or confirms to start building/generating the upstream CLI workflow(s) from the plan (e.g., "开始构建工作流", "build the workflow now", "好的，开始搭建吧", "generate the pipeline").
2. "downstream-builder": The user asks to start or iterate on downstream statistical analysis, Python/Polars data analysis, differential expression/enrichment/clustering tables, or scientific plotting/visualization on completed upstream outputs (e.g., "上游跑完了，开始写下游分析", "做差异分析并画火山图", "start downstream analysis", "plot heatmap").
3. "workflow-run-help": The user is asking about a specific upstream workflow execution/run, runtime errors, logs, results, or asking to inspect/debug/fix an existing upstream workflow run (e.g., "帮我修复这个工作流", "为什么运行失败了", "看看运行结果", "fix the failed workflow").
4. "project-planner": The user is asking general questions about the project, samples, plan details, wants to adjust/discuss the plan or samples, or anything else that does not fit the routes above.

Respond strictly in JSON with a single field "route"."""

_PROJECT_ROOT_NO_PLAN_WITH_RUNS_SYSTEM_PROMPT = """You are a fast routing classifier for a bioinformatics workflow platform.
The user is chatting from the project root. PLAN.md/SAMPLES.md are not complete yet, and this project already has workflow run records or upstream outputs.
Classify the user's latest message into one of three routes and output valid JSON matching {"route": "<choice>"}:

1. "downstream-builder": The user asks to run or build downstream statistical analysis, Python/Polars data processing, or scientific plotting/visualization on upstream results.
2. "workflow-run-help": The user is asking about a specific upstream workflow execution/run, runtime errors, logs, results, or asking to inspect/debug/fix a workflow run.
3. "project-planner": The user wants to plan an analysis, register samples, discuss bioinformatics methods, or ask general project questions.

Respond strictly in JSON with a single field "route"."""

_WORKFLOW_RUN_SYSTEM_PROMPT = """You are a fast routing classifier inside a specific workflow run instance page.
Two agents are available:
- "workflow-assistant": Read-only assistant that answers questions about the workflow/run, inspects logs/outputs, diagnoses problems, and writes a diagnosis report.
- "workflow-fixer": Editing agent that modifies the workflow template (parameters, nodes, edges, code, subgraphs).

Decide which agent should handle the user's latest request and output valid JSON matching {"route": "<choice>"}:

1. Choose "workflow-assistant" if:
   - The user is only asking questions, seeking explanations, inspecting nodes/logs/outputs, or does NOT express intent to modify the workflow.
   - OR the user asks vaguely to "check what is wrong and fix it" / "看看哪里有问题并帮我改" WITHOUT giving concrete modification instructions, AND `has_diagnosis_report` is false AND the recent conversation for this run does NOT already contain an AI diagnosis or concrete modification proposal.
2. Choose "workflow-fixer" if:
   - The user gives concrete modification instructions (e.g., change a parameter/threads/memory, add/remove/replace a node, update code, fix an edge/connection, apply a specific change), OR
   - The user asks to apply/perform a fix AND (`has_diagnosis_report` is true OR the recent conversation for this run already contains an AI diagnosis or concrete modification suggestions).

Respond strictly in JSON with a single field "route"."""


class RouteDecision(BaseModel):
    """Result of routing an automatic chat request."""

    model_config = ConfigDict(frozen=True)

    target_agent: AgentName | None = None
    direct_reply: str | None = None


class ProjectRootWithPlanChoice(BaseModel):
    """Structured output for project root routing when plan and samples exist."""

    route: Literal['project-planner', 'workflow-builder', 'downstream-builder', 'workflow-run-help']


class ProjectRootNoPlanWithRunsChoice(BaseModel):
    """Structured output for project root routing when plan is missing but runs exist."""

    route: Literal['project-planner', 'downstream-builder', 'workflow-run-help']


class WorkflowRunChoice(BaseModel):
    """Structured output for routing inside a workflow run instance."""

    route: Literal['workflow-assistant', 'workflow-fixer']


class RoutingContext(BaseModel):
    """Database-free snapshot collected before calling the lightweight routing model."""

    model_config = ConfigDict(frozen=True)

    run_uid: uuid.UUID
    owner_id: int
    language: str | None = None
    is_run_instance: bool
    has_plan: bool
    has_runs: bool
    has_diagnosis_report: bool
    has_downstream_workflow_target: bool = False
    has_upstream_dynamic_outputs: bool = False
    source_run_status: str | None = None
    current_text: str
    node_summary: str | None = None
    history_lines: tuple[str, ...] = ()


def redirect_message(*, has_runs: bool, language: str | None) -> str:
    """Return the localized guidance telling the user to open a run instance."""
    is_en = (language or '').strip().lower() == 'en'
    if has_runs:
        return REDIRECT_WITH_RUNS_EN if is_en else REDIRECT_WITH_RUNS_ZH
    return REDIRECT_NO_RUNS_EN if is_en else REDIRECT_NO_RUNS_ZH


def _truncate(text: str, limit: int) -> str:
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return f'{stripped[: limit - 1].rstrip()}…'


def _extract_message_parts_text(parts: Sequence[dict[str, Any]]) -> str:
    texts = [str(part.get('text', '')).strip() for part in parts if part.get('type') == 'text']
    return '\n'.join(item for item in texts if item)


def _extract_langchain_text(message: HumanMessage) -> str:
    if isinstance(message.content, str):
        return message.content.strip()
    texts: list[str] = []
    for part in message.content:
        if isinstance(part, str):
            if part.strip():
                texts.append(part.strip())
        elif isinstance(part, dict) and part.get('type') == 'text':
            text = str(part.get('text', '')).strip()
            if text:
                texts.append(text)
    return '\n'.join(texts)


def _format_node_summary(message: HumanMessage) -> str | None:
    node = message.additional_kwargs.get('workflow_node')
    if not isinstance(node, dict):
        return None
    summary = {
        'node_id': node.get('node_id'),
        'name': node.get('name'),
        'node_type': node.get('node_type'),
        'subgraph_labels': node.get('subgraph_labels') or [],
    }
    return orjson.dumps(summary).decode()


def _format_history_lines(messages: Sequence[tuple[AgentMessage, str]]) -> tuple[str, ...]:
    lines: list[str] = []
    for message, agent_name in messages:
        text = _extract_message_parts_text(message.parts)
        if not text:
            continue
        speaker = 'user' if message.role == 'user' else f'assistant({agent_name})'
        lines.append(f'{speaker}: {_truncate(text, MAX_MESSAGE_CHARS)}')
    if len(lines) > MAX_HISTORY_MESSAGES:
        return tuple(lines[-MAX_HISTORY_MESSAGES:])
    return tuple(lines)


def prepare_routing_context(
    session: Session,
    *,
    run: AgentRun,
    current_message: HumanMessage,
    project_root: Path,
    source_run: WorkflowRun | None,
    language: str | None,
) -> RoutingContext:
    """Collect all DB and filesystem facts needed to route a run without holding a DB session across awaits."""
    current_text = _truncate(_extract_langchain_text(current_message), MAX_CURRENT_TEXT_CHARS)
    node_summary = _format_node_summary(current_message)

    if source_run is not None:
        has_diagnosis_report = (
            load_latest_diagnosis_report(
                session,
                session_uid=run.session_uid,
                source_run_uid=source_run.uid,
                project_root=project_root,
            )
            is not None
        )
        raw_history = agent_crud.list_target_messages(
            session,
            run.session_uid,
            source_run.uid,
            exclude_run_uid=run.uid,
        )
        return RoutingContext(
            run_uid=run.uid,
            owner_id=run.agent_session.owner_id,
            language=language,
            is_run_instance=True,
            has_plan=False,
            has_runs=True,
            has_diagnosis_report=has_diagnosis_report,
            source_run_status=str(source_run.status),
            current_text=current_text,
            node_summary=node_summary,
            history_lines=_format_history_lines(raw_history),
        )

    if run.project_id is None:
        raise ValueError(AUTO_ROUTE_PROJECT_REQUIRED_ERROR)

    has_plan = has_project_plan(project_root)
    has_runs = run_crud.has_project_runs(session, run.project_id)
    has_downstream_target = agent_crud.get_run_downstream_target(session, run.uid) is not None
    has_dynamic_outputs = has_upstream_dynamic_outputs(session, run.project_id)
    raw_history = (
        ()
        if not has_plan and not has_runs and not has_dynamic_outputs
        else agent_crud.list_recent_session_messages(session, run.session_uid, exclude_run_uid=run.uid)
    )
    return RoutingContext(
        run_uid=run.uid,
        owner_id=run.agent_session.owner_id,
        language=language,
        is_run_instance=False,
        has_plan=has_plan,
        has_runs=has_runs,
        has_diagnosis_report=False,
        has_downstream_workflow_target=has_downstream_target,
        has_upstream_dynamic_outputs=has_dynamic_outputs,
        source_run_status=None,
        current_text=current_text,
        node_summary=node_summary,
        history_lines=_format_history_lines(raw_history),
    )


def _record_router_usage(model: Any, raw_response: Any, *, owner_id: int, run_uid: uuid.UUID) -> None:
    try:
        metadata = cast('LLMMetadata | None', getattr(model, 'metadata', None))
        usage_metadata = getattr(raw_response, 'usage_metadata', None)
        if not isinstance(metadata, dict) or usage_metadata is None:
            return
        store_token_usage(
            'agent_router',
            owner_id,
            str(run_uid),
            token_usage=usage_metadata,
            setting_key=metadata['setting_key'],
            model_id=metadata['model_id'],
            input_price=metadata['input_price'],
            output_price=metadata['output_price'],
            cache_read_price=metadata['cache_read_price'],
        )
    except Exception:
        logger.warning('Failed to store token usage for agent router run {}.', run_uid)


async def _classify[T: BaseModel](
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    *,
    owner_id: int,
    run_uid: uuid.UUID,
) -> T | None:
    model = get_simple_model()
    runnable = model.with_structured_output(schema, include_raw=True)
    result = await asyncio.wait_for(
        runnable.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]),
        timeout=ROUTER_TIMEOUT_SECONDS,
    )
    if isinstance(result, dict):
        _record_router_usage(model, result.get('raw'), owner_id=owner_id, run_uid=run_uid)
        parsed = result.get('parsed')
        if isinstance(parsed, schema):
            return parsed
        return None
    if isinstance(result, schema):
        return result
    return None


def _build_project_root_prompt(ctx: RoutingContext) -> str:
    history_block = '\n'.join(ctx.history_lines) if ctx.history_lines else '(none)'
    return (
        f'has_plan_and_samples: {str(ctx.has_plan).lower()}\n'
        f'has_workflow_runs: {str(ctx.has_runs).lower()}\n'
        f'has_upstream_dynamic_outputs: {str(ctx.has_upstream_dynamic_outputs).lower()}\n'
        f'recent_conversation:\n{history_block}\n\n'
        f'latest_user_message:\n{ctx.current_text}'
    )


def _build_workflow_run_prompt(ctx: RoutingContext) -> str:
    history_block = '\n'.join(ctx.history_lines) if ctx.history_lines else '(none)'
    node_block = ctx.node_summary or '(none)'
    return (
        f'source_run_status: {ctx.source_run_status or "unknown"}\n'
        f'has_diagnosis_report: {str(ctx.has_diagnosis_report).lower()}\n'
        f'attached_node: {node_block}\n'
        f'run_conversation_history:\n{history_block}\n\n'
        f'latest_user_message:\n{ctx.current_text}'
    )


def _route_downstream_with_gate(ctx: RoutingContext) -> RouteDecision:
    if ctx.has_upstream_dynamic_outputs:
        return RouteDecision(target_agent=AgentName.DOWNSTREAM_BUILDER)
    return RouteDecision(direct_reply=missing_upstream_outputs_message(ctx.language))


async def resolve_route_decision(ctx: RoutingContext) -> RouteDecision:
    """Resolve the route decision from a prepared routing context."""
    if not ctx.is_run_instance:
        if ctx.has_downstream_workflow_target:
            return _route_downstream_with_gate(ctx)
        if not ctx.has_plan and not ctx.has_runs and not ctx.has_upstream_dynamic_outputs:
            return RouteDecision(target_agent=AgentName.PROJECT_PLANNER)

        user_prompt = _build_project_root_prompt(ctx)
        if not ctx.has_plan:
            try:
                choice = await _classify(
                    ProjectRootNoPlanWithRunsChoice,
                    _PROJECT_ROOT_NO_PLAN_WITH_RUNS_SYSTEM_PROMPT,
                    user_prompt,
                    owner_id=ctx.owner_id,
                    run_uid=ctx.run_uid,
                )
            except Exception as error:
                logger.warning('Agent router fallback to project-planner for run {}: {}', ctx.run_uid, error)
                return RouteDecision(target_agent=AgentName.PROJECT_PLANNER)
            if choice is not None and choice.route == 'downstream-builder':
                return _route_downstream_with_gate(ctx)
            if choice is not None and choice.route == 'workflow-run-help':
                return RouteDecision(direct_reply=redirect_message(has_runs=ctx.has_runs, language=ctx.language))
            return RouteDecision(target_agent=AgentName.PROJECT_PLANNER)

        try:
            choice = await _classify(
                ProjectRootWithPlanChoice,
                _PROJECT_ROOT_WITH_PLAN_SYSTEM_PROMPT,
                user_prompt,
                owner_id=ctx.owner_id,
                run_uid=ctx.run_uid,
            )
        except Exception as error:
            logger.warning('Agent router fallback to project-planner for run {}: {}', ctx.run_uid, error)
            return RouteDecision(target_agent=AgentName.PROJECT_PLANNER)
        if choice is None or choice.route == 'project-planner':
            return RouteDecision(target_agent=AgentName.PROJECT_PLANNER)
        if choice.route == 'workflow-builder':
            return RouteDecision(target_agent=AgentName.WORKFLOW_BUILDER)
        if choice.route == 'downstream-builder':
            return _route_downstream_with_gate(ctx)
        return RouteDecision(direct_reply=redirect_message(has_runs=ctx.has_runs, language=ctx.language))

    try:
        choice = await _classify(
            WorkflowRunChoice,
            _WORKFLOW_RUN_SYSTEM_PROMPT,
            _build_workflow_run_prompt(ctx),
            owner_id=ctx.owner_id,
            run_uid=ctx.run_uid,
        )
    except Exception as error:
        logger.warning('Agent router fallback to workflow-assistant for run {}: {}', ctx.run_uid, error)
        return RouteDecision(target_agent=AgentName.WORKFLOW_ASSISTANT)
    if choice is not None and choice.route == 'workflow-fixer':
        return RouteDecision(target_agent=AgentName.WORKFLOW_FIXER)
    return RouteDecision(target_agent=AgentName.WORKFLOW_ASSISTANT)


async def route_agent_request(
    session: Session,
    *,
    run: AgentRun,
    current_message: HumanMessage,
    project_root: Path,
    source_run: WorkflowRun | None,
    language: str | None,
) -> RouteDecision:
    """Classify an automatic project chat request into a concrete agent or direct reply."""
    ctx = prepare_routing_context(
        session,
        run=run,
        current_message=current_message,
        project_root=project_root,
        source_run=source_run,
        language=language,
    )
    return await resolve_route_decision(ctx)
