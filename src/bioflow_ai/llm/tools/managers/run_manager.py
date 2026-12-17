"""Read a selected run's snapshot and inspect its evidence."""

import asyncio
from typing import Any

import orjson
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.llm.context import WorkflowAssistantContext, WorkflowEditorContext
from bioflow_ai.llm.tools.container import inspect_run_source
from bioflow_ai.llm.tools.managers.actions import parse_action
from bioflow_ai.llm.tools.workflow_diagnosis import run_evidence


class RunScope(BaseModel):
    model_config = ConfigDict(extra='forbid')
    subgraph_path: list[str] | None = Field(None, description='Nested subgraph IDs in the selected run')
    child_run_uid: str | None = Field(None, description='ForEach child UID returned by children')


class RunPage(RunScope):
    offset: int = Field(0, ge=0, description='Continue at next_offset')
    limit: int = Field(20, ge=1, le=100, description='Page size, 1 to 100')
    failed_only: bool = Field(default=True, description='Set false to include successful nodes or child runs')


class RunOverview(RunPage):
    node_id: str | None = Field(None, min_length=1, description='Focus on this node instead of filtering by failure')
    upstream_depth: int = Field(0, ge=0, description='Upstream hops from the selected node or failed nodes')


class RunChildren(RunPage):
    node_id: str = Field(min_length=1, description='ForEach node ID in this scope')


class RunNode(RunScope):
    node_id: str = Field(min_length=1, description='Local node ID in this scope')


class InspectSource(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: str = Field(min_length=1, description='run:current, run:child:<uid>, sample:<tag> or proj:<keyword>')
    command: str = Field(min_length=1, description='Inspect one file or directory mounted read-only at /app/data/input')
    timeout: int | None = Field(None, gt=0, description='Timeout in seconds, only if the default is insufficient')


VALID_OPERATES: dict[str, type[BaseModel] | None] = {
    'overview': RunOverview,
    'node': RunNode,
    'children': RunChildren,
    'shell': InspectSource,
}


@tool
async def run_manager(
    action: str, params: dict[str, Any], runtime: ToolRuntime[WorkflowAssistantContext | WorkflowEditorContext]
) -> str | Command:
    """Read run evidence with overview, node, children or shell. Use help for one action's parameters."""
    context = runtime.context
    if not context.source_run_uid:
        return 'No workflow run was selected.'
    query = parse_action(action, params, VALID_OPERATES, runtime.tool_call_id)
    if isinstance(query, Command):
        return query
    if query is None:
        return 'Run action requires a parameter schema.'
    if isinstance(query, InspectSource):
        return await inspect_run_source(context, query.source, query.command, query.timeout)
    result = await asyncio.to_thread(run_evidence, context, action, **query.model_dump())
    return orjson.dumps(result).decode()
