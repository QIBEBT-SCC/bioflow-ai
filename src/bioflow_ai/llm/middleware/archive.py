import hashlib
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ExtendedModelResponse, ModelCallResult, ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, message_to_dict
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from langgraph.graph import MessagesState
from langgraph.types import Command
from loguru import logger

from bioflow_ai.utils.jsonable import to_jsonable
from bioflow_ai.utils.observability.trajectories import (
    LocalEventStore,
    TraceContext,
    TrajectoryStore,
    get_active_trace,
    is_trajectory_enabled,
    trace_scope,
)


def _convert_message(value: Any) -> Any:
    if isinstance(value, BaseMessage):
        return message_to_dict(value)
    return value


def _jsonable(value: Any) -> Any:
    """Convert agent values to JSON-compatible objects without serializing credentials."""
    return to_jsonable(value, convert=_convert_message)


def _hash_jsonable(value: Any) -> str:
    return hashlib.sha256(orjson.dumps(value, option=orjson.OPT_SORT_KEYS | orjson.OPT_NON_STR_KEYS)).hexdigest()


def _state_without_messages(state: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in state.items() if key != 'messages'}


def _tool_schema(tool: BaseTool | dict[str, Any]) -> dict[str, Any]:
    if isinstance(tool, dict):
        return _jsonable(tool)
    try:
        schema = tool.get_input_schema()
        args_schema = schema.model_json_schema()  # ty: ignore[unresolved-attribute]
    except Exception:
        args_schema = None
    return {
        'name': tool.name,
        'description': tool.description,
        'args_schema': args_schema,
    }


def _model_info(request: ModelRequest) -> dict[str, Any]:
    model = request.model
    model_name = getattr(model, 'model_name', None) or getattr(model, 'model', None)
    return {
        'class': f'{model.__class__.__module__}.{model.__class__.__name__}',
        'name': model_name,
    }


def _model_response_payload(response: ModelCallResult) -> dict[str, Any]:
    if isinstance(response, AIMessage):
        return {'messages': [response]}
    if isinstance(response, ExtendedModelResponse):
        payload: dict[str, Any] = {'messages': response.model_response.result}
        if response.model_response.structured_response is not None:
            payload['structured_response'] = response.model_response.structured_response
        if response.command is not None:
            payload['command'] = response.command
        return payload
    payload = {'messages': response.result}
    if response.structured_response is not None:
        payload['structured_response'] = response.structured_response
    return payload


@dataclass
class _SpanState:
    root_agent: str
    root_identity: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    store: TrajectoryStore | None
    enabled: bool
    last_model_hash: str | None = None
    last_system_hash: str | None = None
    last_tools_hash: str | None = None
    last_messages: list[Any] = field(default_factory=list)


class SaveMessagesMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Persist deduplicated model/tool trajectories and link nested SubAgent spans into one JSONL tree."""

    def __init__(
        self,
        agent_name: str,
        *,
        store: TrajectoryStore | None = None,
        root_path: str | Path | None = None,
        enabled: bool | None = None,
    ):
        self.agent_name = agent_name
        self._store = store
        self._root_path = root_path
        self._enabled_override = enabled
        self._spans: dict[tuple[str, str | None], _SpanState] = {}
        self._spans_lock = threading.Lock()

    def _get_store(self) -> TrajectoryStore:
        if self._store is None:
            self._store = LocalEventStore(self._root_path)
        return self._store

    @property
    def store(self) -> TrajectoryStore:
        """Return the active trajectory store, initializing it lazily on first access."""
        return self._get_store()

    def _enabled(self, runtime: Any) -> bool:
        if not bool(getattr(runtime.context, 'save_message', True)):
            return False
        if self._enabled_override is not None:
            return self._enabled_override
        return is_trajectory_enabled()

    @staticmethod
    def _resolve_identity(runtime: Any) -> tuple[str, str | None]:
        try:
            thread_id = get_config().get('configurable', {}).get('thread_id')
        except RuntimeError:
            thread_id = None
        context_id = getattr(runtime.context, 'test_run_id', None)
        identity = str(context_id or thread_id or f'user-{runtime.context.user_id}')
        return identity, str(thread_id) if thread_id else None

    def _resolve_span(self, runtime: Any, *, reset: bool = False) -> tuple[_SpanState, str | None]:
        active = get_active_trace()
        local_identity, thread_id = self._resolve_identity(runtime)
        local_enabled = self._enabled(runtime)

        if active is not None:
            root_agent = active.root_agent
            root_identity = active.root_identity
            trace_id = active.trace_id
            parent_span_id = active.parent_span_id
            span_id = f'{active.parent_span_id}:{self.agent_name}' if active.parent_span_id else self.agent_name
            enabled = active.enabled and local_enabled
            store = (active.store or self._get_store()) if enabled else None
        else:
            root_agent = self.agent_name
            root_identity = local_identity
            trace_id = f'{root_agent}:{root_identity}'
            parent_span_id = None
            span_id = 'root'
            enabled = local_enabled
            store = self._get_store() if enabled else None

        key = (trace_id, parent_span_id)
        with self._spans_lock:
            span = self._spans.get(key)
            if reset or span is None:
                span = _SpanState(
                    root_agent=root_agent,
                    root_identity=root_identity,
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    store=store,
                    enabled=enabled,
                )
                self._spans[key] = span
            else:
                span.enabled = enabled
                span.store = store
            return span, thread_id

    def _release_span(self, span: _SpanState) -> None:
        with self._spans_lock:
            self._spans.pop((span.trace_id, span.parent_span_id), None)

    def _write_event(
        self,
        span: _SpanState,
        thread_id: str | None,
        runtime: Any,
        event_type: str,
        payload: Any,
        *,
        started_at: datetime | None = None,
        duration_ms: float | None = None,
        error: BaseException | None = None,
    ) -> None:
        if not span.enabled or span.store is None:
            return
        try:
            event: dict[str, Any] = {
                'trace_id': span.trace_id,
                'span_id': span.span_id,
                'parent_span_id': span.parent_span_id,
                'agent': self.agent_name,
                'thread_id': thread_id,
                'user_id': getattr(runtime.context, 'user_id', None),
                'event_type': event_type,
                'started_at': started_at or datetime.now(UTC),
                'payload': payload,
            }
            if duration_ms is not None:
                event['duration_ms'] = duration_ms
            if error is not None:
                event['error'] = {'type': type(error).__name__, 'message': str(error)}
            span.store.append_event(span.root_agent, span.root_identity, _jsonable(event))
        except Exception:
            logger.exception(f'Failed to save a {self.agent_name} trajectory event; agent execution will continue.')

    @staticmethod
    def _build_model_request_payload(span: _SpanState, request: ModelRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {}

        model_info = _jsonable(_model_info(request))
        model_hash = _hash_jsonable(model_info)
        if model_hash != span.last_model_hash:
            payload['model'] = model_info
            span.last_model_hash = model_hash

        system_msg = _jsonable(request.system_message)
        system_hash = _hash_jsonable(system_msg)
        if system_hash != span.last_system_hash:
            payload['system_message'] = system_msg
            span.last_system_hash = system_hash

        tools = _jsonable([_tool_schema(tool) for tool in request.tools])
        tools_hash = _hash_jsonable(tools)
        if tools_hash != span.last_tools_hash:
            payload['tools'] = tools
            span.last_tools_hash = tools_hash

        curr_messages = _jsonable(list(request.messages))
        limit = min(len(span.last_messages), len(curr_messages))
        prefix_len = 0
        while prefix_len < limit and span.last_messages[prefix_len] == curr_messages[prefix_len]:
            prefix_len += 1

        if prefix_len > 0:
            payload['messages_mode'] = 'delta'
            payload['messages_base_count'] = prefix_len
            payload['messages'] = curr_messages[prefix_len:]
        else:
            payload['messages_mode'] = 'snapshot'
            payload['messages'] = curr_messages
        payload['messages_count'] = len(curr_messages)
        span.last_messages = curr_messages

        if request.tool_choice is not None:
            payload['tool_choice'] = request.tool_choice
        if request.response_format is not None:
            payload['response_format'] = request.response_format
        if request.model_settings:
            payload['model_settings'] = request.model_settings

        return payload

    def before_agent(self, state: MessagesState, runtime: Any) -> dict[str, Any] | None:  # noqa: D102
        span, thread_id = self._resolve_span(runtime, reset=True)
        if not span.enabled:
            return None
        self._write_event(
            span,
            thread_id,
            runtime,
            'agent_start',
            {
                'context': runtime.context,
                'messages': state.get('messages', []),
                'state': _state_without_messages(state),
            },
        )
        return None

    async def abefore_agent(self, state: MessagesState, runtime: Any) -> dict[str, Any] | None:  # noqa: D102
        return self.before_agent(state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Record one synchronous model request and its response or exception."""
        span, thread_id = self._resolve_span(request.runtime)
        if not span.enabled:
            return handler(request)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        request_payload = self._build_model_request_payload(span, request)
        try:
            response = handler(request)
        except Exception as error:
            self._write_event(
                span,
                thread_id,
                request.runtime,
                'model_call',
                {'request': request_payload},
                started_at=started_at,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=error,
            )
            raise
        self._write_event(
            span,
            thread_id,
            request.runtime,
            'model_call',
            {'request': request_payload, 'response': _model_response_payload(response)},
            started_at=started_at,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Record one asynchronous model request and its response or exception."""
        span, thread_id = self._resolve_span(request.runtime)
        if not span.enabled:
            return await handler(request)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        request_payload = self._build_model_request_payload(span, request)
        try:
            response = await handler(request)
        except Exception as error:
            self._write_event(
                span,
                thread_id,
                request.runtime,
                'model_call',
                {'request': request_payload},
                started_at=started_at,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=error,
            )
            raise
        self._write_event(
            span,
            thread_id,
            request.runtime,
            'model_call',
            {'request': request_payload, 'response': _model_response_payload(response)},
            started_at=started_at,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return response

    @staticmethod
    def _child_trace_context(span: _SpanState, request: ToolCallRequest) -> TraceContext:
        call_id = str(request.tool_call.get('id') or f'tool-{uuid.uuid4().hex[:8]}')
        return TraceContext(
            root_agent=span.root_agent,
            root_identity=span.root_identity,
            trace_id=span.trace_id,
            parent_span_id=f'{span.span_id}/{call_id}',
            store=span.store,
            enabled=span.enabled,
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Record one synchronous tool request and propagate trace context to nested sub-agents."""
        span, thread_id = self._resolve_span(request.runtime)
        child_ctx = self._child_trace_context(span, request)
        if not span.enabled:
            with trace_scope(child_ctx):
                return handler(request)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        payload: dict[str, Any] = {'request': request.tool_call}
        try:
            with trace_scope(child_ctx):
                result = handler(request)
        except Exception as error:
            self._write_event(
                span,
                thread_id,
                request.runtime,
                'tool_call',
                payload,
                started_at=started_at,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=error,
            )
            raise
        payload['response'] = result
        self._write_event(
            span,
            thread_id,
            request.runtime,
            'tool_call',
            payload,
            started_at=started_at,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Record one asynchronous tool request and propagate trace context to nested sub-agents."""
        span, thread_id = self._resolve_span(request.runtime)
        child_ctx = self._child_trace_context(span, request)
        if not span.enabled:
            with trace_scope(child_ctx):
                return await handler(request)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        payload: dict[str, Any] = {'request': request.tool_call}
        try:
            with trace_scope(child_ctx):
                result = await handler(request)
        except Exception as error:
            self._write_event(
                span,
                thread_id,
                request.runtime,
                'tool_call',
                payload,
                started_at=started_at,
                duration_ms=(time.perf_counter() - start) * 1000,
                error=error,
            )
            raise
        payload['response'] = result
        self._write_event(
            span,
            thread_id,
            request.runtime,
            'tool_call',
            payload,
            started_at=started_at,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        return result

    def after_agent(self, state: MessagesState, runtime: Any) -> dict[str, Any] | None:  # noqa: D102
        span, thread_id = self._resolve_span(runtime)
        if not span.enabled:
            self._release_span(span)
            return None
        self._write_event(
            span,
            thread_id,
            runtime,
            'agent_end',
            {'state': _state_without_messages(state)},
        )
        self._release_span(span)
        logger.debug(f'Saved {self.agent_name} trajectory.')
        return None

    async def aafter_agent(self, state: MessagesState, runtime: Any) -> dict[str, Any] | None:  # noqa: D102
        return self.after_agent(state, runtime)
