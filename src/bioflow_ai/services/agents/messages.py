"""Prepare conversation messages and generate their display titles."""

from collections import deque
from collections.abc import Sequence
from html import escape
from typing import TYPE_CHECKING, Any, cast

import orjson
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.config import get_config
from sqlalchemy.orm import Session

import bioflow_ai.crud.agent as agent_crud
from bioflow_ai.llm.models import get_long_context_model
from bioflow_ai.models.agent import AgentEvent, AgentRun
from bioflow_ai.schemas.agent import (
    AgentEventType,
    AgentName,
    AgentRunStatus,
    ImageMessagePart,
    WorkflowNodeMessagePart,
)
from bioflow_ai.services.agents.chat_attachment import image_reference_content
from bioflow_ai.utils.observability.token_usage import store_token_usage

if TYPE_CHECKING:
    import uuid

    from bioflow_ai.llm.llm_client import LLMMetadata

MISSING_INPUT_ERROR = 'Agent run input message is missing.'


HISTORY_EVENT_TYPES = (AgentEventType.INPUT_QUEUED, AgentEventType.INPUT_APPLIED, AgentEventType.INTERRUPTED)


def excluded_input_messages(session: Session, run: AgentRun, events: Sequence[AgentEvent]) -> set[str]:
    """Keep current queued inputs out of initial history and omit earlier undelivered inputs.

    A retry carries the undelivered inputs of every run it retries forward instead of dropping them.
    """
    retried: set[uuid.UUID] = set()
    retry_of_uid = run.retry_of_uid
    while retry_of_uid is not None and retry_of_uid not in retried:
        previous = session.get(AgentRun, retry_of_uid)
        if previous is None or previous.status == AgentRunStatus.CANCELLED.value:
            break
        retried.add(retry_of_uid)
        retry_of_uid = previous.retry_of_uid
    applied = {event.payload['message_uid'] for event in events if event.event_type == AgentEventType.INPUT_APPLIED}
    return {
        event.payload['message_uid']
        for event in events
        if event.event_type == AgentEventType.INPUT_QUEUED
        and (event.run_uid == run.uid or (event.run_uid not in retried and event.payload['message_uid'] not in applied))
    }


def interrupt_text(value: object) -> str:
    """Render an interrupt payload as the question the agent asked the user."""
    if not isinstance(value, dict):
        return str(value)
    if 'question' in value:
        return str(value['question'])
    if value.get('kind') == 'questions':
        lines = []
        for item in value.get('questions') or []:
            line = str(item.get('question', ''))
            if choices := item.get('choices'):
                line += f' (choices: {" / ".join(map(str, choices))})'
            lines.append(line)
        return '\n'.join(lines)
    if value.get('kind') == 'plan_approval':
        return 'Please review the analysis plan in PLAN.md and approve it or tell me what to change.'
    if value.get('kind') == 'biodb_acquisition_choice':
        db_name = str(value.get('name') or 'database')
        desc = str(value.get('description') or '').strip()
        query = str(value.get('query') or '').strip()
        lines = [query] if query else [f'The workflow needs biological database "{db_name}".']
        lines.append(f'- Name: {db_name}')
        if desc:
            lines.append(f'- Description: {desc}')
        return '\n'.join(lines)
    if value.get('kind') == 'biodb_download_approval':
        db_name = str(value.get('name') or 'database')
        if value.get('path'):
            path = str(value.get('path') or '')
            size = str(value.get('size') or 'unknown')
            return f'Please review and approve registering local BioDB "{db_name}" (path: {path}, size: {size}).'
        dl_size = str(value.get('estimated_download_size') or 'unknown')
        disk_free = str(value.get('disk_free') or 'unknown')
        urls = ', '.join(map(str, value.get('source_urls') or []))
        return (
            f'Please review and approve downloading BioDB "{db_name}" '
            f'(estimated download: {dl_size}, available disk: {disk_free}'
            f'{f", sources: {urls}" if urls else ""}).'
        )
    if 'max_token' in value:
        return f'The conversation has reached {value["max_token"]} tokens. Should I continue?'
    return orjson.dumps(value, option=orjson.OPT_NON_STR_KEYS).decode()


def load_langchain_messages(session: Session, run: AgentRun) -> tuple[list[BaseMessage], HumanMessage]:
    """Rebuild the session conversation for a new run.

    Restores durable user images, puts each ``ask_human`` question before the reply it received, and drops
    the original request of a failed run once a retry has re-sent it.
    """
    history: list[BaseMessage] = []
    current: HumanMessage | None = None
    events = agent_crud.list_session_events(session, run.session_uid, HISTORY_EVENT_TYPES)
    excluded = excluded_input_messages(session, run, events)
    runs = agent_crud.list_runs(session, run.session_uid)
    retried = {item.retry_of_uid for item in runs if item.retry_of_uid}
    replaced_cancelled = {
        item.uid for item in runs if item.uid in retried and item.status == AgentRunStatus.CANCELLED.value
    }
    questions = deque(
        event for event in events if event.event_type == AgentEventType.INTERRUPTED and event.run_uid not in retried
    )
    started: set[uuid.UUID] = set()
    for message in agent_crud.list_messages(session, run.session_uid):
        if message.run_uid in replaced_cancelled:
            continue
        while questions and questions[0].create_time <= message.create_time:
            question = questions.popleft()
            history.append(
                AIMessage(content=interrupt_text(question.payload.get('value')), id=f'interrupt-{question.id}')
            )
        first_of_run = message.role == 'user' and message.run_uid not in started
        if first_of_run:
            started.add(message.run_uid)
        if str(message.uid) in excluded or (first_of_run and message.run_uid in retried):
            continue
        content = parts_content(message.parts)
        if not content:
            continue
        if message.role == 'assistant':
            history.append(AIMessage(content=content, id=str(message.uid)))
        else:
            node = next((part for part in message.parts if part.get('type') == 'workflow_node'), None)
            converted = HumanMessage(
                content=content,
                id=str(message.uid),
                additional_kwargs={'workflow_node': node} if node is not None else {},
            )
            history.append(converted)
            if message.run_uid == run.uid and current is None:
                current = converted
    if run.agent_name == AgentName.AUTO_EXECUTOR and (
        wakeup := agent_crud.initial_payload(session, run.uid).get('wakeup_payload')
    ):
        # Internal input exists only in the model context, never in the user message journal.
        current = HumanMessage(
            content='<workflow_wakeup>' + orjson.dumps(wakeup).decode() + '</workflow_wakeup>',
            additional_kwargs={'wakeup_payload': wakeup},
        )
        history.append(current)
    if current is None:
        raise ValueError(MISSING_INPUT_ERROR)
    return history, current


def parts_content(parts: list[dict[str, Any]]) -> str | list[str | dict]:
    """Keep text-only compatibility and structured blocks for image messages."""
    content: list[str | dict] = []
    for part in parts:
        if part.get('type') == 'text':
            content.append({'type': 'text', 'text': str(part.get('text', ''))})
        elif part.get('type') == 'image':
            content.extend(image_reference_content(ImageMessagePart.model_validate(part)))
        elif part.get('type') == 'pdf':
            content.append({'type': 'text', 'text': f'<PDF id="{escape(str(part["file_id"]), quote=True)}">'})
        elif part.get('type') == 'workflow_node':
            node = WorkflowNodeMessagePart.model_validate(part)
            content.append(
                {
                    'type': 'text',
                    'text': '\n<workflow_node_attachment>\n'
                    + node.model_dump_json()
                    + '\n</workflow_node_attachment>\n',
                }
            )
    if not any(part.get('type') == 'image' for part in parts):
        return ''.join(str(part['text']) for part in content if isinstance(part, dict))
    return content


def wrap_request(content: str | list[str | dict], opening: str, closing: str) -> str | list[str | dict]:
    """Wrap a request in text delimiters while preserving its image blocks."""
    if isinstance(content, str):
        return f'{opening}{content}{closing}'
    return [{'type': 'text', 'text': opening}, *content, {'type': 'text', 'text': closing}]


async def generate_title(history: list[BaseMessage], user_id: int) -> str:
    """总结对话并生成标题."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ('system', '你是一个总结专家, 请根据给出的对话历史, 为对话生成一个简短的题目。'),
            MessagesPlaceholder(variable_name='history'),
            ('user', '为上述对话生成一个简短的题目。'),
        ]
    )
    llm = get_long_context_model()
    chain = prompt | llm
    result = await chain.ainvoke({'history': history})

    metadate = cast('LLMMetadata', llm.metadata)
    store_token_usage(
        'generate_title',
        user_id,
        get_config()['configurable'].get('thread_id', None),
        token_usage=result.usage_metadata,
        setting_key=metadate['setting_key'],
        model_id=metadate['model_id'],
        input_price=metadate['input_price'],
        output_price=metadate['output_price'],
        cache_read_price=metadate['cache_read_price'],
    )

    if isinstance(result.content, list):
        return f'{result.content}'
    return result.content.strip()
