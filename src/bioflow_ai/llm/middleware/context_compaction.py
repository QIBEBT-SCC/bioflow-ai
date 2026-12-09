"""Summarize oversized history before sampling while preserving initial conversation messages."""

from typing import Any, NotRequired

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState
from langchain_core.messages import HumanMessage, RemoveMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

from bioflow_ai.llm.models import get_long_context_model

DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_COMPACTION_RATIO = 0.9

COMPACTION_PROMPT = """You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.
"""
SUMMARY_PREFIX = (
    'Another language model started to solve this problem and produced a summary of its thinking process. '
    'You also have access to the state of the tools that were used by that language model. '
    'Use this to build on the work that has already been done and avoid duplicating work. '
    'Here is the summary produced by the other language model, use the information in this summary '
    'to assist with your own analysis:'
)


class ContextCompactionState(AgentState[Any]):
    msg_to_keep: NotRequired[int]


class ContextCompactionMiddleware(AgentMiddleware[Any, Any]):
    """Check history size, summarize once, then replace messages in graph state."""

    state_schema = ContextCompactionState

    def __init__(
        self,
        context_window: int | None = None,
        *,
        ratio: float = DEFAULT_COMPACTION_RATIO,
    ) -> None:
        super().__init__()

        effective_window = context_window if context_window and context_window > 0 else DEFAULT_CONTEXT_WINDOW
        self.token_limit = int(effective_window * ratio)
        self._prompt = ChatPromptTemplate.from_messages(
            [MessagesPlaceholder('messages'), HumanMessage(content=COMPACTION_PROMPT)]
        )

    def before_agent(self, state: ContextCompactionState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Record the initial message count once so compaction preserves initial messages."""
        if state.get('msg_to_keep') is not None:
            return None
        return {'msg_to_keep': len(state['messages'])}

    async def abefore_agent(self, state: ContextCompactionState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Record the initial message count asynchronously."""
        return self.before_agent(state, runtime)

    def _should_compact(self, state: ContextCompactionState) -> bool:
        return (
            self.token_limit > 0
            and len(state['messages']) > state.get('msg_to_keep', 1)
            and count_tokens_approximately(state['messages']) >= self.token_limit
        )

    @staticmethod
    def _replace_messages(state: ContextCompactionState, summary: str) -> dict[str, Any]:
        return {
            'messages': [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *state['messages'][: state.get('msg_to_keep', 1)],
                HumanMessage(content=f'{SUMMARY_PREFIX}\n{summary}'),
            ],
        }

    def before_model(self, state: ContextCompactionState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Persist the summary before the ordinary model call."""
        if not self._should_compact(state):
            return None
        summary = (self._prompt | get_long_context_model() | StrOutputParser()).invoke({'messages': state['messages']})
        return self._replace_messages(state, summary)

    async def abefore_model(self, state: ContextCompactionState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Summarize and replace messages asynchronously."""
        if not self._should_compact(state):
            return None
        summary = await (self._prompt | get_long_context_model() | StrOutputParser()).ainvoke(
            {'messages': state['messages']}
        )
        return self._replace_messages(state, summary)
