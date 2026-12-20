"""Validate manager calls and describe only the actions available in the current context."""

from collections.abc import Mapping
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from bioflow_ai.utils.formatters import format_validation_error, schema_to_description


class HelpSchema(BaseModel):
    action: str = Field(description='The action name to get detailed parameters for')


def parse_action(
    action: str,
    params: dict[str, Any],
    operations: Mapping[str, type[BaseModel] | None],
    tool_call_id: str | None,
) -> BaseModel | None | Command:
    """Return validated parameters, None for a parameterless action, or a reply for help and errors."""

    def reply(content: str, *, error: bool = False) -> Command:
        message = ToolMessage(content=content, tool_call_id=tool_call_id, status='error' if error else 'success')
        return Command(update={'messages': [message]})

    if action == 'help':
        if not params:
            return reply(f'Available: {list(operations)}. Pass {{"action": "<name>"}} for parameters.')
        try:
            target = HelpSchema.model_validate(params).action
        except ValidationError as error:
            return reply(format_validation_error(action, error, HelpSchema), error=True)
    else:
        target = action
    if target not in operations:
        return reply(f'Unavailable action: {target}. Available: {list(operations)}', error=True)
    schema = operations[target]
    if action == 'help':
        return reply(schema_to_description(schema) if schema else f'{target} takes no parameters.')
    if schema is None:
        return reply(f'{target} takes no parameters.', error=True) if params else None
    try:
        return schema.model_validate(params)
    except ValidationError as error:
        return reply(format_validation_error(action, error, schema), error=True)
