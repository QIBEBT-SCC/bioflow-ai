from typing import Annotated, Any, Literal, NotRequired, Optional

from langchain.agents import AgentState
from langchain.agents.middleware.types import AgentMiddleware, OmitFromInput
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from loguru import logger
from pydantic import BaseModel, Field


class Todo(BaseModel):
    """A single todo item with content and status."""

    index: Optional[int] = None
    content: str = Field(description='The content/description of the todo item, e.g. "Check samtools view command".')
    status: Literal['pending', 'in_progress', 'completed'] = Field(description='The current status of the todo item.')


class TodoState(AgentState):
    todos: Annotated[NotRequired[list[Todo]], OmitFromInput]


def _write_todo_progress(
    runtime: ToolRuntime[Any, TodoState],
    todos: list[Todo],
    action: str,
) -> None:
    completed = sum(todo.status == 'completed' for todo in todos)
    current = next((todo for todo in todos if todo.status == 'in_progress'), None)
    current = current or next((todo for todo in todos if todo.status == 'pending'), None)
    runtime.stream_writer(
        {
            'todo': {
                'action': action,
                'completed': completed,
                'total': len(todos),
                'current': current.content if current else None,
                'current_index': current.index if current else None,
                'current_status': current.status if current else 'completed',
                'items': [todo.model_dump(mode='json') for todo in todos],
            }
        }
    )


@tool(parse_docstring=True)
def add_todos(tasks: list[str], before: Optional[int], runtime: ToolRuntime[Any, TodoState]) -> Command:
    """Add new tasks to the todo list or insert tasks before an existing task.

    Args:
        tasks: A list of task description strings.
        before: Optional index of the task before which to insert new tasks. If None, tasks are appended to the end.
    """
    current_todos = runtime.state.get('todos', [])

    # If no 'before' parameter, append to the end (original behavior)
    if before is None:
        next_index = (current_todos[-1].index + 1) if current_todos and current_todos[-1].index is not None else 0
        new_todos = []
        for i, task in enumerate(tasks):
            new_todos.append(Todo(index=next_index + i, content=task, status='pending'))

        updated_todos = current_todos + new_todos
        message = f'Added {len(tasks)} tasks to todo list.'
    else:
        # Find the position of the task with the specified index
        insert_position = None
        for i, todo in enumerate(current_todos):
            if todo.index == before:
                insert_position = i
                break

        if insert_position is None:
            return Command(
                update={
                    'messages': [
                        ToolMessage(f'Error: Todo with index {before} not found.', tool_call_id=runtime.tool_call_id)
                    ]
                }
            )

        # Create new todos, they will take indices starting from 'before'
        new_todos = []
        for i, task in enumerate(tasks):
            new_todos.append(Todo(index=before + i, content=task, status='pending'))

        # Insert new todos and copy existing ones to avoid mutating objects in the current state.
        updated_todos = [
            todo.model_copy() for todo in current_todos[:insert_position] + new_todos + current_todos[insert_position:]
        ]

        # Keep indices aligned with their positions after insertion.
        for index, todo in enumerate(updated_todos):
            todo.index = index

        message = f'Inserted {len(tasks)} tasks before task {before}.'

    _write_todo_progress(runtime, updated_todos, 'added')

    return Command(
        update={
            'todos': updated_todos,
            'messages': [
                ToolMessage(message, tool_call_id=runtime.tool_call_id),
            ],
        }
    )


@tool('update_todo', parse_docstring=True)
def update_todo_state(
    index: int,
    status: Literal['pending', 'in_progress', 'completed'],
    runtime: ToolRuntime[Any, TodoState],
) -> Command:
    """Update the status of a specific todo item.

    Args:
        index: The index of the task to update.
        status: The new status ('pending', 'in_progress', or 'completed').
    """
    current_todos = runtime.state.get('todos', [])

    # Find todo by index
    target_todo = next((t for t in current_todos if t.index == index), None)
    if not target_todo:
        return Command(
            update={
                'messages': [
                    ToolMessage(f'Error: Todo with index {index} not found.', tool_call_id=runtime.tool_call_id)
                ]
            }
        )

    updated_todos = [
        todo.model_copy(update={'status': status}) if todo.index == index else todo for todo in current_todos
    ]

    if status == 'completed':
        logger.debug(f'TODO complete: {target_todo.content}')
        remaining_count = sum(t.status in {'pending', 'in_progress'} for t in updated_todos)
        msg_content = (
            f'Task {index}({target_todo.content}) marked as completed. All tasks have been completed.'
            if remaining_count == 0
            else f'Task {index}({target_todo.content}) marked as completed. {remaining_count} todos remaining.'
        )
    else:
        msg_content = f'Task {index}({target_todo.content}) status updated to {status}.'

    _write_todo_progress(runtime, updated_todos, 'status_changed')
    return Command(
        update={
            'todos': updated_todos,
            'messages': [ToolMessage(msg_content, tool_call_id=runtime.tool_call_id)],
        }
    )


class TodoMiddleware(AgentMiddleware[AgentState[Any], Any]):
    state_schema = TodoState
    tools = [add_todos, update_todo_state]  # noqa: RUF012
