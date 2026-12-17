from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, cast

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import ModelCallResult

if TYPE_CHECKING:
    from bioflow_ai.llm.middleware.todo import Todo
    from bioflow_ai.schemas.tool_config import ImageConfig

_MAX_SHELL_CMD_LEN = 40


class StatusBarMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Append the current status to the last message sent to the model.

    A complete status bar looks like this, wrapped here for readability:

        [image: docker.io/library/python:3.13; todo: <todo index=1>Review inputs</todo>;
        base_path: "/workspace"; default: /work; active: <workflow id="wf1" scope="sample_level">QC</workflow>;
        running_shells: ab12cd34: "aria2c -x 8 https://example.org/db.tar..."; lang: en]

    The first unfinished item uses ``todo`` when in progress or ``next_todo`` when pending.
    Fields without a value are omitted.
    """

    @staticmethod
    def _add_status_to_request(request: ModelRequest) -> ModelRequest:
        """添加状态信息到请求的最后一条消息中."""
        status = []
        state = cast('dict[str, Any]', request.state)

        if state.get('image'):
            image_info: ImageConfig = state['image']
            status.append(f'image: {image_info.get_image()}')

        if state.get('todos'):
            for todo in state['todos']:
                todo: Todo
                if todo.status == 'in_progress':
                    status.append(f'todo: <todo index={todo.index}>{todo.content}</todo>')
                    break
                if todo.status == 'pending':
                    status.append(f'next_todo: <todo index={todo.index}>{todo.content}</todo>')
                    break

        if state.get('base_path'):
            base_path: str = state['base_path']
            status.append(f'base_path: "{base_path}"')

        if default_dir := state.get('default_dir'):
            status.append(f'default: {default_dir}')

        if state.get('active_workflow_id'):
            active_workflow_id: str = state['active_workflow_id']
            workflow_drafts = state.get('workflow_drafts', {})
            active_draft = workflow_drafts.get(active_workflow_id)
            workflow_name = (
                active_draft.get('name', active_workflow_id)
                if isinstance(active_draft, dict)
                else getattr(active_draft, 'name', active_workflow_id)
            )
            workflow_scope = (
                active_draft.get('execution_scope', 'sample_level')
                if isinstance(active_draft, dict)
                else getattr(active_draft, 'execution_scope', 'sample_level')
            )
            status.append(
                f'active: <workflow id="{active_workflow_id}" scope="{workflow_scope}">{workflow_name}</workflow>'
            )

        if isinstance(shell_sessions := state.get('shell_sessions'), dict) and shell_sessions:
            entries = []
            for sid, info in shell_sessions.items():
                cmd = ' '.join(str(info.get('command', '') if isinstance(info, dict) else '').split())
                short_cmd = f'{cmd[: _MAX_SHELL_CMD_LEN - 3]}...' if len(cmd) > _MAX_SHELL_CMD_LEN else cmd
                entries.append(f'{sid}: "{short_cmd}"')
            status.append(f'running_shells: {", ".join(entries)}')

        if language := getattr(request.runtime.context, 'language', None):
            status.append(f'lang: {language}')

        if status and request.messages:
            last_message = request.messages[-1]
            suffix = f'\n[{"; ".join(status)}]'
            new_content = (
                last_message.content + suffix
                if isinstance(last_message.content, str)
                else [*last_message.content, {'type': 'text', 'text': suffix}]
            )
            new_last_message = last_message.model_copy(update={'content': new_content}, deep=True)

            new_messages = [*request.messages[:-1], new_last_message]
            request = request.override(messages=new_messages)

        return request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Add status-bar context before a sync model call."""
        request = self._add_status_to_request(request)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Add status-bar context before an async model call."""
        request = self._add_status_to_request(request)
        return await handler(request)
