import functools
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import nullcontext, suppress
from pathlib import PurePosixPath
from typing import Any, Literal

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config, get_stream_writer
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from loguru import logger

from bioflow_ai.utils.observability.trajectories import (
    TraceContext,
    get_active_trace,
    is_trajectory_enabled,
    trace_scope,
)

ProgressStatus = Literal['running', 'completed', 'error']
ProgressTranslator = Callable[[ToolCallRequest, ProgressStatus], dict[str, Any] | None]

TASK_NAMESPACE_KEY = 'task_ns'


def _task_namespace(config: RunnableConfig) -> str | None:
    """Return the checkpoint namespace of the running task, which prefixes the namespace of graphs it invokes."""
    namespace = config.get('configurable', {}).get('checkpoint_ns')
    return namespace if isinstance(namespace, str) and namespace else None


def _with_task_namespace(payload: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
    """Attach the task namespace so consumers can nest the activities of sub-agents under this step."""
    namespace = _task_namespace(config)
    return {**payload, TASK_NAMESPACE_KEY: namespace} if namespace else payload


def _args(request: ToolCallRequest) -> Mapping[str, Any]:
    args = request.tool_call.get('args', {})
    return args if isinstance(args, Mapping) else {}


def _text_arg(args: Mapping[str, Any], name: str) -> str | None:
    value = args.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


PATCH_FILE_HEADERS = ('*** Add File: ', '*** Update File: ', '*** Delete File: ')


def patch_files(patch: str | None) -> str | None:
    """Return the deduplicated file names an ``apply_patch`` patch adds, updates, or deletes."""
    if not patch:
        return None
    names = [
        PurePosixPath(line.split(': ', 1)[1].strip()).name
        for line in patch.splitlines()
        if line.startswith(PATCH_FILE_HEADERS)
    ]
    return ', '.join(dict.fromkeys(name for name in names if name)) or None


def _web_query(args: Mapping[str, Any]) -> str | None:
    queries = args.get('search_query')
    if isinstance(queries, list) and queries and isinstance(queries[0], Mapping):
        return _text_arg(queries[0], 'q')
    return None


def _planner_details(name: str, args: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the activity details for one project-planner tool, or ``None`` when it is not displayed."""
    if name in {'list_project_samples', 'view_pdf', 'confirm_plan', 'ask_human'}:
        return {}
    if name == 'set_base_dir':
        base_path = _text_arg(args, 'base_path')
        return {'path': base_path} if base_path else {}
    if name == 'shell':
        command = _text_arg(args, 'command')
        return {'command': command} if command else {}
    if name == 'add_samples':
        names = args.get('names')
        return {'count': len(names)} if isinstance(names, list) else {}
    if name == 'add_sample_file':
        return {
            key: value
            for key, value in {'sample': _text_arg(args, 'sample_name'), 'tag': _text_arg(args, 'tag')}.items()
            if value is not None
        }
    if name == 'add_project_file':
        keyword = _text_arg(args, 'keyword')
        return {'keyword': keyword} if keyword else {}
    if name == 'apply_patch':
        files = patch_files(_text_arg(args, 'patch'))
        return {'path': files} if files else {}
    if name == 'web_run':
        query = _web_query(args)
        return {'subject': query} if query else {}
    return None


PLANNER_ACTIVITY_NAMES = {'apply_patch': 'write_file', 'shell': 'run_command'}


def project_planner_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one project-planner tool call into a ``planner_*`` frontend activity."""
    name = request.tool_call.get('name')
    details = _planner_details(name, _args(request)) if isinstance(name, str) else None
    if details is None:
        return None
    activity = PLANNER_ACTIVITY_NAMES.get(name, name)
    return {f'planner_{activity}': {'tool_call_id': request.tool_call['id'], 'status': status, **details}}


WORKFLOW_MANAGERS = {
    'tool_node_manager': 'tool_node',
    'resource_node_manager': 'resource_node',
    'utility_node_manager': 'utility_node',
    'workflow_manager': 'workflow',
    'subgraph_node_manager': 'subgraph',
    'subgraph_interface_manager': 'subgraph',
}

WORKFLOW_OPERATIONS = {
    'search': 'search',
    'search_code': 'search',
    'search_db': 'search',
    'view': 'inspect',
    'view_code': 'inspect',
    'view_marks': 'inspect',
    'view_workflow': 'inspect',
    'view_node': 'inspect',
    'read_node_memory': 'inspect',
    'read_code': 'inspect',
    'add': 'add',
    'add_processor': 'add',
    'update_processor': 'update',
    'add_exist_code': 'add',
    'add_new_code': 'create',
    'add_note': 'add',
    'create': 'create',
    'create_db': 'create',
    'copy': 'create',
    'update_args': 'update',
    'update_code': 'update',
    'update': 'update',
    'open': 'switch',
    'discard': 'update',
    'delete_node': 'delete',
    'fix_edge': 'fix',
    'patch_edges': 'fix',
    'save': 'save',
    'add_subgraph_inputs': 'add',
    'remove_subgraph_inputs': 'delete',
    'set_subgraph_outputs': 'update',
    'save_subgraph': 'save',
}

SUBJECT_KEY = 'subject'
SEARCH_RESULT_COUNT_KEY = 'result_count'
MEMORY_DESCRIPTION_KEY = 'memory_description'

NODE_CARD_TITLES: dict[str, str] = {
    'value_string': 'String Value',
    'resource_file': 'File Input',
    'resource_sample_mark_collection': 'Sample Mark Collection',
    'resource_text_file': 'Text File',
    'resource_sequence': 'Pair-end Reads Input',
    'resource_db': 'Biological Database',
    'resource_ncbi_genome': 'NCBI Genome',
    'resource_GRCh38': 'GRCh38',
    'resource_GRCm39': 'GRCm39',
    'copy2folder': 'Copy To Folder',
    'compress': 'Compress',
    'decompress': 'Decompress',
    'project_mark': 'Project Mark',
    'sample_mark': 'Sample Mark',
    'switch': 'Switch',
    'merge': 'Merge',
    'rename_file': 'Rename File',
    'select_file_in_folder': 'Select File in Folder',
    'read_file_content': 'Read File Content',
    'join_path': 'Join Path',
    'bind_param': 'Bind Parameter',
    'collect_mount_dirs': 'Collect Mount Directories',
    'optional_file': 'Optional File',
    'code_bash': 'Bash Code',
    'code_python': 'Python Code',
    'code_R': 'R Code',
    'downstream_summary': 'Downstream Summary',
    'note': 'Note',
}

CODE_TYPE_TITLES: dict[str, str] = {
    'bash': 'Bash Code',
    'python': 'Python Code',
    'r': 'R Code',
}


def _clean_str(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _node_field(node: Any, key: str) -> Any:
    if isinstance(node, Mapping):
        return node.get(key)
    return getattr(node, key, None)


def resource_card_title(resource_type: str) -> str | None:
    """Return the frontend card title for a resource node type."""
    node_type = 'value_string' if resource_type == 'value_string' else f'resource_{resource_type}'
    return NODE_CARD_TITLES.get(node_type)


def node_card_title(node: Any) -> str | None:
    """Return the frontend card title matching ``node`` (``BuildNode`` or serialized mapping)."""
    node_type = _node_field(node, 'type')
    name = _clean_str(_node_field(node, 'name'))
    raw_data = _node_field(node, 'data')
    data = raw_data if isinstance(raw_data, Mapping) else {}

    if node_type == 'tool':
        return name
    if node_type == 'resource_db':
        return _clean_str(data.get('db_name')) or NODE_CARD_TITLES['resource_db']
    if node_type == 'subgraph':
        return _clean_str(data.get('name')) or name
    if isinstance(node_type, str) and node_type in NODE_CARD_TITLES:
        return NODE_CARD_TITLES[node_type]
    return name


def _panel_node_title(state: Any, node_id: str) -> str | None:
    if not isinstance(state, Mapping):
        return None
    for item in state.get('exist_nodes') or ():
        if _node_field(item, 'id') == node_id:
            return node_card_title(item)
    return None


def _draft_name(state: Any, workflow_id: str | None) -> str | None:
    if not isinstance(state, Mapping) or not workflow_id:
        return None
    drafts = state.get('workflow_drafts')
    if not isinstance(drafts, Mapping):
        return None
    draft = drafts.get(workflow_id)
    if draft is None:
        return None
    return _clean_str(_node_field(draft, 'name'))


def _active_workflow_id(state: Any) -> str | None:
    if not isinstance(state, Mapping):
        return None
    return _clean_str(state.get('active_workflow_id'))


def _search_keywords(params: Mapping[str, Any]) -> list[str]:
    """Return the keywords of a manager search: tool-node command patterns or a free-text query."""
    patterns = params.get('patterns')
    if isinstance(patterns, list):
        return [pattern.strip() for pattern in patterns if isinstance(pattern, str) and pattern.strip()]
    query = params.get('query')
    return [query.strip()] if isinstance(query, str) and query.strip() else []


def _editor_subject(tool_name: str, action: str, params: Mapping[str, Any], state: Any) -> str | None:
    if node_id := _text_arg(params, 'node_id'):
        return _panel_node_title(state, node_id)

    if tool_name == 'tool_node_manager':
        if action == 'create':
            return _text_arg(params, 'name')
        return None
    if tool_name == 'resource_node_manager':
        if action == 'add':
            resource_type = _text_arg(params, 'resource_type')
            if not resource_type or resource_type == 'db':
                return None
            return resource_card_title(resource_type)
        if action == 'create_db':
            return _text_arg(params, 'name')
        if action == 'search_db':
            return _text_arg(params, 'query')
        return None
    if tool_name == 'utility_node_manager':
        if action == 'add_processor':
            processor_name = _text_arg(params, 'processor_name')
            return NODE_CARD_TITLES.get(processor_name) if processor_name else None
        if action == 'add_new_code':
            code_type = _text_arg(params, 'code_type')
            return CODE_TYPE_TITLES.get(code_type.lower()) if code_type else None
        if action == 'add_note':
            return NODE_CARD_TITLES['note']
        if action == 'search_code':
            return _text_arg(params, 'query')
        return None
    if tool_name == 'subgraph_node_manager':
        if action == 'create':
            return _text_arg(params, 'name')
        if action == 'search':
            return _text_arg(params, 'query')
        return None
    if tool_name == 'workflow_manager':
        if action == 'create':
            return _text_arg(params, 'name')
        if action == 'copy':
            return _text_arg(params, 'copy_name')
        if action in {'open', 'discard'}:
            return _draft_name(state, _text_arg(params, 'workflow_uid'))
        if action == 'update':
            return _text_arg(params, 'name') or _draft_name(state, _active_workflow_id(state))
        return None
    return None


def workflow_editor_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one workflow-editor manager call into a frontend activity."""
    tool_name = request.tool_call.get('name')
    if not isinstance(tool_name, str):
        return None
    manager = WORKFLOW_MANAGERS.get(tool_name)
    if manager is None:
        return None

    args = _args(request)
    action = _text_arg(args, 'action')
    if action is None or action == 'help':
        return None
    params_value = args.get('params', {})
    params = params_value if isinstance(params_value, Mapping) else {}
    subject = _editor_subject(tool_name, action, params, request.state)
    operation = WORKFLOW_OPERATIONS.get(action, 'update')
    keywords = _search_keywords(params) if operation == 'search' else []
    return {
        'workflow_manager_action': {
            'tool_call_id': request.tool_call['id'],
            'status': status,
            'manager': manager,
            'action': action,
            'operation': operation,
            **({'subject': subject} if subject else {}),
            **({'keywords': keywords} if keywords else {}),
        }
    }


def _agent_tool_details(name: str, args: Mapping[str, Any], state: Any = None) -> dict[str, Any] | None:
    """Return the activity details for one generic agent tool, or ``None`` when it is not displayed."""
    if name in {
        'ask_human',
        'write_diagnosis',
        'list_project_workflows',
        'list_project_samples',
        'plan_project',
        'edit_workflow',
        'build_downstream',
        'inspect_workflow_run',
        'submit_workflow',
        'get_execution_status',
        'yield_until_settled',
        'read_node_memory',
        'write_node_memory',
    }:
        return {}
    if name in {'run_manager', 'workflow_manager', 'subgraph_node_manager'}:
        action = _text_arg(args, 'action')
        params = args.get('params')
        if not action or action == 'help' or not isinstance(params, Mapping):
            return None
        # Frontend activities describe the operation independently of the manager that owns it.
        if name == 'run_manager':
            if action == 'shell':
                return {'tool': 'run_command', **(_agent_tool_details('shell', params, state) or {})}
            activity = 'workflow_reader'
        elif name == 'workflow_manager':
            reads = {'list': 'list', 'view_workflow': 'overview', 'view_node': 'node'}
            if action not in reads or (action != 'list' and not params.get('workflow_uid')):
                return None
            activity = 'project_workflow_reader'
            action = reads[action]
        elif action in {'load', 'save', 'cancel', 'view_interface', 'set_output'}:
            activity = 'fix_subgraph'
        else:
            return None
        if name == 'subgraph_node_manager' and action == 'load':
            node_id = _text_arg(params, 'node_id')
            subject = _panel_node_title(state, node_id) if node_id else None
        else:
            subject = _text_arg(params, 'node_id') or _text_arg(params, 'workflow_uid')
        return {'tool': activity, 'action': action, **({'subject': subject} if subject else {})}
    if name == 'shell':
        details = {'subject': _text_arg(args, 'source'), 'command': _text_arg(args, 'command')}
        return {key: value for key, value in details.items() if value is not None}
    if name == 'view_image':
        source = _text_arg(args, 'source')
        path = _text_arg(args, 'path')
        subject = f'{source}/{path}' if source and path and path != '.' else source
        return {'subject': subject} if subject else {}
    return None


TOOL_CREATION_SUBJECT_FIELDS = {
    'search_local_image': 'query',
    'search_biodb': 'query',
    'search_tools': 'query',
    'select_image': 'image_ref',
}
TOOL_CREATION_PLAIN_TOOLS = {
    'ask_human',
    'return_to_parent',
    'write_tool_report',
    'select_tool',
    'select_classification',
    'set_file_mounts',
    'set_command_detail',
    'set_tool_info',
    'search_node',
    'view_node',
    'inspect_files',
    'execute_node',
}
TOOL_CREATION_ACTIVITY_NAMES = {'shell': 'container_command', 'search_tools': 'search_tools_by_function'}


def _tool_creation_details(name: str, args: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the activity details for one tool-creation sub-agent tool, or ``None`` when it is not displayed."""
    if name in TOOL_CREATION_PLAIN_TOOLS:
        return {}
    if field := TOOL_CREATION_SUBJECT_FIELDS.get(name):
        subject = _text_arg(args, field)
        return {'subject': subject} if subject else {}
    if name == 'read_tool_doc':
        tool_id = args.get('tool_id')
        return {'subject': str(tool_id)} if isinstance(tool_id, int) else {}
    if name == 'shell':
        details = {'subject': _text_arg(args, 'image_ref'), 'command': _text_arg(args, 'command')}
        return {key: value for key, value in details.items() if value is not None}
    return None


def tool_creation_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one tool call of a tool-creation sub-agent into an ``agent_tool`` frontend activity."""
    name = request.tool_call.get('name')
    details = _tool_creation_details(name, _args(request)) if isinstance(name, str) else None
    if details is None:
        return None
    activity = TOOL_CREATION_ACTIVITY_NAMES.get(name, name)
    return {'agent_tool': {'tool_call_id': request.tool_call['id'], 'status': status, 'tool': activity, **details}}


AGENT_TOOL_ACTIVITY_NAMES = {'shell': 'run_command'}


def agent_tool_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one generic agent tool call into an ``agent_tool`` frontend activity."""
    name = request.tool_call.get('name')
    details = _agent_tool_details(name, _args(request), request.state) if isinstance(name, str) else None
    if details is None:
        return None
    activity = AGENT_TOOL_ACTIVITY_NAMES.get(name, name)
    return {'agent_tool': {'tool_call_id': request.tool_call['id'], 'status': status, 'tool': activity, **details}}


def coding_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one coding sub-agent tool call into an ``agent_tool`` frontend activity."""
    name = request.tool_call.get('name')
    args = _args(request)
    if name == 'shell':
        details = {'tool': 'container_command', 'command': _text_arg(args, 'command')}
    elif name == 'apply_patch':
        details = {'tool': 'apply_patch', 'path': patch_files(_text_arg(args, 'patch'))}
    elif name == 'view_image':
        details = {'tool': 'view_image', 'path': _text_arg(args, 'path')}
    else:
        return None
    details = {key: value for key, value in details.items() if value is not None}
    return {'agent_tool': {'tool_call_id': request.tool_call['id'], 'status': status, **details}}


SKILL_TOOLS = {'load_skill': 'skill_name', 'read_skill_resource': 'resource_path'}


def skill_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one skill tool call into an ``agent_tool`` frontend activity."""
    name = request.tool_call.get('name')
    field = SKILL_TOOLS.get(name) if isinstance(name, str) else None
    if field is None:
        return None
    subject = _text_arg(_args(request), field)
    return {
        'agent_tool': {
            'tool_call_id': request.tool_call['id'],
            'status': status,
            'tool': name,
            **({'subject': subject} if subject else {}),
        }
    }


def _result_status(result: ToolMessage | Command[Any]) -> ProgressStatus:
    """Report ``error`` when the tool result carries an error ``ToolMessage``."""
    if isinstance(result, ToolMessage):
        messages: list[Any] = [result]
    else:
        update = result.update
        messages = list(update.get('messages', [])) if isinstance(update, Mapping) else []
    failed = any(isinstance(message, ToolMessage) and message.status == 'error' for message in messages)
    return 'error' if failed else 'completed'


def _result_details(result: ToolMessage | Command[Any]) -> dict[str, Any]:
    """Collect display details a tool attached to its result message as ``artifact``."""
    if isinstance(result, ToolMessage):
        messages: list[Any] = [result]
    else:
        update = result.update
        messages = list(update.get('messages', [])) if isinstance(update, Mapping) else []
    details: dict[str, Any] = {}
    for message in messages:
        artifact = message.artifact if isinstance(message, ToolMessage) else None
        if not isinstance(artifact, Mapping):
            continue
        if isinstance(artifact.get(SEARCH_RESULT_COUNT_KEY), int):
            details[SEARCH_RESULT_COUNT_KEY] = artifact[SEARCH_RESULT_COUNT_KEY]
        if isinstance(artifact.get(MEMORY_DESCRIPTION_KEY), str):
            details[MEMORY_DESCRIPTION_KEY] = artifact[MEMORY_DESCRIPTION_KEY]
        if (subject := _clean_str(artifact.get(SUBJECT_KEY))) is not None:
            details[SUBJECT_KEY] = subject
    return details


def _emit_progress(
    request: ToolCallRequest,
    translate: ProgressTranslator,
    status: ProgressStatus,
    result: ToolMessage | Command[Any] | None = None,
) -> None:
    payload = translate(request, status)
    if payload is None:
        return
    details = _result_details(result) if result is not None else {}
    if details:
        payload = {key: {**value, **details} if isinstance(value, dict) else value for key, value in payload.items()}
    try:
        request.runtime.stream_writer(_with_task_namespace(payload, request.runtime.config))
    except Exception:
        logger.warning('Unable to publish agent progress; agent execution will continue.')


def call_with_progress(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    translate: ProgressTranslator,
) -> ToolMessage | Command[Any]:
    """Run a synchronous tool call between its running and finished activities.

    Interrupts propagate without a finished activity, so the resumed call completes the same step.
    """
    _emit_progress(request, translate, 'running')
    try:
        result = handler(request)
    except GraphBubbleUp:
        raise
    except Exception:
        _emit_progress(request, translate, 'error')
        raise
    _emit_progress(request, translate, _result_status(result), result)
    return result


async def acall_with_progress(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    translate: ProgressTranslator,
) -> ToolMessage | Command[Any]:
    """Run an asynchronous tool call between its running and finished activities."""
    _emit_progress(request, translate, 'running')
    try:
        result = await handler(request)
    except GraphBubbleUp:
        raise
    except Exception:
        _emit_progress(request, translate, 'error')
        raise
    _emit_progress(request, translate, _result_status(result), result)
    return result


class ToolProgressMiddleware(AgentMiddleware[AgentState[Any], Any]):
    """Publish running and finished frontend activities for the tool calls ``translate`` displays."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
        """Return the activity payload for one tool call, or ``None`` when it is not displayed."""
        return agent_tool_progress(request, status)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Publish activity around a synchronous tool call."""
        return call_with_progress(request, handler, self.translate)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Publish activity around an asynchronous tool call."""
        return await acall_with_progress(request, handler, self.translate)


class ProjectPlannerProgressMiddleware(ToolProgressMiddleware):
    """Publish one frontend activity for each project-planner tool call."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return project_planner_progress(request, status)


class ToolCreationProgressMiddleware(ToolProgressMiddleware):
    """Publish frontend activities for the tool calls of the tool-creation sub-agents."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return tool_creation_progress(request, status)


class CodingProgressMiddleware(ToolProgressMiddleware):
    """Publish frontend activities for the tool calls of the coding sub-agent."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return coding_progress(request, status)


class DownstreamBuilderProgressMiddleware(ToolProgressMiddleware):
    """Publish frontend activities for downstream-builder coding, CLI run, and visual inspection calls."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return coding_progress(request, status)


def bio_db_progress(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:
    """Translate one BioDB acquisition sub-agent tool call into an ``agent_tool`` frontend activity."""
    name = request.tool_call.get('name')
    if not isinstance(name, str):
        return None
    args = _args(request)
    if name == 'web_run':
        query = _web_query(args)
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': 'biodb_web_search',
                **({'subject': query} if query else {}),
            }
        }
    if name == 'search_local_image':
        subject = _text_arg(args, 'query')
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': 'search_local_image',
                **({'subject': subject} if subject else {}),
            }
        }
    if name == 'shell':
        approved = isinstance(request.state, Mapping) and bool(request.state.get('download_approved'))
        tool = 'biodb_download_command' if approved else 'container_command'
        details = {'subject': _text_arg(args, 'image_ref'), 'command': _text_arg(args, 'command')}
        cleaned = {key: value for key, value in details.items() if value is not None}
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': tool,
                **cleaned,
            }
        }
    if name in {'wait_shell', 'stop_shell'}:
        session_id = _text_arg(args, 'session_id')
        tool_name = 'biodb_wait_shell' if name == 'wait_shell' else 'biodb_stop_shell'
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': tool_name,
                **({'subject': session_id} if session_id is not None else {}),
            }
        }
    if name == 'mount_local_path':
        host_path = _text_arg(args, 'host_path')
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': 'biodb_inspect_local',
                **({'subject': host_path} if host_path is not None else {}),
            }
        }
    if name in {'request_download', 'save_biodb'}:
        tool_name = 'request_biodb_download' if name == 'request_download' else 'save_biodb'
        subject = _text_arg(args, 'name')
        return {
            'agent_tool': {
                'tool_call_id': request.tool_call['id'],
                'status': status,
                'tool': tool_name,
                **({'subject': subject} if subject else {}),
            }
        }
    return None


class BioDbProgressMiddleware(ToolProgressMiddleware):
    """Publish frontend activities for BioDB exploration, verification, and download agents."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return bio_db_progress(request, status)


class WorkflowEditorProgressMiddleware(ToolProgressMiddleware):
    """Publish frontend activities for workflow manager actions and the other workflow agent tools."""

    @staticmethod
    def translate(request: ToolCallRequest, status: ProgressStatus) -> dict[str, Any] | None:  # noqa: D102
        return agent_tool_progress(request, status) or workflow_editor_progress(request, status)


def _root_tool_generator_trace_scope(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    if get_active_trace() is not None:
        return nullcontext()
    for value in (*args, *kwargs.values()):
        ctx = getattr(value, 'context', None)
        if ctx is not None and hasattr(ctx, 'test_run_id'):
            thread_id = None
            with suppress(RuntimeError):
                thread_id = get_config().get('configurable', {}).get('thread_id')
            identity = str(ctx.test_run_id or thread_id or f'user-{ctx.user_id}')
            return trace_scope(
                TraceContext(
                    root_agent='tool_generator',
                    root_identity=identity,
                    trace_id=f'tool_generator:{identity}',
                    parent_span_id='root',
                    enabled=is_trajectory_enabled() and bool(getattr(ctx, 'save_message', True)),
                )
            )
    return nullcontext()


def tool_generator_step[**P, R](
    step: str,
) -> Callable[[Callable[P, Coroutine[Any, Any, R]]], Callable[P, Coroutine[Any, Any, R]]]:
    """Publish a ``tool_generator_step`` activity around one asynchronous tool-generator graph node."""

    def decorate(node: Callable[P, Coroutine[Any, Any, R]]) -> Callable[P, Coroutine[Any, Any, R]]:
        @functools.wraps(node)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            call_id = f'tool-generator:{step}:{uuid.uuid4().hex}'

            def emit(status: ProgressStatus) -> None:
                try:
                    get_stream_writer()(
                        _with_task_namespace(
                            {'tool_generator_step': {'tool_call_id': call_id, 'status': status, 'step': step}},
                            get_config(),
                        )
                    )
                except Exception:
                    logger.warning('Unable to publish tool-generator progress; agent execution will continue.')

            emit('running')
            try:
                with _root_tool_generator_trace_scope(args, kwargs):
                    result = await node(*args, **kwargs)
            except GraphBubbleUp:
                raise
            except Exception:
                emit('error')
                raise
            emit('completed')
            return result

        return wrapper

    return decorate
