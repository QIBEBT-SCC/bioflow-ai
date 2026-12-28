from collections.abc import Sequence
from typing import Any

from bioflow_ai.downstream_runtime.fingerprint import compute_workspace_revision
from bioflow_ai.models.agent import AgentRun
from bioflow_ai.schemas.agent import AgentName
from bioflow_ai.utils.jsonable import to_json_object
from bioflow_ai.utils.llm.artifacts import trailing_tool_artifacts

PROJECT_PLANNER_PROGRESS_KEYS = (
    'planner_list_project_samples',
    'planner_set_base_dir',
    'planner_run_command',
    'planner_add_samples',
    'planner_add_sample_file',
    'planner_add_project_file',
    'planner_ask_human',
    'planner_write_file',
    'planner_web_run',
    'planner_view_pdf',
    'planner_confirm_plan',
)

WORKFLOW_MANAGER_ACTION_KEY = 'workflow_manager_action'
TOOL_ACTIVITY_KEYS = (WORKFLOW_MANAGER_ACTION_KEY, 'agent_tool', 'tool_generator_step')
MODEL_USAGE_KEY = 'model_usage'
TASK_NAMESPACE_KEY = 'task_ns'
NAMESPACE_SEPARATOR = '|'


class ProgressScopes:
    """Attribute stream values to the displayed step whose task invoked the emitting sub-agent.

    Step activities carry the checkpoint namespace of their task. A graph invoked inside that task streams with the
    same namespace split on ``|``, so its values nest under the step. Values outside every step belong to the main
    agent, whatever the depth of the graph that runs it.
    """

    def __init__(self) -> None:
        self._steps: dict[str, tuple[str, int]] = {}

    def scope(self, namespace: Sequence[str]) -> dict[str, Any]:
        """Return the nesting depth and parent step id of a value streamed from ``namespace``."""
        for end in range(len(namespace), 0, -1):
            step = self._steps.get(NAMESPACE_SEPARATOR.join(namespace[:end]))
            if step is not None:
                parent_id, depth = step
                return {'depth': depth + 1, 'parent_id': parent_id}
        return {'depth': 0, 'parent_id': None}

    def progress(self, payload: object, namespace: Sequence[str]) -> dict[str, Any]:
        """Normalize one progress value with its scope, registering the step it opens for sub-agents."""
        task_namespace = payload.get(TASK_NAMESPACE_KEY) if isinstance(payload, dict) else None
        if isinstance(payload, dict) and TASK_NAMESPACE_KEY in payload:
            payload = {key: value for key, value in payload.items() if key != TASK_NAMESPACE_KEY}
        event = event_payload(payload)
        scope = self.scope(namespace)
        step_id = event.get('tool_call_id')
        if isinstance(task_namespace, str) and isinstance(step_id, str):
            self._steps[task_namespace] = (step_id, scope['depth'])
        return {**event, 'scope': scope}

    def usage(self, payload: object, namespace: Sequence[str]) -> dict[str, Any] | None:
        """Return the model-call usage of a stream value with its scope, if it carries any."""
        usage = usage_payload(payload)
        return None if usage is None else {**usage, 'scope': self.scope(namespace)}


def usage_payload(payload: object) -> dict[str, Any] | None:
    """Return the model-call usage carried by a custom stream value, if any."""
    if not isinstance(payload, dict):
        return None
    usage = payload.get(MODEL_USAGE_KEY)
    return to_json_object(usage) if isinstance(usage, dict) else None


def event_payload(payload: object) -> dict[str, Any]:
    """Normalize LangGraph custom stream values into stable UI activities."""
    converted = to_json_object(payload)
    if isinstance(payload, str):
        return {'kind': 'info', 'message': payload}

    planner_progress_key = next((key for key in PROJECT_PLANNER_PROGRESS_KEYS if key in converted), None)
    if planner_progress_key is not None:
        planner_progress = converted[planner_progress_key]
        if isinstance(planner_progress, dict):
            return {'kind': planner_progress_key, **planner_progress}

    tool_activity_key = next((key for key in TOOL_ACTIVITY_KEYS if key in converted), None)
    if tool_activity_key is not None:
        tool_activity = converted[tool_activity_key]
        if isinstance(tool_activity, dict):
            return {'kind': tool_activity_key, **tool_activity}

    error = converted.get('error')
    if isinstance(error, str):
        return {'kind': 'error', 'status': 'error', 'message': error}

    info = converted.get('info')
    if isinstance(info, str):
        return {'kind': 'info', 'message': info}

    todo = converted.get('todo')
    if isinstance(todo, dict):
        return {'kind': 'todo', **todo}

    if 'validate_node' in converted:
        return {
            'kind': 'validation',
            'message': 'Validating the generated tool',
            'detail': converted['validate_node'],
        }

    message = converted.get('message')
    if isinstance(message, str):
        return {'kind': 'info', 'message': message}

    key = next(iter(converted), 'activity')
    return {
        'kind': 'activity',
        'message': key.replace('_', ' ').strip().capitalize(),
        'detail': converted,
    }


def planner_changes(project_id: int | None) -> list[dict[str, Any]]:
    """Refresh planner outputs after either a standalone or a delegated planning turn."""
    return [
        {'resource': resource, 'project_id': project_id}
        for resource in ('sample', 'project_file_mapping', 'project_documents')
    ]


def result_payload(
    run: AgentRun,
    values: dict[str, Any],
    context: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract UI artifacts and resource invalidations from a completed run."""
    result: dict[str, Any] = {}
    changes: list[dict[str, Any]] = []
    if run.agent_name == AgentName.WORKFLOW_EDITOR.value:
        return editor_result(run.project_id, values, context)
    if run.agent_name == AgentName.AUTO_EXECUTOR:
        result['execution_uid'] = context.execution_uid
        for artifact in trailing_tool_artifacts(values.get('messages', ())):
            if 'execution_status' in artifact:
                result.update(execution_status=artifact['execution_status'], batch_uid=artifact['batch_uid'])
    elif run.agent_name == AgentName.TOOL_GENERATOR.value:
        if tool_uid := values.get('tool_uid'):
            uid = str(tool_uid)
            artifact = {
                'type': 'tool',
                'uid': uid,
                'name': values.get('name'),
                'description': values.get('description'),
            }
            result.update(tool_uid=uid, name=values.get('name'), artifacts=[artifact])
            changes.append({'resource': 'tool', 'uid': uid})
    elif run.agent_name == AgentName.PROJECT_PLANNER.value:
        changes.extend(planner_changes(run.project_id))
    elif run.agent_name == AgentName.WORKFLOW_ASSISTANT.value:
        source_run_uid = getattr(context, 'source_run_uid', None) or values.get('source_run_uid')
        workflow_uid = (
            context.workflow_uid
            if context is not None and hasattr(context, 'workflow_uid')
            else values.get('workflow_uid')
        )
        result.update(
            diagnosis_path=values.get('diagnosis_path'),
            source_run_uid=source_run_uid,
            workflow_uid=workflow_uid,
        )
    elif run.agent_name == AgentName.DOWNSTREAM_BUILDER.value:
        ds_wf_uid = getattr(context, 'downstream_workflow_uid', None)
        ds_run_uid = getattr(context, 'downstream_run_uid', None)
        workspace_path = getattr(context, 'workspace_path', None)
        revision = compute_workspace_revision(workspace_path) if workspace_path is not None else None
        result.update(
            downstream_workflow_uid=ds_wf_uid,
            downstream_run_uid=ds_run_uid,
            revision=revision,
        )
        if ds_wf_uid:
            changes.append({'resource': 'downstream_workflow', 'uid': str(ds_wf_uid), 'project_id': run.project_id})
    return result, changes


def editor_result(
    project_id: int | None, values: dict[str, Any], context: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract the same changes for a standalone or delegated edit."""
    result: dict[str, Any] = {}
    changes: list[dict[str, Any]] = []
    workflow_uids = [str(value) for value in values.get('workflow_uids') or []]
    edited = values.get('changed_workflow_uids') or []
    result.update(
        changed_workflow_uids=edited,
        workflow_changed=bool(edited or workflow_uids),
        source_run_uid=getattr(context, 'source_run_uid', None),
        workflow_uid=getattr(context, 'workflow_uid', None),
        update_path=values.get('update_path'),
    )
    changes.extend({'resource': 'workflow', 'uid': uid, 'project_id': project_id} for uid in edited)
    subgraph_uids = [str(value) for value in values.get('new_subgraphs') or []]
    tool_uids = [str(value) for value in values.get('new_tools') or []]
    database_ids = [int(value) for value in values.get('new_dbs') or []]
    result.update(
        workflow_uids=workflow_uids,
        subgraph_uids=subgraph_uids,
        tool_uids=tool_uids,
        database_ids=database_ids,
    )
    changes.extend({'resource': 'workflow', 'uid': uid, 'project_id': project_id} for uid in workflow_uids)
    changes.extend({'resource': 'subgraph', 'uid': uid} for uid in subgraph_uids)
    changes.extend({'resource': 'tool', 'uid': uid} for uid in tool_uids)
    changes.extend({'resource': 'database', 'id': value} for value in database_ids)
    return result, changes
