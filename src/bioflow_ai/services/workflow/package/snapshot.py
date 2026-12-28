"""Create detached, deterministic workflow graphs with portable dependencies."""

import re
from hashlib import sha256
from uuid import UUID

import orjson
from pydantic import TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from bioflow_ai.crud import project as project_crud
from bioflow_ai.crud import project_workflow as workflow_crud
from bioflow_ai.models.resource import BioDb
from bioflow_ai.models.tools import PREBUILT_TAG_NAME, ToolDefine
from bioflow_ai.schemas.tools import ToolNodePublic
from bioflow_ai.schemas.workflow_nodes import DbResourceSchema
from bioflow_ai.schemas.workflow_package import (
    DatabaseRequirement,
    ExportRequest,
    ExportSelection,
    PackageProject,
    PackageResources,
    PackageTools,
    PackageWorkflow,
    ProjectSnapshot,
    StaticImage,
    StaticTool,
    ToolPorts,
    ToolReference,
)
from bioflow_ai.services.workflow import runs
from bioflow_ai.services.workflow.package.dependencies import (
    GENOMES,
    check_file_reference,
    input_requirements,
    nodes,
    order_workflows,
    producers,
)
from bioflow_ai.services.workflow.validation.registry import NODE_SPECS

_STRINGS = TypeAdapter(list[str])
CODE_SUFFIX = {'code_python': 'py', 'code_R': 'R', 'code_bash': 'sh'}
_SUBGRAPH_FIELDS = {'workflow', 'name', 'description', 'execution_scope', 'foreach', 'item_port_id', 'pattern'}
_FIELDS = {
    'tool': {'tool_uid', 'modifiable_params'},
    'subgraph': _SUBGRAPH_FIELDS,
    'foreach': _SUBGRAPH_FIELDS,
    'note': {'content', 'anchor_node_id', 'color', 'width', 'height'},
    'image_preview': set(),
    'resource_db': {'resource_ref', 'db_id'},
    **{kind: {'required_index'} for kind in GENOMES},
    **{kind: {'name', 'description', 'dependencies', 'code', 'code_ref'} for kind in CODE_SUFFIX},
}
_SECRET = re.compile(
    r"""(?ix)
    (?:password|passwd|secret|api[_-]?key|access[_-]?key|token|authorization)["']?\s*[:=]\s*\S+
    |--(?:password|secret|api[_-]?key|access[_-]?key|token)\s+\S+
    |bearer\s+\S+|://[^/\s]+:[^/\s]+@|-----BEGIN\s+(?:\w+\s+)?PRIVATE\s+KEY
    |\b(?:sk-[\w-]{16,}|gh[pousr]_[\w]{20,}|AKIA[A-Z0-9]{16})\b
    |file://|(?:^|[\s"'=])(?:~[/\\]|[a-z]:[/\\]|/(?:home|Users|root)/)
    """
)


def check_content(value: object) -> None:
    """Scan retained fields, including code, without rejecting container mount paths."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower() in {'password', 'secret', 'api_key', 'access_key', 'token', 'authorization'} and child:
                msg = 'Remove credential fields from workflow package content.'
                raise ValueError(msg)
            check_content(child)
    elif isinstance(value, list):
        for child in value:
            check_content(child)
    elif isinstance(value, str) and _SECRET.search(value):
        msg = 'Remove credentials or local user paths from workflow package content.'
        raise ValueError(msg)


def normalize_graph(graph: dict) -> None:
    """Keep only public node arguments and embedded graph structure."""
    for kind, data in nodes(graph):
        if kind in _FIELDS:
            allowed = _FIELDS[kind]
            for key in data.keys() - allowed:
                del data[key]
        elif kind != 'resource_frozen_path' and (spec := NODE_SPECS.get(kind)) and spec.args:
            parsed = spec.args.model_validate(data)
            data.clear()
            data.update(parsed.model_dump(mode='json'))
        else:
            msg = f'Node type {kind} is not portable.'
            raise ValueError(msg)
        if kind in {'resource_file', 'resource_sequence'}:
            for ref in data.values():
                check_file_reference(ref)
        elif kind == 'tool':
            data['tool_uid'] = str(UUID(str(data.get('tool_uid'))))
        elif kind in GENOMES and 'required_index' in data:
            data['required_index'] = _STRINGS.validate_python(data['required_index'])
        elif kind in CODE_SUFFIX and 'dependencies' in data:
            data['dependencies'] = _STRINGS.validate_python(data['dependencies'])


def _select(session: Session, project_id: int, options: ExportSelection) -> list[PackageWorkflow]:
    rows = workflow_crud.list_for_project(session, project_id)
    revisions = {row.uid: row.revision for row in rows}
    if any(revisions.get(item.uid) != item.revision for item in options.workflows):
        msg = 'A selected workflow has changed or was removed. Inspect again.'
        raise runs.WorkflowRunConflictError(msg)
    selected = (
        {item.uid for item in options.workflows}
        if options.selection == 'selected'
        else {row.uid for row in rows if row.enabled}
    )
    if not selected:
        msg = 'Select at least one workflow to export.'
        raise ValueError(msg)
    graphs = [
        PackageWorkflow(
            uid=row.uid,
            revision=row.revision,
            name=row.name,
            description=row.description,
            execution_scope=row.execution_scope,
            workflow=row.workflow.model_dump(mode='json'),
        )
        for row in rows
    ]
    ordered = order_workflows(graphs, selected, include_upstream=options.include_upstream)
    if any(len(owners) > 1 for owners in producers(ordered).values()):
        msg = 'Duplicate Mark producers in export selection.'
        raise ValueError(msg)
    return ordered


def _tools(session: Session, uids: set[UUID]) -> tuple[PackageTools, list[StaticTool], list[StaticImage]]:
    tools = PackageTools(prebuilt_tools=[], custom_tools=[], tool_ports={})
    prebuilt = []
    images = {}
    query = (
        select(ToolDefine)
        .where(ToolDefine.uid.in_(uids))
        .options(selectinload(ToolDefine.tags), selectinload(ToolDefine.image))
        .order_by(ToolDefine.uid)
    )
    for tool in session.scalars(query):
        tools.tool_ports[tool.uid] = ToolPorts.model_validate(ToolNodePublic.model_validate(tool))
        if any(tag.name == PREBUILT_TAG_NAME for tag in tool.tags):
            prebuilt.append(StaticTool.model_validate(tool))
            tools.prebuilt_tools.append(ToolReference.model_validate(tool))
        else:
            tools.custom_tools.append(StaticTool.model_validate(tool))
        images[tool.image_uid] = StaticImage.model_validate(tool.image)
    if missing := uids - tools.tool_ports.keys():
        msg = f'Unknown tool UIDs: {sorted(map(str, missing))}'
        raise ValueError(msg)
    return tools, prebuilt, list(images.values())


def build_snapshot(session: Session, project_id: int, options: ExportSelection) -> ProjectSnapshot:
    """Extract a self-contained definition bundle without data, run state or local IDs."""
    project = PackageProject.model_validate(project_crud.get_by_id(session, project_id))
    workflows = _select(session, project_id, options)
    uids = set()
    code = {}
    databases = {}
    for row in workflows:
        normalize_graph(row.workflow)
        for kind, data in nodes(row.workflow):
            if kind == 'tool':
                uids.add(UUID(data['tool_uid']))
            elif kind in CODE_SUFFIX:
                ref = f'code/{len(code) + 1:04d}.{CODE_SUFFIX[kind]}'
                if not isinstance(data.get('code'), str):
                    msg = f'Missing {kind} source.'
                    raise ValueError(msg)
                code[ref] = data.pop('code')
                data['code_ref'] = ref
            elif kind == 'resource_db':
                db_id = DbResourceSchema.model_validate(data).db_id
                del data['db_id']
                if db_id not in databases:
                    db = session.get(BioDb, db_id)
                    if db is None:
                        msg = f'Database {db_id} is unavailable.'
                        raise ValueError(msg)
                    databases[db_id] = DatabaseRequirement(
                        resource_ref=f'db-{len(databases) + 1}', name=db.name, description=db.description
                    )
                data['resource_ref'] = databases[db_id].resource_ref
    tools, prebuilt, images = _tools(session, uids)
    snapshot = ProjectSnapshot(
        project=project,
        workflows=workflows,
        tools=tools,
        prebuilt_definitions=prebuilt,
        images=images,
        code=code,
        resources=PackageResources(
            databases=list(databases.values()), input_requirements=input_requirements(workflows)
        ),
    )
    check_content(snapshot.model_dump(mode='json'))
    return snapshot


def review_hash(snapshot: ProjectSnapshot) -> str:
    """Bind review to the exact graph revisions, definitions, inputs and code."""
    return sha256(orjson.dumps(snapshot.model_dump(mode='json'), option=orjson.OPT_SORT_KEYS)).hexdigest()


def reviewed_snapshot(session: Session, project_id: int, options: ExportRequest) -> ProjectSnapshot:
    """Bind both downloads to the same graph and all executable definitions."""
    snapshot = build_snapshot(session, project_id, options)
    if review_hash(snapshot) != options.review_hash:
        msg = 'Export selection or dependencies changed. Inspect again.'
        raise runs.WorkflowRunConflictError(msg)
    return snapshot
