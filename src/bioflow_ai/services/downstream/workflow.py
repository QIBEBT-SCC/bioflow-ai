"""Application service layer for downstream workflows, optimistic locking, and artifact access."""

import shutil
import tomllib
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

import bioflow_ai.crud.downstream as downstream_crud
from bioflow_ai.downstream_runtime.fingerprint import (
    atomic_write_text,
    compute_env_hash,
    compute_graph_fingerprints,
    compute_node_freshness,
    compute_workspace_revision,
    load_cache_index,
    resolve_node_output_target,
)
from bioflow_ai.downstream_runtime.graph_io import (
    dump_graph_toml,
    load_graph,
    parse_pyproject_dependencies,
    patch_graph_toml_node,
    resolve_within_outputs,
    validate_node_id,
)
from bioflow_ai.downstream_runtime.models import (
    ENTRY_NODE_TYPES,
    FUNCTION_NODE_TYPES,
    EdgeSpec,
    FreshnessStatus,
    GraphSpec,
    NodeSpec,
    SignatureResult,
)
from bioflow_ai.downstream_runtime.signature import entry_node_signature, parse_node_signature
from bioflow_ai.downstream_runtime.validation import validate_workspace
from bioflow_ai.models.downstream import DownstreamRun, DownstreamWorkflow
from bioflow_ai.schemas.downstream import (
    ACTIVE_DOWNSTREAM_RUN_STATUSES,
    DownstreamDiagnosticPublic,
    DownstreamEdgePayload,
    DownstreamEnvSyncResponse,
    DownstreamExecuteRequest,
    DownstreamHandlePublic,
    DownstreamLayoutPatch,
    DownstreamNodeLogResponse,
    DownstreamNodePatch,
    DownstreamNodePatchResponse,
    DownstreamNodePosition,
    DownstreamNodePublic,
    DownstreamNodeRunPublic,
    DownstreamParamPublic,
    DownstreamRunDetail,
    DownstreamRunPublic,
    DownstreamRunStatus,
    DownstreamTableProfileRequest,
    DownstreamTableQueryRequest,
    DownstreamTriggerMode,
    DownstreamWorkflowCreate,
    DownstreamWorkflowDetail,
    DownstreamWorkflowReplace,
    DownstreamWorkflowSummary,
    ParseSignatureResponse,
)
from bioflow_ai.schemas.workflow_run import OutputFileNode
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.downstream.events import is_workflow_locked, publish_workspace_changed, workflow_mutex
from bioflow_ai.services.downstream.workspace import (
    build_available_input_map,
    downstream_workspace_dir,
    init_downstream_workspace,
    resolve_host_entry_paths,
    sync_downstream_env,
)
from bioflow_ai.services.file_preview.browser import build_file_tree
from bioflow_ai.services.file_preview.table import TablePreviewError, profile_column, query_table, table_metadata
from bioflow_ai.utils.file.log_reader import read_log_delta, read_log_tail
from bioflow_ai.utils.system import random_uid, utc_now


class DownstreamServiceError(ValueError):
    """Base application error for downstream workflow operations."""

    status_code: int = 400


class DownstreamNotFoundError(DownstreamServiceError):
    """Raised when a downstream workflow, run, node, or artifact does not exist."""

    status_code = 404


class DownstreamConflictError(DownstreamServiceError):
    """Raised on ``If-Match`` revision mismatch or concurrent execution conflict."""

    status_code = 409


class DownstreamPreconditionError(DownstreamServiceError):
    """Raised when a required ``If-Match`` header is missing."""

    status_code = 428


class DownstreamValidationError(DownstreamServiceError):
    """Raised when graph, signature, or path input is invalid."""

    status_code = 422


class DownstreamEnvSyncError(DownstreamServiceError):
    """Raised when ``uv sync`` fails during creation or explicit sync."""

    status_code = 500


def _normalize_etag(if_match: str | None) -> str:
    if if_match is None or not if_match.strip():
        msg = 'Missing required `If-Match` header.'
        raise DownstreamPreconditionError(msg)
    token = if_match.strip()
    if token.startswith('W/'):
        token = token[2:].strip()
    if len(token) >= 2 and token.startswith('"') and token.endswith('"'):  # noqa: PLR2004
        token = token[1:-1]
    if not token:
        msg = 'Empty `If-Match` header.'
        raise DownstreamPreconditionError(msg)
    return token


def _require_revision_match(workspace: Path, if_match: str | None) -> str:
    expected = _normalize_etag(if_match)
    current = compute_workspace_revision(workspace)
    if expected not in {'*', current}:
        msg = f'Workspace revision conflict: expected `{expected}`, current is `{current}`.'
        raise DownstreamConflictError(msg)
    return current


def _require_workflow(session: Session, project_id: int, wf_uid: uuid.UUID) -> DownstreamWorkflow:
    workflow = downstream_crud.get_project_workflow(session, project_id, wf_uid)
    if workflow is None:
        msg = f'Downstream workflow {wf_uid} not found.'
        raise DownstreamNotFoundError(msg)
    return workflow


def ensure_workflow_exists(session: Session, project_id: int, wf_uid: uuid.UUID) -> DownstreamWorkflow:
    """Verify a downstream workflow exists in DB without parsing workspace files."""
    return _require_workflow(session, project_id, wf_uid)


def _to_diag_public(diag: Any) -> DownstreamDiagnosticPublic:
    return DownstreamDiagnosticPublic(
        level=diag.level,
        code=diag.code,
        message=diag.message,
        node_id=diag.node_id,
        line=diag.line,
        column=diag.column,
    )


def parse_signature_stateless(node_type: str, code: str) -> ParseSignatureResponse:
    """Statelessly parse node source code via AST."""
    sig = parse_node_signature(node_type, code)
    return ParseSignatureResponse(
        input_handles=[
            DownstreamHandlePublic(name=h.name, kind=h.kind, required=h.required) for h in sig.input_handles
        ],
        output_handles=[
            DownstreamHandlePublic(name=h.name, kind=h.kind, required=h.required) for h in sig.output_handles
        ],
        params=[
            DownstreamParamPublic(
                name=p.name,
                kind=p.kind,
                required=p.required,
                default=p.default,
                options=list(p.options),
            )
            for p in sig.params
        ],
        has_output_dir=sig.has_output_dir,
        return_kind=sig.return_kind,
        diagnostics=[_to_diag_public(d) for d in sig.diagnostics],
        is_valid=sig.is_valid,
    )


def create_workflow(
    session: Session,
    project_id: int,
    owner_id: int,
    data: DownstreamWorkflowCreate,
) -> DownstreamWorkflowDetail:
    """Create a downstream workflow DB record and initialize its ``uv`` workspace."""
    wf_uid = random_uid()
    workspace = downstream_workspace_dir(project_id, wf_uid)
    try:
        init_downstream_workspace(workspace, sync_env=data.init_env)
    except Exception as error:
        shutil.rmtree(workspace, ignore_errors=True)
        raise DownstreamEnvSyncError(str(error)) from error

    workflow = DownstreamWorkflow(
        uid=wf_uid,
        project_id=project_id,
        owner_id=owner_id,
        name=data.name,
        description=data.description,
        workspace_dir=str(workspace),
        ui_layout={},
    )
    try:
        with committing(session):
            downstream_crud.insert_workflow(session, workflow)
    except Exception:
        shutil.rmtree(workspace, ignore_errors=True)
        raise

    return get_workflow_detail(session, project_id, wf_uid)


def list_workflows(session: Session, project_id: int) -> list[DownstreamWorkflowSummary]:
    """List downstream workflow summary cards for a project."""
    items: list[DownstreamWorkflowSummary] = []
    for wf in downstream_crud.list_project_workflows(session, project_id):
        workspace = Path(wf.workspace_dir)
        graph, _ = load_graph(workspace)
        node_count = len(graph.nodes) if graph is not None else 0
        latest_run = downstream_crud.get_run(session, wf.latest_run_uid) if wf.latest_run_uid else None
        outputs_dir = workspace / 'outputs'
        outputs_preview: list[str] = []
        if outputs_dir.is_dir():
            outputs_preview = sorted(
                path.relative_to(workspace).as_posix() for path in outputs_dir.rglob('*') if path.is_file()
            )[:6]
        items.append(
            DownstreamWorkflowSummary(
                uid=wf.uid,
                project_id=wf.project_id,
                owner_id=wf.owner_id,
                name=wf.name,
                description=wf.description,
                node_count=node_count,
                latest_run=DownstreamRunPublic.model_validate(latest_run) if latest_run is not None else None,
                outputs_preview=outputs_preview,
                create_time=wf.create_time,
                update_time=wf.update_time,
            )
        )
    return items


def _build_node_public(
    workspace: Path,
    node: NodeSpec,
    sig: SignatureResult | None,
    freshness: FreshnessStatus,
    fingerprint: str | None,
    cache_entry: dict[str, Any] | None,
    all_diagnostics: list[DownstreamDiagnosticPublic],
) -> DownstreamNodePublic:
    code: str | None = None
    if node.type in FUNCTION_NODE_TYPES:
        src_path = workspace / 'src' / f'{node.id}.py'
        if src_path.is_file():
            code = src_path.read_text(encoding='utf-8')

    artifact_summary: dict[str, Any] | None = None
    if node.type == 'ds_plot':
        png_rel = resolve_node_output_target(node)
        svg_rel = Path(png_rel).with_suffix('.svg').as_posix() if png_rel else None
        png_exists = bool(png_rel and (workspace / png_rel).is_file())
        svg_exists = bool(svg_rel and (workspace / svg_rel).is_file())
        if png_exists or svg_exists:
            artifact_summary = {
                'kind': 'image',
                'output_path': png_rel if png_exists else None,
                'svg_path': svg_rel if svg_exists else None,
            }
    elif isinstance(cache_entry, dict) and cache_entry.get('output_path'):
        artifact_summary = {
            'kind': cache_entry.get('output_kind', 'none'),
            'output_path': cache_entry.get('output_path'),
            'extra_outputs': cache_entry.get('extra_outputs') or {},
        }

    resolved_sig = sig or (entry_node_signature(node.type) if node.type in ENTRY_NODE_TYPES else SignatureResult())
    node_diags = [d for d in all_diagnostics if d.node_id == node.id]
    return DownstreamNodePublic(
        id=node.id,
        type=node.type,
        mark_name=node.mark_name,
        keyword=node.keyword,
        output=node.output,
        label=node.label,
        params=dict(node.params),
        code=code,
        input_handles=[
            DownstreamHandlePublic(name=h.name, kind=h.kind, required=h.required) for h in resolved_sig.input_handles
        ],
        output_handles=[
            DownstreamHandlePublic(name=h.name, kind=h.kind, required=h.required) for h in resolved_sig.output_handles
        ],
        params_spec=[
            DownstreamParamPublic(
                name=p.name,
                kind=p.kind,
                required=p.required,
                default=p.default,
                options=list(p.options),
            )
            for p in resolved_sig.params
        ],
        has_output_dir=resolved_sig.has_output_dir,
        return_kind=resolved_sig.return_kind,
        freshness=freshness,
        fingerprint=fingerprint,
        artifact_summary=artifact_summary,
        diagnostics=node_diags,
    )


def _compute_workflow_state(
    session: Session,
    workflow: DownstreamWorkflow,
) -> tuple[
    GraphSpec,
    dict[str, SignatureResult],
    dict[str, str],
    dict[str, FreshnessStatus],
    dict[str, Any],
    list[DownstreamDiagnosticPublic],
]:
    workspace = Path(workflow.workspace_dir)
    available_map = build_available_input_map(session, workflow.project_id)
    validation = validate_workspace(workspace, available_inputs=available_map, check_data_paths=False)
    graph = validation.graph or GraphSpec()
    cache_index = load_cache_index(workspace)
    resolved_entries = resolve_host_entry_paths(session, workflow.project_id, graph)

    fingerprints = compute_graph_fingerprints(
        workspace,
        graph,
        validation.signatures,
        validation.topo_order,
        resolved_entry_paths=resolved_entries,
        cache_index=cache_index,
    )

    latest_db_node_runs: dict[str, tuple[str, str | None]] = {}
    if workflow.latest_run_uid is not None:
        for nr in downstream_crud.list_node_runs(session, workflow.latest_run_uid):
            latest_db_node_runs[nr.node_id] = (nr.status.value, nr.fingerprint)

    freshness = compute_node_freshness(
        workspace,
        graph,
        fingerprints,
        cache_index,
        resolved_entry_paths=resolved_entries,
        latest_db_node_runs=latest_db_node_runs,
    )
    diagnostics = [_to_diag_public(d) for d in validation.diagnostics]
    return graph, validation.signatures, fingerprints, freshness, cache_index, diagnostics


def get_workflow_detail(session: Session, project_id: int, wf_uid: uuid.UUID) -> DownstreamWorkflowDetail:
    """Load the live workspace state, AST signatures, freshness, and revision for ``wf_uid``."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    graph, signatures, fingerprints, freshness, cache_index, diagnostics = _compute_workflow_state(session, workflow)
    cached_nodes = cache_index.get('nodes', {}) if isinstance(cache_index, dict) else {}

    nodes_public = [
        _build_node_public(
            workspace,
            node,
            signatures.get(node.id),
            freshness.get(node.id, 'missing'),
            fingerprints.get(node.id),
            cached_nodes.get(node.id) if isinstance(cached_nodes, dict) else None,
            diagnostics,
        )
        for node in graph.nodes
    ]
    edges_public = [
        DownstreamEdgePayload(
            source_node=edge.source_node,
            source_handle=edge.source_handle,
            target_node=edge.target_node,
            target_handle=edge.target_handle,
        )
        for edge in graph.edges
    ]

    raw_deps, raw_dev_deps, _ = parse_pyproject_dependencies(workspace)
    pyproject_path = workspace / 'pyproject.toml'
    pyproject_text = pyproject_path.read_text(encoding='utf-8') if pyproject_path.is_file() else ''
    latest_run = downstream_crud.get_run(session, workflow.latest_run_uid) if workflow.latest_run_uid else None
    active_run = downstream_crud.get_active_run(session, workflow.uid)
    locked = active_run is not None or is_workflow_locked(workflow.uid)

    ui_layout = {
        key: DownstreamNodePosition(x=float(pos.get('x', 0.0)), y=float(pos.get('y', 0.0)))
        for key, pos in (workflow.ui_layout or {}).items()
        if isinstance(pos, dict)
    }

    return DownstreamWorkflowDetail(
        uid=workflow.uid,
        project_id=workflow.project_id,
        owner_id=workflow.owner_id,
        name=workflow.name,
        description=workflow.description,
        ui_layout=ui_layout,
        nodes=nodes_public,
        edges=edges_public,
        dependencies=raw_deps,
        dev_dependencies=raw_dev_deps,
        pyproject_toml=pyproject_text,
        env_hash=compute_env_hash(workspace),
        revision=compute_workspace_revision(workspace),
        diagnostics=diagnostics,
        latest_run=DownstreamRunPublic.model_validate(latest_run) if latest_run is not None else None,
        is_locked=locked,
        create_time=workflow.create_time,
        update_time=workflow.update_time,
    )


def replace_workflow(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    data: DownstreamWorkflowReplace,
    *,
    if_match: str | None,
) -> DownstreamWorkflowDetail:
    """Atomically replace workflow definition on disk under optimistic ``If-Match`` locking."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    _require_revision_match(workspace, if_match)

    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'Cannot modify workflow while a downstream run is active.'
        raise DownstreamConflictError(msg)

    for node in data.nodes:
        if (err := validate_node_id(node.id)) is not None:
            raise DownstreamValidationError(err)

    if data.pyproject_toml is not None:
        try:
            tomllib.loads(data.pyproject_toml)
        except tomllib.TOMLDecodeError as error:
            msg = f'Invalid pyproject.toml syntax: {error}'
            raise DownstreamValidationError(msg) from error

    with workflow_mutex(wf_uid):
        _require_revision_match(workspace, if_match)
        old_graph, _ = load_graph(workspace)
        old_fn_ids = {
            node.id for node in (old_graph.nodes if old_graph is not None else ()) if node.type in FUNCTION_NODE_TYPES
        }
        new_fn_ids = {node.id for node in data.nodes if node.type in FUNCTION_NODE_TYPES}

        if data.pyproject_toml is not None:
            atomic_write_text(workspace / 'pyproject.toml', data.pyproject_toml)

        src_dir = workspace / 'src'
        src_dir.mkdir(parents=True, exist_ok=True)
        for node in data.nodes:
            if node.type in FUNCTION_NODE_TYPES and node.code is not None:
                atomic_write_text(src_dir / f'{node.id}.py', node.code)

        # Delete only removed function node modules; never touch outputs/ or shared helper files.
        for removed_id in old_fn_ids - new_fn_ids:
            (src_dir / f'{removed_id}.py').unlink(missing_ok=True)

        new_graph = GraphSpec(
            nodes=tuple(
                NodeSpec(
                    id=node.id,
                    type=node.type,
                    mark_name=node.mark_name,
                    keyword=node.keyword,
                    output=node.output,
                    label=node.label,
                    params=dict(node.params),
                )
                for node in data.nodes
            ),
            edges=tuple(
                EdgeSpec(
                    source_node=edge.source_node,
                    source_handle=edge.source_handle,
                    target_node=edge.target_node,
                    target_handle=edge.target_handle,
                )
                for edge in data.edges
            ),
        )
        atomic_write_text(workspace / 'graph.toml', dump_graph_toml(new_graph))

        with committing(session):
            if data.name is not None:
                workflow.name = data.name
            if data.description is not None:
                workflow.description = data.description
            if data.ui_layout is not None:
                workflow.ui_layout = {k: {'x': v.x, 'y': v.y} for k, v in data.ui_layout.items()}
            workflow.update_time = utc_now()

        revision = compute_workspace_revision(workspace)
        publish_workspace_changed(wf_uid, revision, reason='workflow_replaced')

    return get_workflow_detail(session, project_id, wf_uid)


def patch_node(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    patch: DownstreamNodePatch,
    *,
    if_match: str | None,
) -> DownstreamNodePatchResponse:
    """Fine-grained update to one node's source code or ``graph.toml`` metadata under ``If-Match``."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    _require_revision_match(workspace, if_match)

    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'Cannot edit node while a downstream run is active.'
        raise DownstreamConflictError(msg)

    with workflow_mutex(wf_uid):
        _require_revision_match(workspace, if_match)
        graph, diags = load_graph(workspace)
        if graph is None:
            msg = diags[0].message if diags else 'graph.toml is missing or invalid.'
            raise DownstreamValidationError(msg)
        target_node = graph.node_map().get(node_id)
        if target_node is None:
            msg = f'Node `{node_id}` not found in workflow.'
            raise DownstreamNotFoundError(msg)

        if patch.code is not None:
            if target_node.type not in FUNCTION_NODE_TYPES:
                msg = f'Entry node `{node_id}` does not have editable Python source.'
                raise DownstreamValidationError(msg)
            src_dir = workspace / 'src'
            src_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(src_dir / f'{node_id}.py', patch.code)

        fields = patch.model_fields_set
        if fields & {'params', 'output', 'label', 'mark_name', 'keyword'}:
            raw_toml = (workspace / 'graph.toml').read_text(encoding='utf-8')
            kwargs: dict[str, Any] = {}
            if 'params' in fields and patch.params is not None:
                kwargs['params'] = patch.params
            if 'output' in fields:
                kwargs['output'] = patch.output
            if 'label' in fields:
                kwargs['label'] = patch.label
            if 'mark_name' in fields:
                kwargs['mark_name'] = patch.mark_name
            if 'keyword' in fields:
                kwargs['keyword'] = patch.keyword
            updated_toml = patch_graph_toml_node(raw_toml, node_id, **kwargs)
            atomic_write_text(workspace / 'graph.toml', updated_toml)

        with committing(session):
            workflow.update_time = utc_now()

        revision = compute_workspace_revision(workspace)
        publish_workspace_changed(wf_uid, revision, reason='node_patched')

    detail = get_workflow_detail(session, project_id, wf_uid)
    updated_node = next((n for n in detail.nodes if n.id == node_id), None)
    if updated_node is None:
        msg = f'Node `{node_id}` missing after patch.'
        raise DownstreamNotFoundError(msg)
    return DownstreamNodePatchResponse(
        node=updated_node,
        revision=detail.revision,
        freshness=updated_node.freshness,
        diagnostics=detail.diagnostics,
    )


def patch_layout(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    data: DownstreamLayoutPatch,
) -> dict[str, DownstreamNodePosition]:
    """Update canvas node positions in DB without modifying workspace files or fingerprints."""
    workflow = _require_workflow(session, project_id, wf_uid)
    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'Cannot update layout while a downstream run is active.'
        raise DownstreamConflictError(msg)
    with committing(session):
        workflow.ui_layout = {k: {'x': v.x, 'y': v.y} for k, v in data.ui_layout.items()}
        workflow.update_time = utc_now()
    return dict(data.ui_layout)


def delete_workflow(session: Session, project_id: int, wf_uid: uuid.UUID) -> None:
    """Delete a downstream workflow record and remove its workspace directory."""
    workflow = _require_workflow(session, project_id, wf_uid)
    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'Cannot delete workflow while a downstream run is active.'
        raise DownstreamConflictError(msg)
    workspace = Path(workflow.workspace_dir)
    with committing(session):
        downstream_crud.delete_workflow(session, workflow)
    shutil.rmtree(workspace, ignore_errors=True)


def sync_env(session: Session, project_id: int, wf_uid: uuid.UUID, *, force: bool = True) -> DownstreamEnvSyncResponse:
    """Explicitly sync the workflow's container ``uv`` environment."""
    del force
    workflow = _require_workflow(session, project_id, wf_uid)
    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'Cannot sync environment while a downstream run is active.'
        raise DownstreamConflictError(msg)
    workspace = Path(workflow.workspace_dir)
    with workflow_mutex(wf_uid):
        try:
            env_hash, log = sync_downstream_env(workspace)
        except Exception as error:
            raise DownstreamEnvSyncError(str(error)) from error
        revision = compute_workspace_revision(workspace)
        publish_workspace_changed(wf_uid, revision, reason='env_synced')
    return DownstreamEnvSyncResponse(synced=True, env_hash=env_hash, log=log)


def dispatch_execution(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    owner_id: int,
    data: DownstreamExecuteRequest,
) -> DownstreamRunPublic:
    """Validate and queue a Celery downstream execution run."""
    from bioflow_ai.tasks.downstream import execute_downstream_run

    workflow = _require_workflow(session, project_id, wf_uid)
    if downstream_crud.get_active_run(session, wf_uid) is not None:
        msg = 'A downstream run is already active for this workflow.'
        raise DownstreamConflictError(msg)

    workspace = Path(workflow.workspace_dir)
    available_map = build_available_input_map(session, project_id)
    validation = validate_workspace(workspace, available_inputs=available_map, check_data_paths=False)
    if not validation.is_valid or validation.graph is None:
        error_text = '; '.join(d.message for d in validation.diagnostics if d.level == 'error')
        raise DownstreamValidationError(error_text or 'Workflow validation failed.')

    if data.mode in {'single_node', 'from_node'} and (
        not data.target_node_id or data.target_node_id not in validation.graph.node_map()
    ):
        msg = f'Target node `{data.target_node_id}` does not exist in workflow.'
        raise DownstreamValidationError(msg)

    run = DownstreamRun(
        workflow_uid=workflow.uid,
        project_id=project_id,
        owner_id=owner_id,
        trigger_mode=DownstreamTriggerMode(data.mode),
        target_node_id=data.target_node_id,
        status=DownstreamRunStatus.PENDING,
        env_hash=compute_env_hash(workspace),
    )
    with committing(session):
        downstream_crud.insert_run(session, run)
        workflow.latest_run_uid = run.uid

    try:
        async_res = execute_downstream_run.apply_async(args=(str(run.uid),), queue='workflow-v2')
    except Exception as error:
        with committing(session):
            run.status = DownstreamRunStatus.FAILED
            run.error_message = f'Failed to dispatch Celery task: {type(error).__name__}: {error}'
            run.end_time = utc_now()
        msg = f'Unable to dispatch downstream run: {error}'
        raise DownstreamServiceError(msg) from error

    with committing(session):
        run.celery_task_id = async_res.id
    return DownstreamRunPublic.model_validate(run)


def list_runs(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    *,
    offset: int = 0,
    limit: int = 20,
) -> list[DownstreamRunPublic]:
    """List execution runs for a downstream workflow."""
    _require_workflow(session, project_id, wf_uid)
    runs = downstream_crud.list_workflow_runs(session, wf_uid, offset=offset, limit=limit)
    return [DownstreamRunPublic.model_validate(run) for run in runs]


def get_run_detail(session: Session, project_id: int, wf_uid: uuid.UUID, run_uid: uuid.UUID) -> DownstreamRunDetail:
    """Get one downstream run along with its node execution records."""
    _require_workflow(session, project_id, wf_uid)
    run = downstream_crud.get_workflow_run(session, wf_uid, run_uid)
    if run is None:
        msg = f'Downstream run {run_uid} not found.'
        raise DownstreamNotFoundError(msg)
    node_runs = downstream_crud.list_node_runs(session, run.uid)
    result = DownstreamRunDetail.model_validate(run)
    result.node_runs = [DownstreamNodeRunPublic.model_validate(nr) for nr in node_runs]
    return result


def resolve_node_log_path(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    run_uid: uuid.UUID,
    node_id: str,
) -> tuple[uuid.UUID, str, Path]:
    """Validate and resolve the persisted execution log path for ``(run_uid, node_id)``."""
    workflow = _require_workflow(session, project_id, wf_uid)
    run = downstream_crud.get_workflow_run(session, wf_uid, run_uid)
    if run is None:
        msg = f'Downstream run {run_uid} not found.'
        raise DownstreamNotFoundError(msg)
    workspace = Path(workflow.workspace_dir)
    node_run = downstream_crud.get_node_run(session, run.uid, node_id)
    rel_log = (node_run.log_path if node_run and node_run.log_path else None) or f'.logs/{run.uid}/{node_id}.log'
    log_path = (workspace / rel_log).resolve()
    logs_root = (workspace / '.logs').resolve()
    if not log_path.is_relative_to(logs_root):
        msg = 'Invalid log path.'
        raise DownstreamValidationError(msg)
    return run.uid, rel_log, log_path


def read_node_log(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    run_uid: uuid.UUID,
    node_id: str,
    *,
    offset: int | None = None,
    tail_bytes: int | None = None,
) -> DownstreamNodeLogResponse:
    """Read the persisted execution log for ``(run_uid, node_id)``."""
    resolved_run_uid, rel_log, log_path = resolve_node_log_path(session, project_id, wf_uid, run_uid, node_id)
    if not log_path.is_file():
        return DownstreamNodeLogResponse(
            run_uid=resolved_run_uid,
            node_id=node_id,
            log_path=rel_log,
            content='',
            offset=0,
            start_offset=0,
            total_bytes=0,
            truncated=False,
        )
    if offset is not None:
        log_slice = read_log_delta(log_path, offset=offset)
    elif tail_bytes is not None:
        log_slice = read_log_tail(log_path, tail_bytes=tail_bytes)
    else:
        raw = log_path.read_bytes()
        return DownstreamNodeLogResponse(
            run_uid=resolved_run_uid,
            node_id=node_id,
            log_path=rel_log,
            content=raw.decode('utf-8', errors='replace'),
            offset=len(raw),
            start_offset=0,
            total_bytes=len(raw),
            truncated=False,
        )
    return DownstreamNodeLogResponse(
        run_uid=resolved_run_uid,
        node_id=node_id,
        log_path=rel_log,
        content=log_slice.content,
        offset=log_slice.offset,
        start_offset=log_slice.start_offset,
        total_bytes=log_slice.total_bytes,
        truncated=log_slice.truncated,
    )


_TABLE_SUFFIXES = frozenset({'.csv', '.tsv', '.parquet'})


def _resolve_node_table_file_and_freshness(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
) -> tuple[Path, FreshnessStatus]:
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    if (err := validate_node_id(node_id)) is not None:
        raise DownstreamValidationError(err)

    graph, _, _, freshness_map, cache_index, _ = _compute_workflow_state(session, workflow)
    node = graph.node_map().get(node_id)
    freshness = freshness_map.get(node_id, 'stale')

    if node is not None and node.type == 'ds_project_file':
        entry_path = resolve_host_entry_paths(session, project_id, graph).get(node_id)
        if entry_path is None or not entry_path.is_file() or entry_path.suffix.lower() not in _TABLE_SUFFIXES:
            msg = f'Table file for node `{node_id}` is not available.'
            raise DownstreamNotFoundError(msg)
        return entry_path, 'fresh'

    if node is not None and node.type == 'ds_export':
        cached = (cache_index.get('nodes') or {}).get(node_id) if isinstance(cache_index, dict) else None
        out_rel = cached.get('output_path') if isinstance(cached, dict) else None
        rel_str = str(out_rel) if out_rel else (node.output or '')
        if not rel_str:
            msg = f'Exported table for node `{node_id}` does not exist yet.'
            raise DownstreamNotFoundError(msg)
        try:
            export_path = resolve_within_outputs(workspace, Path(rel_str), allow_root=False)
        except ValueError as error:
            raise DownstreamValidationError(str(error)) from error
        if not export_path.is_file() or export_path.suffix.lower() not in _TABLE_SUFFIXES:
            msg = f'Exported table `{rel_str}` does not exist or is not a table file.'
            raise DownstreamNotFoundError(msg)
        return export_path, freshness

    parquet_path = workspace / '.cache' / f'{node_id}.parquet'
    if not parquet_path.is_file():
        msg = f'Cached table for node `{node_id}` does not exist yet.'
        raise DownstreamNotFoundError(msg)
    return parquet_path, freshness


def get_node_table_meta_and_page(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    *,
    offset: int = 0,
    limit: int = 50,
) -> dict[str, Any]:
    """Return table schema metadata and an initial page of rows with ``is_stale`` indicator."""
    table_path, freshness = _resolve_node_table_file_and_freshness(session, project_id, wf_uid, node_id)
    try:
        meta = table_metadata(table_path)
        col_names = [col['name'] for col in meta['columns']]
        page = (
            query_table(table_path, offset=offset, limit=limit, columns=col_names, sort=None, filters=[])
            if col_names
            else {'columns': [], 'rows': [], 'offset': offset, 'limit': limit, 'total': 0, 'has_more': False}
        )
    except TablePreviewError as error:
        raise DownstreamValidationError(str(error)) from error
    return {
        **meta,
        'page': page,
        'freshness': freshness,
        'is_stale': freshness != 'fresh',
    }


def query_node_table(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    body: DownstreamTableQueryRequest,
) -> dict[str, Any]:
    """Query filtered/sorted/paginated rows from a node table file."""
    table_path, freshness = _resolve_node_table_file_and_freshness(session, project_id, wf_uid, node_id)
    try:
        columns = body.columns
        if not columns:
            meta = table_metadata(table_path)
            columns = [col['name'] for col in meta['columns']]
        result = (
            query_table(
                table_path,
                offset=body.offset,
                limit=body.limit,
                columns=columns,
                sort=body.sort.model_dump() if body.sort else None,
                filters=[item.model_dump() for item in body.filters],
            )
            if columns
            else {'columns': [], 'rows': [], 'offset': body.offset, 'limit': body.limit, 'total': 0, 'has_more': False}
        )
    except TablePreviewError as error:
        raise DownstreamValidationError(str(error)) from error
    return {**result, 'freshness': freshness, 'is_stale': freshness != 'fresh'}


def profile_node_table(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    body: DownstreamTableProfileRequest,
) -> dict[str, Any]:
    """Summarize one column of a node table file."""
    table_path, freshness = _resolve_node_table_file_and_freshness(session, project_id, wf_uid, node_id)
    try:
        result = profile_column(
            table_path,
            column=body.column,
            filters=[item.model_dump() for item in body.filters],
        )
    except TablePreviewError as error:
        raise DownstreamValidationError(str(error)) from error
    return {**result, 'freshness': freshness, 'is_stale': freshness != 'fresh'}


def resolve_node_artifact(
    session: Session,
    project_id: int,
    wf_uid: uuid.UUID,
    node_id: str,
    *,
    fmt: str = 'png',
) -> tuple[Path, FreshnessStatus]:
    """Resolve the latest output file for a ``ds_plot`` or ``ds_export``/``ds_code`` node."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    graph, _, _, freshness_map, cache_index, _ = _compute_workflow_state(session, workflow)
    node = graph.node_map().get(node_id)
    if node is None:
        msg = f'Node `{node_id}` not found in workflow.'
        raise DownstreamNotFoundError(msg)

    freshness = freshness_map.get(node_id, 'missing')
    if node.type == 'ds_plot':
        target_png = resolve_node_output_target(node) or f'outputs/{node.id}.png'
        target = Path(target_png).with_suffix('.svg') if fmt == 'svg' else Path(target_png)
        resolved = resolve_within_outputs(workspace, target)
        if not resolved.is_file():
            msg = f'Plot artifact `{target}` has not been generated yet.'
            raise DownstreamNotFoundError(msg)
        return resolved, freshness

    if node.type in {'ds_export', 'ds_code'}:
        cached = (cache_index.get('nodes') or {}).get(node_id) if isinstance(cache_index, dict) else None
        out_rel = cached.get('output_path') if isinstance(cached, dict) else None
        if not out_rel:
            msg = f'Artifact for node `{node_id}` has not been generated yet.'
            raise DownstreamNotFoundError(msg)
        resolved = resolve_within_outputs(workspace, Path(str(out_rel)), allow_root=True)
        if not resolved.is_file():
            msg = f'Artifact `{out_rel}` is missing or is a directory.'
            raise DownstreamNotFoundError(msg)
        return resolved, freshness

    msg = f'Node `{node_id}` ({node.type}) does not expose a file artifact.'
    raise DownstreamValidationError(msg)


async def list_outputs(session: Session, project_id: int, wf_uid: uuid.UUID) -> list[OutputFileNode]:
    """List the file tree under ``outputs/``."""
    workflow = _require_workflow(session, project_id, wf_uid)
    outputs_dir = Path(workflow.workspace_dir) / 'outputs'
    if not outputs_dir.is_dir():
        return []
    return await build_file_tree(outputs_dir, outputs_dir)


def resolve_output_file(session: Session, project_id: int, wf_uid: uuid.UUID, rel_path: str) -> Path:
    """Safely resolve a relative path under ``outputs/``."""
    workflow = _require_workflow(session, project_id, wf_uid)
    workspace = Path(workflow.workspace_dir)
    try:
        resolved = resolve_within_outputs(workspace, Path('outputs') / rel_path, allow_root=False)
    except ValueError as error:
        raise DownstreamValidationError(str(error)) from error
    if not resolved.is_file():
        msg = f'Output file `{rel_path}` not found.'
        raise DownstreamNotFoundError(msg)
    return resolved


def workflow_is_running(session: Session, wf_uid: uuid.UUID) -> bool:
    """Return whether a workflow currently has a pending or running execution."""
    active = downstream_crud.get_active_run(session, wf_uid)
    return active is not None and active.status in ACTIVE_DOWNSTREAM_RUN_STATUSES
