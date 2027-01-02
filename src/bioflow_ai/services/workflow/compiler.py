"""Validation and durable compilation of workflow definitions."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from bioflow_ai.crud import node_dependency as dependency_crud
from bioflow_ai.crud import node_run as node_run_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.models.workflow import NodeDependency, NodeRun, WorkflowRun
from bioflow_ai.schemas.react_flow import Node, WorkflowDefinition
from bioflow_ai.schemas.workflow_config import MergeSelection, SwitchDecision
from bioflow_ai.schemas.workflow_nodes import SwitchSchema
from bioflow_ai.schemas.workflow_run import NodeRunStatus, RunStatus
from bioflow_ai.services.tools.cache import get_tool_definitions_sync
from bioflow_ai.services.workflow.batch_graph import lower_batch_subgraphs
from bioflow_ai.services.workflow.branch_semantics import (
    Guard,
    evaluate_file_count,
    evaluate_rule_switch,
    select_rule_case,
)
from bioflow_ai.services.workflow.executors import (
    ExecutorContext,
    node_numbered_dir_suffix,
    prepare_node,
)
from bioflow_ai.services.workflow.fingerprint import (
    compute_graph_fingerprints,
    effective_fingerprint,
    load_tool_images,
    node_artifacts_intact,
    parse_dir_index,
    prune_passthrough_tainted_reuses,
    resolve_old_fingerprints,
)
from bioflow_ai.services.workflow.subgraphs import flatten_workflow
from bioflow_ai.services.workflow.validation import validate_workflow
from bioflow_ai.services.workflow.validation._topology import order_nodes
from bioflow_ai.services.workflow.validation.branches import branch_guards
from bioflow_ai.services.workflow.validation.passthrough import PATH_INPUTS
from bioflow_ai.services.workflow.validation.registry import PRESENTATION_NODE_TYPES
from bioflow_ai.services.workflow.validation.resolution import collect_tool_uids, resolve_workflow
from bioflow_ai.tasks.file_operation import read_text_value
from bioflow_ai.utils.system import utc_now


class WorkflowCompileError(ValueError):
    """The submitted workflow failed the shared validation operation."""


class CompileResult(BaseModel):
    """Compilation outcome used by reruns to prune stale files and dynamic marks."""

    model_config = ConfigDict(frozen=True)

    stale_dirs: list[Path] = Field(default_factory=list)
    stale_files: list[Path] = Field(default_factory=list)
    reused_project_marks: set[str] = Field(default_factory=set)
    reused_sample_marks: set[str] = Field(default_factory=set)
    reused_count: int = 0
    executed_count: int = 0
    skipped_count: int = 0


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _output(node: NodeRun, handle: str) -> str:
    if handle == 'workdir' and node.base_dir:
        return node.base_dir
    if not node.tool_output:
        msg = 'Missing parent output'
        raise ValueError(msg)
    return str(node.tool_output.all_files()[handle])


def _verified_switch(
    node: Node, old: NodeRun, inputs: dict[str, str], observations: dict[tuple[str, tuple[str, ...]], tuple[int, str]]
) -> str | None:
    decision = old.tool_output.control if old.tool_output else None
    config = SwitchSchema.model_validate(node.data).model_dump(mode='json')
    if (
        not isinstance(decision, SwitchDecision)
        or decision.mode != config['mode']
        or decision.selected_case not in {case['id'] for case in config['cases']}
        or _output(old, decision.selected_case) != inputs['path']
    ):
        return None
    if decision.mode == 'llm':
        return decision.selected_case
    rule = config['rule']
    if rule['kind'] == 'file_count':
        key = (inputs['path'], tuple(rule['patterns']))
        if key not in observations:
            observations[key] = evaluate_file_count(*key)
        count, signature = observations[key]
        current = select_rule_case(config['cases'], 'number', count), count, signature
    else:
        result = evaluate_rule_switch(config, raw_value=inputs['value'])
        current = result['selected_case'], result['observed_value'], None
    if current != (decision.selected_case, decision.observed_value, decision.observation_signature):
        return None
    return decision.selected_case


def _match_reusable_nodes(
    session: Session,
    run: WorkflowRun,
    *,
    order: Sequence[str],
    bindings: dict[str, list[tuple[str, str, str]]],
    nodes: dict[str, Node],
    guards: dict[str, Guard],
    merge_configs: dict[str, str],
    children_by_source: dict[str, set[str]],
    new_fingerprints: dict[str, str],
    previous_workflow: WorkflowDefinition | None,
    previous_nodes: Sequence[NodeRun],
    tool_definitions: dict,
    tool_images: dict,
    sample_name: str | None,
) -> dict[str, NodeRun]:
    sample_uid_str = str(run.sample_uid) if run.sample_uid else None
    old_fingerprints = resolve_old_fingerprints(
        session,
        previous_workflow,
        previous_nodes,
        tool_definitions=tool_definitions,
        tool_images=tool_images,
        project_id=run.project_id,
        sample_uid=sample_uid_str,
        sample_name=sample_name,
    )
    candidates_by_fp: dict[str, list[NodeRun]] = defaultdict(list)
    for old_node in previous_nodes:
        fingerprint = old_node.prepared_data.get('effective_fingerprint') or old_fingerprints.get(old_node.uid)
        if fingerprint and node_artifacts_intact(session, run, old_node, tool_definitions=tool_definitions):
            candidates_by_fp[fingerprint].append(old_node)

    reused: dict[str, NodeRun] = {}
    decisions: dict[str, str] = {}
    observations: dict[tuple[str, tuple[str, ...]], tuple[int, str]] = {}
    readers = {s for uid, edges in bindings.items() if nodes[uid].type == 'switch' for s, _, t in edges if t == 'value'}
    for node_id in order:
        node = nodes[node_id]
        if any(decisions.get(s) not in allowed for s, allowed in guards[node_id].items()):
            continue
        active = []
        for src, key, target in bindings[node_id]:
            if any(s in decisions and decisions[s] not in allowed for s, allowed in guards[src].items()):
                continue
            if src in decisions and decisions[src] != key:
                continue
            active.append((src, key, target))
        if node.type == 'merge' and len(active) != 1:
            continue
        if not all(src in reused for src, _, _ in active):
            continue
        fp = new_fingerprints[node_id]
        if node_id in merge_configs:
            fp = effective_fingerprint(
                merge_configs[node_id],
                [
                    (t, reused[s].prepared_data.get('effective_fingerprint', new_fingerprints[s]), k)
                    for s, k, t in active
                ],
            )
        candidates = candidates_by_fp.get(fp)
        if not candidates:
            continue
        old = next((c for c in candidates if c.definition_node_id == node_id), None)
        if old is None:
            if guards[node_id] or node_id in merge_configs or node.type == 'switch':
                continue
            old = candidates[0]
        try:
            if node.type == 'switch':
                inputs = {t: _output(reused[s], k) for s, k, t in active}
                selected = _verified_switch(node, old, inputs, observations)
                if selected is None:
                    continue
                decisions[node_id] = selected
            elif node.type == 'read_file_content' and node_id in readers:
                src, key, _ = active[0]
                if read_text_value(_output(reused[src], key), node.data['file_name']) != _output(old, 'value'):
                    continue
            elif node.type == 'merge':
                src, key, _ = active[0]
                selection = old.tool_output.control if old.tool_output else None
                if (
                    not isinstance(selection, MergeSelection)
                    or selection.selected_source_uid != str(reused[src].uid)
                    or selection.selected_handle != key
                    or _output(old, 'path') != _output(reused[src], key)
                ):
                    continue
        except (OSError, ValueError, KeyError):
            continue
        candidates.remove(old)
        reused[node_id] = old

    prune_passthrough_tainted_reuses(
        reused,
        previous_nodes,
        children_by_source,
        tool_definitions=tool_definitions,
    )
    return reused


def compile_run(
    session: Session,
    run: WorkflowRun,
    *,
    sample_name: str | None,
    previous_workflow: WorkflowDefinition | None = None,
    previous_nodes: Sequence[NodeRun] | None = None,
) -> CompileResult:
    """Compile ``run.workflow`` into NodeRun and dependency rows, reusing intact nodes when rerunning.

    The caller owns the surrounding transaction. Nothing is published here.
    """
    document = resolve_workflow(
        run.workflow,
        session,
        fresh=True,
        project_id=run.project_id,
        execution_scope='sample_level' if run.sample_uid is not None else 'project_level',
        workflow_uid=run.workflow_uid,
    )
    result = validate_workflow(document)
    if not result.valid:
        raise WorkflowCompileError(result.message)

    compiled_workflow = flatten_workflow(lower_batch_subgraphs(run.workflow))
    node_map = {node.id: node for node in compiled_workflow.nodes if node.type not in PRESENTATION_NODE_TYPES}
    edges = [edge for edge in compiled_workflow.edges if edge.target in node_map]
    order = order_nodes(list(node_map), [(edge.source, edge.target) for edge in edges])

    guards = branch_guards(compiled_workflow, [])
    bindings: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    children_by_source: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        bindings[edge.target].append(
            (
                edge.source,
                edge.sourceHandle.removeprefix(f'{edge.source}-out-'),
                edge.targetHandle.removeprefix(f'{edge.target}-in-'),
            )
        )
        children_by_source[edge.source].add(edge.target)

    all_tool_definitions = dict(document.catalog or {})
    if previous_workflow is not None or previous_nodes:
        extra_tool_uids: set[str] = set()
        if previous_workflow is not None:
            extra_tool_uids.update(collect_tool_uids(previous_workflow.model_dump(mode='json')))
        if previous_nodes:
            extra_tool_uids.update(str(old.tool_uid) for old in previous_nodes if old.tool_uid is not None)
        missing_uids = [uid for uid in extra_tool_uids if uid not in all_tool_definitions]
        if missing_uids:
            all_tool_definitions.update(get_tool_definitions_sync(session, missing_uids, fresh=True))

    tool_images = load_tool_images(session, all_tool_definitions.keys())
    sample_uid_str = str(run.sample_uid) if run.sample_uid else None
    merge_configs: dict[str, str] = {}
    new_fingerprints = compute_graph_fingerprints(
        session,
        compiled_workflow,
        order,
        merge_configs=merge_configs,
        tool_definitions=all_tool_definitions,
        tool_images=tool_images,
        project_id=run.project_id,
        sample_uid=sample_uid_str,
        sample_name=sample_name,
    )

    reused: dict[str, NodeRun] = {}
    stale_dirs: list[Path] = []
    stale_files: list[Path] = []
    used_indices: set[int] = set()
    used_dir_names: set[str] = set()

    if previous_nodes:
        reused = _match_reusable_nodes(
            session,
            run,
            order=order,
            bindings=bindings,
            nodes=node_map,
            guards=guards,
            merge_configs=merge_configs,
            children_by_source=children_by_source,
            new_fingerprints=new_fingerprints,
            previous_workflow=previous_workflow,
            previous_nodes=previous_nodes,
            tool_definitions=all_tool_definitions,
            tool_images=tool_images,
            sample_name=sample_name,
        )
        run_root = Path(run.base_dir).resolve()
        reused_uids = {nr.uid for nr in reused.values()}
        kept_dirs: set[Path] = set()
        for nr in reused.values():
            if nr.base_dir:
                kept_dir = Path(nr.base_dir).resolve()
                kept_dirs.add(kept_dir)
                if kept_dir.parent == run_root:
                    used_dir_names.add(kept_dir.name)
                    if (parsed := parse_dir_index(kept_dir.name)) is not None:
                        used_indices.add(parsed)

        seen_stale_dirs: set[Path] = set()
        for old_node in previous_nodes:
            if old_node.uid in reused_uids:
                continue
            for raw_dir in (
                old_node.base_dir,
                (old_node.prepared_data or {}).get('kwargs', {}).get('output_dir'),
            ):
                if not raw_dir:
                    continue
                candidate = Path(str(raw_dir)).resolve()
                if (
                    candidate != run_root
                    and candidate.is_relative_to(run_root)
                    and not any(_paths_overlap(candidate, kept) for kept in kept_dirs)
                    and candidate not in seen_stale_dirs
                ):
                    seen_stale_dirs.add(candidate)
                    stale_dirs.append(candidate)
            if old_node.node_type == 'downstream_summary' and not any(
                nr.node_type == 'downstream_summary' for nr in reused.values()
            ):
                script = run_root / 'run_downstream.sh'
                if script not in stale_files:
                    stale_files.append(script)

        dependency_crud.delete_for_run(session, run.uid)
        node_run_crud.delete_by_uids(session, [n.uid for n in previous_nodes if n.uid not in reused_uids])
        session.flush()

        renamed = False
        for new_id, old_node in reused.items():
            if old_node.definition_node_id != new_id:
                old_node.definition_node_id = f'__reuse_tmp__/{old_node.uid}'
                renamed = True
        if renamed:
            session.flush()

    # Re-derive inactive nodes only after workspace taint pruning has converged.
    decisions = {
        uid: n.tool_output.control.selected_case
        for uid, n in reused.items()
        if n.tool_output and isinstance(n.tool_output.control, SwitchDecision)
    }
    skipped = {
        uid
        for uid, g in guards.items()
        if any(s in decisions and decisions[s] not in allowed for s, allowed in g.items())
    }
    routed = set()
    for uid in order:
        kind = node_map[uid].type
        if kind in {'switch', 'merge'} or any(s in routed and t == PATH_INPUTS.get(kind) for s, _, t in bindings[uid]):
            routed.add(uid)

    node_runs: dict[str, NodeRun] = {}
    for position_index, node_id in enumerate(order, start=1):
        node = node_map[node_id]
        if node_id in reused:
            node_run = reused[node_id]
            node_run.definition_node_id = node_id
            node_run.position_index = position_index
        else:
            node_run = NodeRun(
                run_uid=run.uid,
                definition_node_id=node_id,
                node_type=node.type,
                name=node.type,
                position_index=position_index,
                status=NodeRunStatus.PENDING,
            )
            node_run_crud.insert(session, node_run)
        node_runs[node_id] = node_run
    session.flush()

    incoming: dict[str, dict[str, dict[str, Any] | list[dict[str, Any]]]] = defaultdict(dict)
    for target in order:
        for source, source_key, target_key in bindings[target]:
            source_run = node_runs[source]
            target_run = node_runs[target]
            reference: dict[str, Any] = {'source_uid': str(source_run.uid), 'source_k': source_key}
            if source in routed:
                reference['read_only'] = True
            existing = incoming[target].get(target_key)
            if existing is None:
                incoming[target][target_key] = reference
            elif isinstance(existing, list):
                existing.append(reference)
            else:
                incoming[target][target_key] = [existing, reference]
            dependency_crud.insert(
                session,
                NodeDependency(
                    run_uid=run.uid,
                    source_node_uid=source_run.uid,
                    target_node_uid=target_run.uid,
                    source_handle=source_key,
                    target_handle=target_key,
                ),
            )

    context = ExecutorContext(run=run, sample_name=sample_name, tool_definitions=dict(document.catalog or {}))
    effective_dir_index: dict[str, int] = {}
    for node_id in order:
        node_run = node_runs[node_id]
        parent_max = max((effective_dir_index[parent] for parent, _, _ in bindings[node_id]), default=0)
        if node_id in skipped:
            node_run.status = NodeRunStatus.SKIPPED
            node_run.track_progress = False
            node_run.end_time = utc_now()
            node_run.prepared_data = {'reused': False, 'fingerprint': new_fingerprints[node_id]}
            effective_dir_index[node_id] = parent_max
            continue
        if node_id in reused:
            parsed = parse_dir_index(Path(node_run.base_dir).name) if node_run.base_dir else None
            effective_dir_index[node_id] = parsed if parsed is not None else parent_max
            prepared_data = dict(node_run.prepared_data or {})
            kwargs = dict(prepared_data.get('kwargs') or {})
            if 'inputs' in kwargs:
                kwargs['inputs'] = incoming[node_id]
            prepared_data['kwargs'] = kwargs
            prepared_data['fingerprint'] = new_fingerprints[node_id]
            prepared_data['reused'] = True
            node_run.prepared_data = prepared_data
        else:
            suffix = node_numbered_dir_suffix(node_map[node_id], context, used_dir_names=used_dir_names)
            if suffix is not None:
                dir_index = parent_max + 1
                while dir_index in used_indices or f'{dir_index:02d}_{suffix}' in used_dir_names:
                    dir_index += 1
                used_indices.add(dir_index)
                used_dir_names.add(f'{dir_index:02d}_{suffix}')
                effective_dir_index[node_id] = dir_index
            else:
                dir_index = 0
                effective_dir_index[node_id] = parent_max

            prepared = prepare_node(
                node_map[node_id],
                incoming[node_id],
                dir_index,
                context,
                used_dir_names=used_dir_names,
            )
            if prepared.base_dir:
                used_dir_names.add(Path(prepared.base_dir).name)
            node_run.name = prepared.name
            node_run.track_progress = prepared.track_progress
            node_run.tool_uid = prepared.tool_uid
            node_run.base_dir = prepared.base_dir
            node_run.prepared_data = {
                'executor_name': node_run.node_type,
                'kwargs': prepared.kwargs,
                'fingerprint': new_fingerprints[node_id],
                'reused': False,
            }
            if guards[node_id]:
                node_run.prepared_data['branch_guard'] = {
                    str(node_runs[s].uid): sorted(values) for s, values in guards[node_id].items()
                }
            if node_id in merge_configs:
                node_run.prepared_data['merge_config_hash'] = merge_configs[node_id]
            active = [src for src, k, _ in bindings[node_id] if src not in skipped and decisions.get(src, k) == k]
            if all(src in reused for src in active):
                node_run.status = NodeRunStatus.READY

    if all(
        nr.status in {NodeRunStatus.SUCCEEDED, NodeRunStatus.SKIPPED} for nr in node_runs.values()
    ) and not run_crud.count_unsettled_children(session, run.uid):
        now = utc_now()
        run.status = RunStatus.SUCCEEDED
        run.settled = True
        run.start_time = run.start_time or now
        run.end_time = now

    reused_project_marks: set[str] = set()
    reused_sample_marks: set[str] = set()
    for node_run in reused.values():
        mark_name = str((node_run.prepared_data or {}).get('kwargs', {}).get('mark_name', '')).strip()
        if not mark_name:
            continue
        if not (node_run.tool_output and node_run.tool_output.result.get('file_path')):
            continue
        if node_run.node_type == 'project_mark':
            reused_project_marks.add(mark_name)
        elif node_run.node_type == 'sample_mark':
            reused_sample_marks.add(mark_name)

    session.flush()
    return CompileResult(
        stale_dirs=stale_dirs,
        stale_files=stale_files,
        reused_project_marks=reused_project_marks,
        reused_sample_marks=reused_sample_marks,
        reused_count=len(reused),
        executed_count=len(node_runs) - len(reused) - len(skipped),
        skipped_count=len(skipped),
    )


__all__ = ['CompileResult', 'WorkflowCompileError', 'compile_run']
