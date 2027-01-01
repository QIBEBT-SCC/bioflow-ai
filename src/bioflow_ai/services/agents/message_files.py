"""Bind assistant Markdown destinations to project files and reopen only stored references."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from uuid import UUID

from markdown_it import MarkdownIt
from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.crud import agent as agent_crud
from bioflow_ai.crud import workflow_run as run_crud
from bioflow_ai.models.agent import AgentMessage, AgentRun, AgentSession
from bioflow_ai.models.downstream import DownstreamWorkflow
from bioflow_ai.models.execution import ExecutionBatch, ExecutionRunBinding, ProjectExecution
from bioflow_ai.models.workflow import WorkflowRun
from bioflow_ai.services.agents.artifacts import (
    PROJECT_DOCUMENTS,
    AgentArtifactConflictError,
    AgentArtifactNotFoundError,
    get_project_root,
    safe_regular_file,
)
from bioflow_ai.utils.identifiers import as_uuid

type Source = dict[str, Any]
_KINDS = {
    **dict.fromkeys(('.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff', '.svg'), 'image'),
    **dict.fromkeys(('.md', '.markdown'), 'markdown'),
    **dict.fromkeys(('.csv', '.tsv', '.parquet'), 'table'),
    **dict.fromkeys(('.txt', '.log', '.py', '.r', '.sh', '.yaml', '.yml', '.toml', '.ini', '.html', '.htm'), 'text'),
    '.pdf': 'pdf',
    '.json': 'json',
}


class _MessageMarkdown(MarkdownIt):
    def normalizeLink(self, url: str) -> str:  # noqa: N802
        # Keep the same destination as remark, including Unicode and explicit percent escapes.
        return url


def _links(text: str) -> Iterator[tuple[str, str]]:
    for block in _MessageMarkdown().parse(text):
        if block.type != 'inline':
            continue
        href = ''
        label = []
        for token in block.children or []:
            if token.type == 'image':
                yield str(token.attrGet('src') or ''), token.content
            elif token.type == 'link_open':
                href = str(token.attrGet('href') or '')
                label = []
            elif token.type == 'link_close':
                yield href, ''.join(label)
                href = ''
            elif href:
                label.append(token.content)


_LOCAL_SCHEMES = ('sandbox:', 'file://')
_VIRTUAL_ROOTS = (Path('/workspace/outputs'), Path('/workspace'), Path('/mnt/data'))


def _local_path(href: str) -> Path | None:
    value = unquote(href, errors='strict')
    lower = value.lower()
    for scheme in _LOCAL_SCHEMES:
        if lower.startswith(scheme):
            value = value[len(scheme) :]
            break
    if not value or any(c in value for c in (':', '#', '?', '\\', '\x00')):
        return None
    path = Path(value)
    if '..' in path.parts:
        return None
    if path.is_absolute():
        for virtual_root in _VIRTUAL_ROOTS:
            if path.is_relative_to(virtual_root):
                path = path.relative_to(virtual_root)
                break
        else:
            return None
    return path if path.parts else None


def _project_document(path: Path) -> bool:
    return (
        path.as_posix() in PROJECT_DOCUMENTS.values()
        or path.full_match('fixes/*/DIAGNOSIS.md')
        or path.full_match('edits/*/UPDATE.md')
    )


def _origins(session: Session, run: AgentRun, context: object, result: Source) -> Iterator[tuple[Path, Source]]:
    """Load only the workspaces and run generations used by this turn or its execution."""
    reports = {result.get('diagnosis_path'), result.get('update_path')}
    downstream = set()
    runs = set()
    if target := agent_crud.get_run_downstream_target(session, run.uid):
        downstream.add(target.downstream_workflow_uid)
    if uid := getattr(context, 'downstream_workflow_uid', None) or result.get('downstream_workflow_uid'):
        downstream.add(as_uuid(uid))
    if uid := getattr(context, 'source_run_uid', None):
        runs.add((as_uuid(uid), getattr(context, 'source_generation', None)))
    if execution_uid := getattr(context, 'execution_uid', None) or result.get('execution_uid'):
        execution = session.get(ProjectExecution, as_uuid(execution_uid))
        if execution and execution.session_uid == run.session_uid and execution.project_id == run.project_id:
            for source in execution.state_summary.get('file_sources', []):
                if uid := source.get('downstream_workflow_uid'):
                    downstream.add(as_uuid(uid))
                if uid := source.get('source_run_uid'):
                    runs.add((as_uuid(uid), source['generation']))
                reports.add(source.get('report_path'))
            bindings = (
                select(ExecutionRunBinding.workflow_run_uid, ExecutionRunBinding.generation)
                .join(ExecutionBatch)
                .where(ExecutionBatch.execution_uid == execution.uid)
            )
            runs.update((uid, generation) for uid, generation in session.execute(bindings))

    for name in (*PROJECT_DOCUMENTS.values(), *reports):
        if name and _project_document(Path(name)):
            yield Path(name), {'type': 'project'}
    if downstream:
        for wf in session.scalars(
            select(DownstreamWorkflow).where(
                DownstreamWorkflow.project_id == run.project_id, DownstreamWorkflow.uid.in_(downstream)
            )
        ):
            yield Path(wf.workspace_dir).resolve() / 'outputs', {'type': 'downstream', 'workflow_uid': str(wf.uid)}
    if runs:
        statement = select(WorkflowRun.uid, WorkflowRun.generation, WorkflowRun.base_dir).where(
            WorkflowRun.project_id == run.project_id, WorkflowRun.uid.in_([uid for uid, _ in runs])
        )
        for uid, generation, base in session.execute(statement):
            if (uid, generation) in runs:
                yield Path(base).resolve(), {'type': 'run', 'run_uid': str(uid), 'generation': generation}


def _candidate(root: Path, base: Path, source: Source, path: Path) -> Path | None:
    if source['type'] == 'project':
        return root / base if path in (base, Path(base.name)) else None
    if source['type'] == 'downstream':
        prefix = Path('downstream') / source['workflow_uid'] / 'outputs'
        if path.is_relative_to(prefix):
            return base / path.relative_to(prefix)
        if path.is_relative_to('outputs'):
            return base / path.relative_to('outputs')
        return None if path.parts[0] in {'downstream', 'runs'} else base / path
    if path.parts[0] == 'downstream':
        return None
    if path.parts[0] == 'runs':
        return root / path if (root / path).is_relative_to(base) else None
    return base / path


def file_references(session: Session, run: AgentRun, text: str, context: object, result: Source) -> list[Source]:
    """Bind each local href once, skipping missing, unsafe and ambiguous destinations."""
    if run.project_id is None or ('](' not in text and ']:' not in text):
        return []
    links = {}
    for href, label in _links(text):
        try:
            path = _local_path(href)
        except UnicodeError:
            continue
        if path:
            links.setdefault(href, (label, path))
    if not links:
        return []
    root = get_project_root(run.project_id)
    origins = list(_origins(session, run, context, result))
    refs = []
    for href, (label, path) in links.items():
        matches = {}
        for base, source in origins:
            candidate = _candidate(root, base, source, path)
            if candidate is None:
                continue
            try:
                file = safe_regular_file(root, candidate)
                matches[file] = (source, file.stat().st_size)
            except (AgentArtifactNotFoundError, OSError, ValueError):
                continue
        if len(matches) == 1:
            file, (source, size) = matches.popitem()
            refs.append(
                {
                    'type': 'file_ref',
                    'id': f'f{len(refs) + 1}',
                    'href': href,
                    'filename': file.name,
                    'label': label or file.name,
                    'kind': file_kind(file),
                    'size': size,
                    'source': {**source, 'path': file.relative_to(root).as_posix()},
                }
            )
    return refs


def file_kind(path: Path) -> str:
    """Classify supported previews by the actual file name."""
    return _KINDS.get(path.suffix.lower(), 'file')


def get_message_file(session: Session, project_id: int, message_uid: UUID, ref_id: str, owner_id: int | None) -> Path:
    """Revalidate a stored file against the current project, source and generation."""
    statement = (
        select(AgentMessage.parts)
        .join(AgentMessage.agent_session)
        .join(AgentMessage.run)
        .where(
            AgentMessage.uid == message_uid,
            AgentMessage.role == 'assistant',
            AgentSession.project_id == project_id,
            AgentRun.project_id == project_id,
        )
    )
    if owner_id is not None:
        statement = statement.where(AgentSession.owner_id == owner_id)
    parts = session.scalar(statement) or []
    source = next((p['source'] for p in parts if p['type'] == 'file_ref' and p['id'] == ref_id), None)
    if not source:
        raise AgentArtifactNotFoundError
    root = get_project_root(project_id)
    relative = Path(source['path'])
    path = root / relative
    if source['type'] == 'downstream':
        wf = session.get(DownstreamWorkflow, as_uuid(source['workflow_uid']))
        if (
            not wf
            or wf.project_id != project_id
            or not path.is_relative_to(Path(wf.workspace_dir).resolve() / 'outputs')
        ):
            raise AgentArtifactNotFoundError
    elif source['type'] == 'run':
        run = run_crud.get(session, as_uuid(source['run_uid']), defer_graph=True)
        if not run or run.project_id != project_id:
            raise AgentArtifactNotFoundError
        if run.generation != source['generation']:
            msg = 'This workflow was restarted. The original file is no longer available.'
            raise AgentArtifactConflictError(msg)
        if not path.is_relative_to(Path(run.base_dir).resolve()):
            raise AgentArtifactNotFoundError
    elif source['type'] != 'project' or not _project_document(relative):
        raise AgentArtifactNotFoundError
    return safe_regular_file(root, path)
