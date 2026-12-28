"""Review and transactional import of portable project workflow bundles."""

from base64 import b64encode
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.models.project import Project
from bioflow_ai.models.resource import BioDb
from bioflow_ai.models.tools import ToolDefine, ToolImage
from bioflow_ai.schemas.project import ProjectCreateProp
from bioflow_ai.schemas.project_workflow import ProjectWorkflowCreate
from bioflow_ai.schemas.workflow_package import (
    DatabaseBinding,
    DatabaseCandidate,
    ExportRequest,
    ExportReview,
    ExportSelection,
    ImportOptions,
    ImportResult,
    ImportReview,
    MissingToolsPayload,
    ProjectImportOptions,
    ProjectSnapshot,
    StaticTools,
    ThirdPartyTool,
)
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.projects import project as projects
from bioflow_ai.services.projects.workflows import stage_workflow
from bioflow_ai.services.workflow.package import archive, dependencies
from bioflow_ai.services.workflow.package.snapshot import build_snapshot, review_hash, reviewed_snapshot
from bioflow_ai.services.workflow.runs import WorkflowRunConflictError
from bioflow_ai.services.workflow.validation.resolution import project_draft_marks


def _warnings(snapshot: ProjectSnapshot) -> list[str]:
    warnings = []
    if snapshot.code:
        warnings.append('Review embedded CODE before running these workflows.')
    if snapshot.resources.input_requirements:
        warnings.append('Provide external inputs and reference resources before running.')
    return warnings


def inspect_project_export(session: Session, project_id: int, options: ExportSelection) -> ExportReview:
    """Review the exact upstream closure and the external inputs omitted from it."""
    snapshot = build_snapshot(session, project_id, options)
    return ExportReview(
        review_hash=review_hash(snapshot),
        project=snapshot.project,
        workflows=snapshot.workflows,
        execution_order=[row.uid for row in snapshot.workflows],
        mark_dependencies=dependencies.mark_dependencies(snapshot.workflows),
        prebuilt_tools=snapshot.tools.prebuilt_tools,
        custom_tools=snapshot.tools.custom_tools,
        resources=snapshot.resources,
        warnings=_warnings(snapshot),
    )


def build_portable_export_zip(session: Session, project_id: int, options: ExportRequest) -> tuple[str, bytes]:
    """Rebuild and compare the reviewed snapshot before emitting a download."""
    snapshot = reviewed_snapshot(session, project_id, options)
    return archive.content_disposition(snapshot.project.name), archive.pack_project(snapshot)


def _existing_tools(session: Session, snapshot: ProjectSnapshot) -> set[UUID]:
    return set(session.scalars(select(ToolDefine.uid).where(ToolDefine.uid.in_(snapshot.tools.tool_ports.keys()))))


def _review_custom(
    session: Session, snapshot: ProjectSnapshot, existing: set[UUID]
) -> tuple[list[ThirdPartyTool], MissingToolsPayload | None]:
    missing = [tool for tool in snapshot.tools.custom_tools if tool.uid not in existing]
    if not missing:
        return [], None
    required = {tool.image_uid for tool in missing}
    images = {image.uid: image for image in snapshot.images if image.uid in required}
    local = {
        uid: image.get_image()
        for uid, image in session.execute(select(ToolImage.uid, ToolImage.image))
        if image is not None
    }
    urls = set(local.values())
    review = []
    for tool in missing:
        image = images[tool.image_uid]
        review.append(
            ThirdPartyTool(tool=tool, image=image, image_exists=image.uid in local or image.image.get_image() in urls)
        )
    payload = StaticTools(custom_tools=missing, images=list(images.values()))
    return review, MissingToolsPayload(
        **dict(payload), zip_base64=b64encode(archive.pack_missing_tools(payload)).decode()
    )


def inspect_portable_import(session: Session, raw: bytes, project_id: int | None = None) -> ImportReview:
    """Resolve by UID and report all required interventions without registering anything."""
    digest, snapshot = archive.read_project(raw)
    existing = _existing_tools(session, snapshot)
    missing = [tool for tool in snapshot.tools.prebuilt_tools if tool.uid not in existing]
    third_party, payload = _review_custom(session, snapshot, existing)
    saved = project_draft_marks(session, project_id) if project_id is not None else set()
    conflicts = dependencies.mark_conflicts(session, project_id, snapshot.workflows, saved)
    blockers = []
    if missing:
        blockers.append('Install the missing official Prebuilt tools.')
    if third_party:
        blockers.append('Ask an administrator to review and register the missing custom tools.')
    if conflicts:
        blockers.append('Resolve conflicting Mark producers.')
    bindings = []
    if snapshot.resources.databases:
        candidates = [
            DatabaseCandidate.model_validate(db) for db in session.scalars(select(BioDb).order_by(BioDb.name))
        ]
        bindings = [
            DatabaseBinding(**dict(db), candidates=sorted(candidates, key=lambda item: item.name != db.name))
            for db in snapshot.resources.databases
        ]
        blockers.append('Bind every database to an existing target database.')
    try:
        snapshot.workflows = dependencies.order_workflows(
            snapshot.workflows, {row.uid for row in snapshot.workflows}, include_upstream=False
        )
    except ValueError as error:
        blockers.append(str(error))
    return ImportReview(
        package_hash=digest,
        project=snapshot.project,
        workflows=snapshot.workflows,
        tool_ports=snapshot.tools.tool_ports,
        reused_tools=sorted(existing),
        missing_prebuilt_tools=missing,
        third_party_tools=third_party,
        missing_tools_payload=payload,
        database_bindings=bindings,
        input_requirements=snapshot.resources.input_requirements,
        mark_dependencies=dependencies.mark_dependencies(snapshot.workflows),
        mark_conflicts=conflicts,
        blockers=blockers,
        warnings=_warnings(snapshot),
    )


def _prepare_import(session: Session, raw: bytes, options: ImportOptions) -> ProjectSnapshot:
    digest, snapshot = archive.read_project(raw)
    if digest != options.package_hash:
        msg = 'Package differs from the reviewed upload.'
        raise WorkflowRunConflictError(msg)
    if _existing_tools(session, snapshot) != snapshot.tools.tool_ports.keys():
        msg = 'Install all missing tools before importing.'
        raise WorkflowRunConflictError(msg)
    ids = set(options.database_bindings.values())
    required = {db.resource_ref for db in snapshot.resources.databases}
    if required != options.database_bindings.keys() or (
        ids and ids != set(session.scalars(select(BioDb.id).where(BioDb.id.in_(ids))))
    ):
        msg = 'Every database reference must bind to an existing target database.'
        raise ValueError(msg)
    dependencies.rebind(snapshot.workflows, options)
    snapshot.workflows = dependencies.order_workflows(
        snapshot.workflows, {row.uid for row in snapshot.workflows}, include_upstream=False
    )
    return snapshot


def _stage_workflows(session: Session, project_id: int, snapshot: ProjectSnapshot) -> ImportResult:
    rows = snapshot.workflows
    saved = project_draft_marks(session, project_id)
    if conflicts := dependencies.mark_conflicts(session, project_id, rows, saved):
        msg = f'Mark conflicts: {conflicts}'
        raise WorkflowRunConflictError(msg)
    draft_marks = saved | set(dependencies.producers(rows))
    uids = []
    for row in rows:
        data = ProjectWorkflowCreate.model_validate(row, from_attributes=True)
        created = stage_workflow(session, project_id, data, enabled=False, draft_marks=draft_marks)
        uids.append(created.uid)
    return ImportResult(project_id=project_id, workflow_uids=uids)


def commit_portable_import(session: Session, project_id: int, raw: bytes, options: ImportOptions) -> ImportResult:
    """Serialize imports into the same project and commit the whole batch once."""
    with committing(session):
        snapshot = _prepare_import(session, raw, options)
        session.get(Project, project_id, with_for_update=True)
        return _stage_workflows(session, project_id, snapshot)


def create_project_from_package(
    session: Session, owner_id: int, raw: bytes, options: ProjectImportOptions
) -> ImportResult:
    """Create one private project and all disabled workflows in a single transaction."""
    with committing(session):
        snapshot = _prepare_import(session, raw, options)
        data = ProjectCreateProp(
            name=options.name or snapshot.project.name,
            description=snapshot.project.description if options.description is None else options.description,
            public=False,
        )
        project = projects.stage_project(session, data, owner_id)
        result = _stage_workflows(session, project.id, snapshot)
    projects.create_project_storage(session, result.project_id)
    return result
