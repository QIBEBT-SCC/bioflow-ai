from collections.abc import Sequence

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from bioflow_ai.models.workflow import Subgraph, WorkflowTemplate
from bioflow_ai.schemas.workflow_config import WorkflowType
from bioflow_ai.utils.identifiers import UUIDLike, as_uuid

type CatalogItem = Subgraph | WorkflowTemplate


def get(session: Session, uid: UUIDLike) -> CatalogItem | None:
    """Resolve a catalog ID without ever consulting project data."""
    key = as_uuid(uid)
    return session.get(WorkflowTemplate, key) or session.get(Subgraph, key)


def to_simple(workflow: CatalogItem) -> dict:
    """Return the list/search projection for one workflow."""
    interface = workflow.workflow.interface
    return {
        'uid': workflow.uid,
        'name': workflow.name,
        'owner_id': workflow.owner_id,
        'description': workflow.description,
        'execution_scope': workflow.execution_scope,
        'wf_type': workflow.wf_type,
        'inputs': [{'id': port.id, 'name': port.name, 'description': port.description} for port in interface.inputs]
        if interface is not None
        else [],
        'outputs': [{'id': port.id, 'name': port.name, 'description': port.description} for port in interface.outputs]
        if interface is not None
        else [],
    }


def _visible(
    wf_type: WorkflowType, user_id: int, *, include_private: bool, include_owned: bool
) -> tuple[type[Subgraph] | type[WorkflowTemplate], Select]:
    model = Subgraph if wf_type == WorkflowType.SUBMODULE else WorkflowTemplate
    stmt = select(model)
    if model is Subgraph and not include_private:
        stmt = stmt.where(or_(Subgraph.public, Subgraph.owner_id == user_id) if include_owned else Subgraph.public)
    return model, stmt


def get_all_by_uid(
    session: Session,
    uids: Sequence[UUIDLike],
    user_id: int,
    *,
    include_private: bool,
    include_owned: bool,
    wf_type: WorkflowType,
) -> list[CatalogItem]:
    """Hydrate search matches from authorized rows in relevance order."""
    model, stmt = _visible(wf_type, user_id, include_private=include_private, include_owned=include_owned)
    keys = list(dict.fromkeys(as_uuid(uid) for uid in uids))
    rows = {item.uid: item for item in session.scalars(stmt.where(model.uid.in_(keys)))}
    return [rows[key] for key in keys if key in rows]


def get_page(
    session: Session,
    limit: int,
    offset: int,
    user_id: int,
    *,
    wf_type: WorkflowType,
    include_private: bool,
    include_owned: bool,
    q: str = '',
) -> tuple[list[dict], int]:
    """Search one catalog by name or description."""
    model, stmt = _visible(wf_type, user_id, include_private=include_private, include_owned=include_owned)
    if query := q.strip():
        stmt = stmt.where(
            or_(model.name.icontains(query, autoescape=True), model.description.icontains(query, autoescape=True))
        )
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = session.scalars(stmt.order_by(model.create_time.desc(), model.uid.desc()).offset(offset).limit(limit))
    return [to_simple(row) for row in rows], total
