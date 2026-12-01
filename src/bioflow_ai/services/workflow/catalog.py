"""Application services for workflow-template persistence and indexing."""

from collections.abc import Sequence
from uuid import UUID

from langchain_core.documents import Document
from sqlalchemy.orm import Session

import bioflow_ai.crud.workflow as workflow_crud
from bioflow_ai.core.config import get_settings
from bioflow_ai.crud import project_file_mapping as project_file_mapping_crud
from bioflow_ai.crud import user as user_crud
from bioflow_ai.crud.resource import sample as sample_crud
from bioflow_ai.crud.tools import tool as tool_crud
from bioflow_ai.llm.models import qwen3_embedding
from bioflow_ai.llm.vectorstores import MilvusVectorStore
from bioflow_ai.models.workflow import Workflow
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.schemas.workflow import WorkflowUpdate
from bioflow_ai.schemas.workflow_config import WorkflowType
from bioflow_ai.services._transaction import committing
from bioflow_ai.services.resource.collections import remove_sample_collection_entries
from bioflow_ai.utils.identifiers import UUIDLike

_WORKFLOW_NOT_FOUND = 'Workflow not found'
WORKFLOW_COLLECTION = 'WorkflowCollection'


class WorkflowCatalogError(Exception):
    """Base exception for workflow-catalog operations."""


class WorkflowCatalogNotFoundError(WorkflowCatalogError):
    """A requested workflow template does not exist."""


async def search_subgraphs(
    session: Session,
    query: str,
    user_id: int,
    *,
    include_private: bool = False,
    include_owned: bool = True,
    limit: int = 20,
) -> list[Workflow]:
    """Find accessible saved subgraphs by description-vector similarity."""
    return [
        workflow
        for workflow, _score in await search_workflows(
            session,
            query,
            user_id,
            include_private=include_private,
            include_owned=include_owned,
            wf_type=WorkflowType.SUBMODULE,
            limit=limit,
        )
    ]


def get_accessible_subgraph(session: Session, uid: UUIDLike, user_id: int) -> Workflow | None:
    """Return a single saved subgraph accessible to the active user, or None."""
    user = user_crud.get_by_id(session, user_id)
    if user is None or not user.is_active:
        return None
    items = workflow_crud.get_all_by_uid(
        session,
        [uid],
        user_id,
        include_private=user.role == UserRole.ADMIN,
        include_owned=user.role >= UserRole.MEMBER,
        wf_type=WorkflowType.SUBMODULE,
    )
    return items[0] if items else None


def workflow_tool_image_names(session: Session, workflows: Sequence[Workflow]) -> dict[UUID, list[str]]:
    """Map each workflow UID to the deduplicated names of tool images used by its tool nodes."""
    uids_by_workflow: dict[UUID, list[UUID]] = {}
    all_tool_uids: list[UUID] = []
    seen_global: set[UUID] = set()
    for workflow in workflows:
        wf_tool_uids: list[UUID] = []
        seen_wf: set[UUID] = set()
        for node in workflow.workflow.nodes:
            if node.type != 'tool':
                continue
            raw_uid = node.data.get('tool_uid')
            if not raw_uid:
                continue
            try:
                parsed = UUID(str(raw_uid))
            except ValueError:
                continue
            if parsed not in seen_wf:
                seen_wf.add(parsed)
                wf_tool_uids.append(parsed)
            if parsed not in seen_global:
                seen_global.add(parsed)
                all_tool_uids.append(parsed)
        uids_by_workflow[workflow.uid] = wf_tool_uids

    if not all_tool_uids:
        return {workflow.uid: [] for workflow in workflows}

    image_by_tool_uid = tool_crud.get_image_names_by_uids(session, all_tool_uids)
    return {
        workflow.uid: list(
            dict.fromkeys(image_by_tool_uid[uid] for uid in uids_by_workflow[workflow.uid] if uid in image_by_tool_uid)
        )
        for workflow in workflows
    }


async def search_workflows(
    session: Session,
    query: str,
    user_id: int,
    *,
    include_private: bool = False,
    include_owned: bool = True,
    wf_type: WorkflowType | None = None,
    limit: int = 20,
) -> list[tuple[Workflow, float]]:
    """Find accessible workflows and retain their vector relevance scores."""
    normalized_query = query.strip()
    if not normalized_query:
        return []
    filters = [f'wf_type == {int(wf_type)}'] if wf_type is not None else []
    if not include_private:
        filters.append(f'(public == true or owner_id == {user_id})' if include_owned else 'public == true')
    vectorstore = MilvusVectorStore(
        collection_name=WORKFLOW_COLLECTION,
        embedding_function=qwen3_embedding(),
        uri=get_settings().knowledge_base.MILVUS_URL,
        hybrid=True,
    )
    target = 'workflow subgraphs' if wf_type == WorkflowType.SUBMODULE else 'bioinformatics workflows'
    search_query = f'Instruct: Find saved {target} relevant to the requested function\nQuery:{normalized_query}'
    async with vectorstore:
        matches = await vectorstore.asimilarity_search_with_score(
            search_query,
            k=limit,
            filter_expression=' and '.join(filters),
            weights=(1.0, 0.0),
        )
    scores: dict[UUID, float] = {}
    for document, score in matches:
        try:
            uid = UUID(str(document.metadata['wf_uid']))
        except (KeyError, ValueError, TypeError):
            continue
        scores.setdefault(uid, score)
    workflows = workflow_crud.get_all_by_uid(
        session,
        list(scores),
        user_id,
        include_private=include_private,
        include_owned=include_owned,
        wf_type=wf_type,
    )
    return [(workflow, scores[workflow.uid]) for workflow in workflows]


async def create_workflow(session: Session, workflow: Workflow) -> Workflow:
    """Persist and index one workflow template."""
    with committing(session):
        workflow_crud.insert(session, workflow)
        await _index_workflow(workflow)
    session.refresh(workflow)
    return workflow


async def create_workflows(session: Session, workflows: Sequence[Workflow]) -> list[Workflow]:
    """Persist and index a batch before committing the database transaction."""
    with committing(session):
        saved_workflows = [workflow_crud.insert(session, workflow) for workflow in workflows]
        for workflow in saved_workflows:
            await _index_workflow(workflow)
    for workflow in saved_workflows:
        session.refresh(workflow)
    return saved_workflows


async def update_workflow(session: Session, uid: UUIDLike, data: WorkflowUpdate) -> Workflow:
    """Update a workflow and only recompute vectors when its description changes."""
    with committing(session):
        existing = workflow_crud.get(session, uid)
        if existing is None:
            raise WorkflowCatalogNotFoundError(_WORKFLOW_NOT_FOUND)
        description_changed = data.description is not None and data.description != existing.description
        metadata_changed = (data.name is not None and data.name != existing.name) or (
            data.public is not None and data.public != existing.public
        )
        workflow = workflow_crud.update(session, uid, data)
        if workflow is None:
            raise WorkflowCatalogNotFoundError(_WORKFLOW_NOT_FOUND)
        if description_changed:
            await _index_workflow(workflow, replace=True)
        elif metadata_changed:
            await _update_workflow_metadata(workflow)
    session.refresh(workflow)
    return workflow


async def delete_workflow(session: Session, uid: UUIDLike) -> None:
    """Delete a workflow and its vector projection before committing."""
    removed_collections: list[tuple[int, str, str, UUID]] = []
    with committing(session):
        workflow = workflow_crud.get(session, uid)
        if workflow is None:
            raise WorkflowCatalogNotFoundError(_WORKFLOW_NOT_FOUND)
        # Dynamic marks are owned by their producer workflow; drop them so the names can be reused.
        removed_collections = sample_crud.delete_dynamic_files_by_producer(session, workflow.uid)
        project_file_mapping_crud.delete_dynamic_by_producer(session, workflow.uid)
        workflow_crud.delete(session, uid)

        vectorstore = MilvusVectorStore(
            collection_name=WORKFLOW_COLLECTION,
            uri=get_settings().knowledge_base.MILVUS_URL,
            hybrid=True,
        )
        async with vectorstore:
            await vectorstore.adelete(filter_expression='wf_uid == {uid}', filter_params={'uid': str(workflow.uid)})
    remove_sample_collection_entries(removed_collections)


async def _index_workflow(workflow: Workflow, *, replace: bool = False) -> None:
    """Write the description before removing an existing projection."""
    vectorstore = MilvusVectorStore(
        collection_name=WORKFLOW_COLLECTION,
        embedding_function=qwen3_embedding(),
        uri=get_settings().knowledge_base.MILVUS_URL,
        hybrid=True,
    )
    document = Document(
        page_content=workflow.description,
        metadata={
            'wf_uid': str(workflow.uid),
            'name': workflow.name,
            'wf_type': int(workflow.wf_type),
            'owner_id': workflow.owner_id,
            'public': workflow.public,
        },
    )
    async with vectorstore:
        ids = await vectorstore.aadd_documents([document])
        if len(ids) != 1:
            message = 'Workflow vector insertion did not return exactly one ID'
            raise ValueError(message)
        if replace:
            new_ids = [int(value) for value in ids]
            try:
                await vectorstore.adelete(
                    filter_expression='wf_uid == {uid} and pk not in {ids}',
                    filter_params={'uid': str(workflow.uid), 'ids': new_ids},
                )
            except Exception:
                # Do not retain a duplicate if replacing the old projection fails.
                await vectorstore.adelete(
                    filter_expression='wf_uid == {uid} and pk in {ids}',
                    filter_params={'uid': str(workflow.uid), 'ids': new_ids},
                )
                raise


async def _update_workflow_metadata(workflow: Workflow) -> None:
    """Keep vector metadata current without embedding an unchanged description."""
    vectorstore = MilvusVectorStore(
        collection_name=WORKFLOW_COLLECTION,
        uri=get_settings().knowledge_base.MILVUS_URL,
        hybrid=True,
    )
    async with vectorstore:
        updated = await vectorstore.aupdate_metadata(
            {'name': workflow.name, 'public': workflow.public},
            filter_expression='wf_uid == {uid}',
            filter_params={'uid': str(workflow.uid)},
        )
    if not updated:
        # Recover a missing projection instead of leaving the workflow unsearchable.
        await _index_workflow(workflow)
