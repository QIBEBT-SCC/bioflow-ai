from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from starlette.status import HTTP_404_NOT_FOUND, HTTP_409_CONFLICT, HTTP_422_UNPROCESSABLE_CONTENT

import bioflow_ai.crud.resource.bio_db as db_crud
import bioflow_ai.crud.resource.sample as sample_crud
from bioflow_ai.core.auth import AdminDep, MemberDep, UserDep
from bioflow_ai.infrastructure.database import SessionDep
from bioflow_ai.models.resource import BioDb
from bioflow_ai.schemas.common import Paginated
from bioflow_ai.schemas.resource import (
    BioDbCreate,
    BioDbPublic,
    BioDbSimple,
    BioDbUpdate,
    SampleListItem,
)
from bioflow_ai.schemas.user_config import UserRole
from bioflow_ai.services.resource import bio_db as db_service

db_router = APIRouter()
sample_router = APIRouter()


# ── Bio DB endpoints ───────────────────────────────────────────────────────────


@db_router.post('')
def new_bio_db(
    bio_db_prop: BioDbCreate,
    session: SessionDep,
    _current_user: MemberDep,
) -> BioDbPublic:
    """Create a new bio database entry."""
    bio_db = BioDb(
        name=bio_db_prop.name,
        description=bio_db_prop.description,
        path=bio_db_prop.path,
        size=None,
        last_update=bio_db_prop.last_update,
    )
    try:
        return BioDbPublic.model_validate(db_service.create_bio_db(session, bio_db))
    except db_service.BioDbConflictError as error:
        raise HTTPException(HTTP_409_CONFLICT, 'name already exist') from error
    except db_service.BioDbNameRequiredError as error:
        raise HTTPException(HTTP_422_UNPROCESSABLE_CONTENT, 'name must not be empty') from error
    except db_service.BioDbPathRequiredError as error:
        raise HTTPException(HTTP_422_UNPROCESSABLE_CONTENT, 'path must not be empty') from error


@db_router.patch('/{db_id}')
def update_db(
    db_id: int,
    bio_db_update: BioDbUpdate,
    session: SessionDep,
    _current_user: AdminDep,
) -> BioDbPublic:
    """Update fields of a bio database entry; omitted fields stay unchanged."""
    try:
        return BioDbPublic.model_validate(db_service.update_bio_db(session, db_id, bio_db_update))
    except db_service.BioDbNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Bio database not found') from error
    except db_service.BioDbConflictError as error:
        raise HTTPException(HTTP_409_CONFLICT, 'name already exist') from error
    except db_service.BioDbPathRequiredError as error:
        raise HTTPException(HTTP_422_UNPROCESSABLE_CONTENT, 'path must not be empty') from error
    except db_service.BioDbNameRequiredError as error:
        raise HTTPException(HTTP_422_UNPROCESSABLE_CONTENT, 'name must not be empty') from error


@db_router.delete('/{db_id}')
async def delete_db(db_id: int, session: SessionDep, _current_user: AdminDep) -> None:
    """Delete a bio database entry by ID."""
    try:
        db_service.delete_bio_db(session, db_id)
    except db_service.BioDbNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Bio database not found') from error


@db_router.get('')
async def get_db_list(
    session: SessionDep,
    _current_user: UserDep,
    offset: int = 0,
    limit: Annotated[int, Query(le=20)] = 20,
) -> Paginated[BioDbSimple]:
    """Get a paginated list of all bio databases."""
    dbs, total = db_crud.get_page(session, limit, offset)
    return Paginated(
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + limit < total,
        data=[BioDbSimple.model_validate(db, from_attributes=True) for db in dbs],
    )


@db_router.get('/search')
async def get_dbs_by_name(
    session: SessionDep,
    _current_user: UserDep,
    name: str,
    offset: int = 0,
    limit: Annotated[int, Query(le=20)] = 20,
) -> Paginated[BioDbPublic]:
    """Search bio databases by name (fuzzy match)."""
    dbs, total = db_crud.get_page_by_name_fuzzy(session, name, limit, offset)
    return Paginated(
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + limit < total,
        data=dbs,
    )


@db_router.get('/{db_id}')
async def get_db(db_id: int, session: SessionDep, _current_user: UserDep) -> BioDbPublic:
    """Get a bio database entry by ID."""
    try:
        return BioDbPublic.model_validate(db_service.get_bio_db(session, db_id))
    except db_service.BioDbNotFoundError as error:
        raise HTTPException(HTTP_404_NOT_FOUND, 'Bio database not found') from error


# ── Sample endpoints ───────────────────────────────────────────────────────────


@sample_router.get('')
async def get_all_user_samples(
    session: SessionDep,
    current_user: UserDep,
    offset: int = 0,
    limit: Annotated[int, Query(le=100)] = 20,
) -> Paginated[SampleListItem]:
    """Get all samples owned by the current user (across all projects)."""
    owner_id = current_user.id if current_user.role == UserRole.MEMBER else None
    samples, total = sample_crud.get_page_by_user(
        session,
        owner_id,
        limit,
        offset,
        public_only=current_user.role == UserRole.VISITOR,
    )
    return Paginated(
        total=total,
        offset=offset,
        limit=limit,
        has_more=offset + limit < total,
        data=samples,
    )
