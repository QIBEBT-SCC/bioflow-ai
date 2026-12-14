"""Bio database service."""

import os
from pathlib import Path

from sqlalchemy.orm import Session

import bioflow_ai.crud.resource.bio_db as db_crud
from bioflow_ai.models.resource import BioDb
from bioflow_ai.schemas.resource import BioDbUpdate
from bioflow_ai.services._transaction import committing


class BioDbServiceError(ValueError):
    """Base error for biological-database application operations."""


class BioDbNotFoundError(BioDbServiceError):
    """Raised when a biological database entry does not exist."""


class BioDbConflictError(BioDbServiceError):
    """Raised when a biological database name already exists."""


class BioDbNameRequiredError(BioDbServiceError):
    """Raised when an entry has an empty database name."""


class BioDbPathRequiredError(BioDbServiceError):
    """Raised when an entry has an empty database path."""


_BYTE_STEP = 1024


def format_byte_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable size string."""
    size = float(max(0, num_bytes))
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if size < _BYTE_STEP or unit == 'TB':
            if unit == 'B':
                return f'{int(size)} B'
            return f'{size:.2f} {unit}'
        size /= _BYTE_STEP
    return f'{size:.2f} TB'


def dir_byte_size(path: Path) -> int:
    """Recursively compute total byte size of regular files under a file or directory."""
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def compute_path_size(path: Path) -> str | None:
    """Compute a human-readable size string for an existing file or directory."""
    try:
        resolved = path.expanduser()
        if not resolved.exists():
            return None
        return format_byte_size(dir_byte_size(resolved))
    except OSError:
        return None


def get_bio_db(session: Session, db_id: int) -> BioDb:
    """Return a biological database entry or raise a domain error."""
    bio_db = db_crud.get(session, db_id)
    if bio_db is None:
        raise BioDbNotFoundError
    return bio_db


def create_bio_db(session: Session, bio_db: BioDb) -> BioDb:
    """Create and commit a biological database entry."""
    bio_db.name = bio_db.name.strip()
    if not bio_db.name:
        raise BioDbNameRequiredError
    bio_db.path = bio_db.path.strip()
    if not bio_db.path:
        raise BioDbPathRequiredError
    if db_crud.get_by_name(session, bio_db.name) is not None:
        raise BioDbConflictError
    if bio_db.size is None:
        bio_db.size = compute_path_size(Path(bio_db.path))
    with committing(session):
        db_crud.insert(session, bio_db)
    session.refresh(bio_db)
    return bio_db


def update_bio_db(session: Session, db_id: int, data: BioDbUpdate) -> BioDb:
    """Apply a partial update and commit it.

    Blank strings clear optional fields, while name and path cannot be cleared.
    Changing the path recomputes the cached size.

    Raises:
        BioDbNotFoundError: The entry does not exist.
        BioDbNameRequiredError: The update clears the name.
        BioDbPathRequiredError: The update clears the path.
        BioDbConflictError: Another entry already uses the new name.
    """
    bio_db = get_bio_db(session, db_id)
    changes = {
        field: value.strip() or None if isinstance(value, str) else value
        for field, value in data.model_dump(exclude_unset=True).items()
    }
    if 'name' in changes:
        if changes['name'] is None:
            raise BioDbNameRequiredError
        existing = db_crud.get_by_name(session, changes['name'])
        if existing is not None and existing.id != db_id:
            raise BioDbConflictError

    if 'path' in changes:
        if changes['path'] is None:
            raise BioDbPathRequiredError
        if changes['path'] != bio_db.path:
            changes['size'] = compute_path_size(Path(changes['path']))

    with committing(session):
        db_crud.update(session, db_id, changes)
    session.refresh(bio_db)
    return bio_db


def delete_bio_db(session: Session, db_id: int) -> None:
    """Delete and commit a biological database entry."""
    with committing(session):
        if not db_crud.delete(session, db_id):
            raise BioDbNotFoundError
