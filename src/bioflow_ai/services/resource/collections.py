"""Materialized hardlink directory management for sample-mark collections."""

import contextlib
import errno
import os
import shutil
import uuid
from collections.abc import Iterable
from pathlib import Path

from bioflow_ai.core.config import get_settings
from bioflow_ai.utils.file.paths import to_safe_path_segment


def _storage_root() -> Path:
    return Path(get_settings().persistent.storage.STORAGE_PATH).absolute()


def project_collections_root(project_id: int) -> Path:
    """Return the root directory holding all materialized sample-mark collections for a project."""
    return _storage_root() / 'proj' / str(project_id) / 'collections'


def sample_collection_dir(project_id: int, mark_name: str) -> Path:
    """Return the materialized directory for one sample mark within a project."""
    cleaned = mark_name.strip()
    if not cleaned or cleaned in {'.', '..'} or '/' in cleaned or '\\' in cleaned:
        msg = f'Invalid mark_name for collection directory: {mark_name!r}'
        raise ValueError(msg)
    return project_collections_root(project_id) / cleaned


def sample_collection_entry_dir(
    project_id: int,
    mark_name: str,
    sample_name: str,
    *,
    sample_uid: uuid.UUID | str | None = None,
) -> Path:
    """Return the per-sample subdirectory inside a materialized sample-mark collection."""
    fallback = str(sample_uid) if sample_uid is not None else 'sample'
    segment = to_safe_path_segment(sample_name, fallback=fallback)
    return sample_collection_dir(project_id, mark_name) / segment


_MIN_COLLECTION_REL_PARTS = 2


def is_collection_path(path: Path) -> bool:
    """Return whether a host path is inside any project's materialized collections root."""
    try:
        resolved = path.resolve()
        proj_root = _storage_root().resolve() / 'proj'
        rel = resolved.relative_to(proj_root)
    except ValueError:
        return False
    return len(rel.parts) >= _MIN_COLLECTION_REL_PARTS and rel.parts[0].isdigit() and rel.parts[1] == 'collections'


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)


def _link_or_copy_file(src: Path, dst: Path) -> None:
    real_src = src.resolve(strict=True)
    try:
        os.link(real_src, dst)
    except OSError as error:
        if error.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOTSUP}:
            raise
        shutil.copy2(real_src, dst)


def sync_sample_collection_entry(
    project_id: int,
    mark_name: str,
    sample_name: str,
    source_path: Path | str,
    *,
    sample_uid: uuid.UUID | str | None = None,
) -> Path:
    """Clear and materialize one sample's marked output into ``collections/<mark_name>/<sample_name>/``."""
    src = Path(source_path).absolute()
    if not src.exists():
        raise FileNotFoundError(src)

    target_dir = sample_collection_entry_dir(project_id, mark_name, sample_name, sample_uid=sample_uid)
    if target_dir.exists() and src.resolve() == target_dir.resolve():
        return target_dir

    _remove_path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if src.is_file():
        _link_or_copy_file(src, target_dir / src.name)
    elif src.is_dir():
        for root, _, files in os.walk(src, followlinks=True):
            rel_root = Path(root).relative_to(src)
            dest_root = target_dir / rel_root
            dest_root.mkdir(parents=True, exist_ok=True)
            for file_name in files:
                _link_or_copy_file(Path(root) / file_name, dest_root / file_name)
    else:
        msg = f'Sample mark source is neither a file nor a directory: {src}'
        raise ValueError(msg)

    return target_dir


def remove_sample_collection_entry(
    project_id: int,
    mark_name: str,
    sample_name: str,
    *,
    sample_uid: uuid.UUID | str | None = None,
) -> None:
    """Remove one sample's directory from a collection and prune empty parent directories."""
    target_dir = sample_collection_entry_dir(project_id, mark_name, sample_name, sample_uid=sample_uid)
    _remove_path(target_dir)

    mark_dir = target_dir.parent
    with contextlib.suppress(OSError):
        mark_dir.rmdir()
    with contextlib.suppress(OSError):
        project_collections_root(project_id).rmdir()


def remove_sample_collection_entries(
    entries: Iterable[tuple[int, str, str, uuid.UUID | str | None]],
) -> None:
    """Remove multiple sample collection entries."""
    for project_id, mark_name, sample_name, sample_uid in entries:
        remove_sample_collection_entry(project_id, mark_name, sample_name, sample_uid=sample_uid)


def rename_sample_collection_entries(
    project_id: int,
    old_sample_name: str,
    new_sample_name: str,
    *,
    sample_uid: uuid.UUID | str | None = None,
) -> None:
    """Rename a sample's subdirectories across all materialized collections when a sample is renamed."""
    fallback = str(sample_uid) if sample_uid is not None else 'sample'
    old_segment = to_safe_path_segment(old_sample_name, fallback=fallback)
    new_segment = to_safe_path_segment(new_sample_name, fallback=fallback)
    if old_segment == new_segment:
        return

    collections_root = project_collections_root(project_id)
    if not collections_root.is_dir():
        return

    for mark_dir in collections_root.iterdir():
        if not mark_dir.is_dir():
            continue
        old_dir = mark_dir / old_segment
        if not old_dir.exists() and not old_dir.is_symlink():
            continue
        new_dir = mark_dir / new_segment
        _remove_path(new_dir)
        old_dir.rename(new_dir)


def collection_has_entries(collection_dir: Path) -> bool:
    """Return whether a materialized mark directory exists and has at least one non-empty sample folder."""
    if not collection_dir.is_dir():
        return False
    return any(child.is_dir() and any(child.iterdir()) for child in collection_dir.iterdir())
