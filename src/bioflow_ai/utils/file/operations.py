"""Reusable file and directory copy/hardlink helpers."""

import errno
import os
import shutil
from pathlib import Path

_HARDLINK_FALLBACK_ERRNOS = frozenset({errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOTSUP})


def remove_path(path: Path) -> None:
    """Remove a file, symlink, or directory tree if present."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.exists():
        shutil.rmtree(path)


def link_or_copy_file(src: Path, dst: Path) -> None:
    """Hardlink ``src`` to ``dst``, falling back to ``shutil.copy2`` on link restrictions."""
    real_src = src.resolve(strict=True)
    try:
        os.link(real_src, dst)
    except OSError as error:
        if error.errno not in _HARDLINK_FALLBACK_ERRNOS:
            raise
        shutil.copy2(real_src, dst)


def _ancestor_dir_ids(origin: Path, current: Path) -> set[tuple[int, int]]:
    ancestors: set[tuple[int, int]] = set()
    cursor = origin
    for part in (None, *current.relative_to(origin).parts):
        if part is not None:
            cursor = cursor / part
        st = cursor.stat()
        ancestors.add((st.st_dev, st.st_ino))
    return ancestors


def _copy_or_link_dir(origin: Path, dest: Path, *, hardlink: bool) -> Path:
    remove_path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for root, dirnames, files in os.walk(origin, followlinks=True):
        root_path = Path(root)
        ancestor_ids = _ancestor_dir_ids(origin, root_path)
        kept_dirs: list[str] = []
        for dir_name in dirnames:
            subdir = root_path / dir_name
            if subdir.is_symlink():
                try:
                    st = subdir.stat()
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) in ancestor_ids:
                    continue
            kept_dirs.append(dir_name)
        dirnames[:] = kept_dirs

        dest_root = dest / root_path.relative_to(origin)
        dest_root.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            src_file = root_path / file_name
            dst_file = dest_root / file_name
            if hardlink:
                link_or_copy_file(src_file, dst_file)
            else:
                shutil.copy2(src_file, dst_file)

    return dest


def copy_or_link_to_folder(origin: Path, output_folder: Path, *, hardlink: bool) -> Path:
    """Copy or hardlink a file or directory into ``output_folder`` under ``origin.name``."""
    if not origin.name:
        msg = f'Source path must have a non-empty name: {origin}'
        raise ValueError(msg)

    dest = output_folder / origin.name
    resolved_origin = origin.resolve(strict=True)
    resolved_output = output_folder.resolve()

    if dest.exists() and dest.resolve() == resolved_origin:
        return dest

    if origin.is_dir():
        if resolved_output.is_relative_to(resolved_origin):
            msg = f'Output folder {output_folder} cannot be inside source directory {origin}'
            raise ValueError(msg)
        return _copy_or_link_dir(origin, dest, hardlink=hardlink)

    if origin.is_file():
        remove_path(dest)
        if hardlink:
            link_or_copy_file(origin, dest)
        else:
            shutil.copy2(origin, dest)
        return dest

    msg = f'Source path is neither a regular file nor a directory: {origin}'
    raise ValueError(msg)
