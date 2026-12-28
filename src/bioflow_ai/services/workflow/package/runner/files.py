"""Filesystem operations for node results, collections and archives."""

import bz2
import errno
import gzip
import lzma
import re
import shutil
import stat
import tarfile
import unicodedata
import zipfile
from pathlib import Path
from typing import Literal

_STREAMS = {'.gz': gzip.open, '.bz2': bz2.open, '.xz': lzma.open}
_TAR: dict[str, Literal['w', 'w:gz', 'w:bz2', 'w:xz']] = {
    '.tar': 'w',
    '.tar.gz': 'w:gz',
    '.tar.bz2': 'w:bz2',
    '.tar.xz': 'w:xz',
}


def segment(name: str) -> str:
    """Normalize generated directory names to platform path segments."""
    name = unicodedata.normalize('NFKC', name).lower()
    return re.sub(r'[^a-z0-9\u4e00-\u9fff._]+', '-', name).strip('._-') or 'untitled'


def relative(name: str) -> str:
    """Keep a path or glob beneath its parent."""
    path = Path(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name:
        msg = f'Expected a relative path without traversal: {name!r}'
        raise ValueError(msg)
    return name


def exists(path: Path) -> bool:
    """Accept an exact path or a prefix shared by index artifacts."""
    return path.exists() or (path.parent.is_dir() and any(p.name.startswith(path.name) for p in path.parent.iterdir()))


def _link(source: str, dest: str) -> None:
    path = Path(source)
    if path.resolve() != path:
        shutil.copy2(source, dest)
        return
    try:
        Path(dest).hardlink_to(path)
    except OSError as error:
        if error.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOTSUP}:
            raise
        shutil.copy2(source, dest)


def materialize(source: Path, dest: Path, *, isolate: bool) -> None:
    """Place a file or a directory tree at dest, copying external and marked inputs."""
    if dest.resolve().is_relative_to(source.resolve()):
        msg = f'Cannot copy {source} into itself'
        raise ValueError(msg)
    # A duplicate basename must never overwrite the contents of an earlier hardlink.
    if dest.is_file():
        dest.unlink()
    copy = shutil.copy2 if isolate else _link
    if source.is_dir():
        shutil.copytree(source, dest, copy_function=copy)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy(str(source), str(dest))


def publish(source: Path, folder: Path, *, isolate: bool) -> None:
    """Expose directory contents or one named file under a sample or item directory."""
    materialize(source, folder if source.is_dir() else folder / source.name, isolate=isolate)


def compress(source: Path, target: Path, fmt: str) -> None:
    """Archive a tree with its basename or compress a single file as a stream."""
    if fmt in _STREAMS:
        with source.open('rb') as src, _STREAMS[fmt](target, 'wb') as dst:
            shutil.copyfileobj(src, dst)
    elif fmt == '.zip':
        with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for path in source.rglob('*') if source.is_dir() else [source]:
                archive.write(path, path.relative_to(source.parent))
    else:
        with tarfile.open(target, _TAR[fmt]) as tar:
            tar.add(source, arcname=source.name)


def decompress(source: Path, folder: Path) -> Path:
    """Detect the input format and extract only within the node directory."""
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                relative(member.filename)
                if stat.S_ISLNK(member.external_attr >> 16):
                    msg = f'Unsupported ZIP symlink: {member.filename}'
                    raise ValueError(msg)
            archive.extractall(folder)  # noqa: S202 - paths and symlinks checked above
        return folder
    if tarfile.is_tarfile(source):
        with tarfile.open(source) as tar:
            tar.extractall(folder, filter='data')
        return folder
    with source.open('rb') as stream:
        magic = stream.read(6)
    for prefix, suffix in ((b'\x1f\x8b', '.gz'), (b'BZh', '.bz2'), (b'\xfd7zXZ\0', '.xz')):
        if magic.startswith(prefix):
            output = folder / relative(source.name.removesuffix(suffix))
            with _STREAMS[suffix](source, 'rb') as src, output.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            return output
    msg = f'Unknown compression format: {source}'
    raise ValueError(msg)
