"""Versioned file collections used by the durable foreach coordinator."""

import hashlib
from pathlib import Path

import orjson

COLLECTION_VERSION = 1


def freeze_file_collection(*, folder_value: str, pattern: str, output_dir: str) -> Path:
    """Persist one deterministic glob snapshot for a directory."""
    folder = Path(folder_value).resolve(strict=True)
    if not folder.is_dir():
        message = f'Not a directory: {folder}'
        raise ValueError(message)
    candidate = Path(pattern)
    if candidate.is_absolute() or '..' in candidate.parts or '\\' in pattern:
        message = f'Pattern must stay inside the input directory: {pattern}'
        raise ValueError(message)
    matches: dict[str, Path] = {}
    for path in folder.glob(pattern):
        resolved = path.resolve()
        if path.is_symlink() or not resolved.is_relative_to(folder) or not resolved.is_file():
            continue
        relative = path.relative_to(folder).as_posix()
        matches[relative] = resolved
    if not matches:
        message = f'No files match {pattern!r} in {folder}'
        raise ValueError(message)
    items = [
        {
            'key': hashlib.sha256(relative.encode()).hexdigest()[:24],
            'name': Path(relative).name,
            'relative_path': relative,
            'path': str(matches[relative]),
        }
        for relative in sorted(matches)
    ]
    target = Path(output_dir).absolute()
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / 'collection.json'
    manifest.write_bytes(orjson.dumps({'version': COLLECTION_VERSION, 'items': items}))
    return manifest


def read_collection(path: str) -> list[dict[str, str]]:
    """Load the items of a manifest written by ``freeze_file_collection``."""
    return orjson.loads(Path(path).read_bytes())['items']
