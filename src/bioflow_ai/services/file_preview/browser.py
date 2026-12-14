import asyncio
import mimetypes
from os import PathLike
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.responses import FileResponse, Response
from starlette.status import HTTP_304_NOT_MODIFIED, HTTP_413_CONTENT_TOO_LARGE

from bioflow_ai.schemas.workflow_run import OutputFileItem, OutputFileNode, OutputFolderItem

_TEXT_EXTENSIONS = {
    '.json',
    '.csv',
    '.tsv',
    '.fasta',
    '.fa',
    '.fastq',
    '.fq',
    '.vcf',
    '.bed',
    '.bedgraph',
    '.bdg',
    '.bg',
    '.wig',
    '.wiggle',
    '.gff',
    '.gff3',
    '.gtf',
    '.gtt',
    '.sam',
    '.dict',
    '.log',
    '.md',
    '.sh',
    '.yaml',
    '.yml',
    '.toml',
    '.ini',
    '.conf',
    '.r',
    '.pdb',
    '.ent',
    '.cif',
    '.mmcif',
}
_NEWICK_EXTENSIONS = {'.bionj', '.contree', '.dnd', '.newick', '.nwk', '.tre', '.tree', '.treefile', '.trees'}
_MSA_EXTENSIONS = {'.afa', '.aln', '.clustal', '.clw', '.msa', '.phy', '.phylip', '.sto', '.stockholm'}
_GFA_EXTENSIONS = {'.gfa', '.gfa1'}
_MAX_TEXT_BYTES = 10 * 1024 * 1024  # 10 MB
_MAX_STRUCTURED_TEXT_BYTES = 4 * 1024 * 1024  # 4 MiB
_MAX_GFA_BYTES = 8 * 1024 * 1024  # 8 MiB


type FileSystemPath = str | PathLike[str]


def _to_path(path: FileSystemPath) -> Path:
    return Path(str(path))


def _build_file_tree_sync(base_dir: Path, current_dir: Path) -> list[OutputFileNode]:
    """Recursively build a file tree from a directory."""
    nodes: list[OutputFileNode] = []
    try:
        entries = sorted(current_dir.iterdir(), key=lambda e: (e.is_file(), e.name))
    except PermissionError:
        return nodes

    for entry in entries:
        if entry.name == '.venv' and entry.is_dir():
            continue
        rel_path = str(entry.relative_to(base_dir))
        if entry.is_dir():
            children = _build_file_tree_sync(base_dir, entry)
            nodes.append(OutputFolderItem(path=rel_path, name=entry.name, children=children))
        else:
            nodes.append(OutputFileItem(path=rel_path, name=entry.name))

    return nodes


async def build_file_tree(base_dir: FileSystemPath, current_dir: FileSystemPath) -> list[OutputFileNode]:
    """Recursively build a file tree from a directory without blocking the event loop."""
    return await asyncio.to_thread(_build_file_tree_sync, _to_path(base_dir), _to_path(current_dir))


async def serve_file(file_path: FileSystemPath, *, inline: bool = False) -> Response:
    """Return an appropriate FastAPI Response for a file based on its MIME type.

    Text-based files (including bioinformatics formats) are read inline with
    format-specific limits: 4 MiB for Newick/MSA, 8 MiB for GFA, and 10 MiB
    for other text. Binary files (images, PDFs, etc.) are streamed via
    FileResponse.

    Args:
        file_path: Absolute path to the file. Must already be validated as safe.
        inline: Let browser viewers display binary files instead of downloading them.

    Returns:
        Response: FastAPI response with the file content and correct Content-Type.

    Raises:
        HTTPException: 413 if a text file exceeds its size limit.
    """
    file_path = _to_path(file_path)
    mime_type, _ = mimetypes.guess_type(file_path.name)
    suffix = file_path.suffix.lower()

    is_newick = suffix in _NEWICK_EXTENSIONS
    is_msa = suffix in _MSA_EXTENSIONS
    is_gfa = suffix in _GFA_EXTENSIONS
    is_structured_text = is_newick or is_msa or is_gfa
    is_text = is_structured_text or (
        (mime_type and mime_type.startswith('text/')) or suffix in _TEXT_EXTENSIONS or mime_type == 'application/json'
    )

    if is_text:
        size = await asyncio.to_thread(lambda: file_path.stat().st_size)
        if is_gfa:
            max_bytes, label = _MAX_GFA_BYTES, 'GFA file'
        elif is_newick:
            max_bytes, label = _MAX_STRUCTURED_TEXT_BYTES, 'Newick file'
        elif is_msa:
            max_bytes, label = _MAX_STRUCTURED_TEXT_BYTES, 'MSA file'
        else:
            max_bytes, label = _MAX_TEXT_BYTES, 'File'
        if size > max_bytes:
            raise HTTPException(
                HTTP_413_CONTENT_TOO_LARGE,
                f'{label} too large to preview ({size:,} bytes; limit {max_bytes:,}). Download the file instead.',
            )
        effective_mime = (mime_type or 'text/plain') + '; charset=utf-8'
        content = await asyncio.to_thread(file_path.read_bytes)
        return Response(content=content, media_type=effective_mime)

    stat_result = await asyncio.to_thread(file_path.stat)
    return FileResponse(
        path=str(file_path),
        media_type=mime_type or 'application/octet-stream',
        filename=file_path.name,
        stat_result=stat_result,
        content_disposition_type='inline' if inline else 'attachment',
    )


def _normalize_etag(tag: str) -> str:
    stripped = tag.strip()
    if stripped.startswith('W/'):
        return stripped[2:].strip()
    return stripped


def maybe_not_modified(request: Request, response: Response) -> Response:
    """Return HTTP 304 when the client's ``If-None-Match`` header matches the response ETag."""
    etag = response.headers.get('etag')
    if_none_match = request.headers.get('if-none-match')
    if not etag or not if_none_match:
        return response

    target = _normalize_etag(etag)
    matched = if_none_match.strip() == '*' or any(
        _normalize_etag(candidate) == target for candidate in if_none_match.split(',')
    )
    if not matched:
        return response

    headers = {
        key: response.headers[key]
        for key in ('etag', 'last-modified', 'cache-control', 'x-downstream-freshness')
        if key in response.headers
    }
    return Response(status_code=HTTP_304_NOT_MODIFIED, headers=headers)
