"""Bounded, in-memory BFlow archives. Uploaded paths never reach the filesystem."""

import stat
import zlib
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

import orjson
from pydantic import TypeAdapter

from bioflow_ai.schemas.react_flow import WorkflowDefinition
from bioflow_ai.schemas.workflow_package import (
    Manifest,
    PackageResources,
    PackageTools,
    PackageWorkflow,
    ProjectSnapshot,
    StaticImage,
    StaticTools,
)
from bioflow_ai.services.workflow.package.dependencies import input_requirements, nodes
from bioflow_ai.services.workflow.package.snapshot import CODE_SUFFIX, check_content, normalize_graph
from bioflow_ai.utils.file.paths import attachment_header, to_safe_path_segment

MAX_UPLOAD = 16 * 1024 * 1024
_MAX_TOTAL = 64 * 1024 * 1024
_MAX_FILES = 2048
_MAX_DEPTH = 3
_MAX_RATIO = 200
_TOOLS = 'dependencies/tools.json'
_IMAGES = 'dependencies/images.json'
_RESOURCES = 'dependencies/resources.json'
_MANIFEST = 'manifest.json'
_CHECKSUMS = 'checksums.sha256'
_IMAGES_ADAPTER = TypeAdapter(list[StaticImage])


def content_disposition(project_name: str) -> str:
    """Use a safe project name for the ZIP download."""
    filename = to_safe_path_segment(project_name, max_bytes=220)
    return attachment_header(f'{filename}.bflow.zip', 'workflows.bflow.zip')


def checksums(files: dict[str, bytes]) -> bytes:
    """List payload digests relative to the manifest directory."""
    return ''.join(f'{sha256(files[name]).hexdigest()}  {name}\n' for name in sorted(files)).encode()


def package_hash(metadata: dict, files: dict[str, bytes]) -> str:
    """Hash the canonical manifest without its own digest and all payload checksums."""
    return sha256(orjson.dumps(metadata, option=orjson.OPT_SORT_KEYS) + b'\n' + checksums(files)).hexdigest()


def _pack(manifest: Manifest, files: dict[str, bytes]) -> bytes:
    manifest.package_hash = package_hash(manifest.model_dump(mode='json', exclude={'package_hash'}), files)
    files[_MANIFEST] = manifest.model_dump_json().encode()
    files[_CHECKSUMS] = checksums(files)
    if len(files) > _MAX_FILES or sum(map(len, files.values())) > _MAX_TOTAL:
        msg = 'Workflow package exceeds file count or size limit.'
        raise ValueError(msg)
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        for name, data in sorted(files.items()):
            # Highly repetitive but valid CODE must also pass our import ratio limit.
            method = ZIP_STORED if len(data) > _MAX_RATIO * len(zlib.compress(data, wbits=-15)) else ZIP_DEFLATED
            archive.writestr(name, data, compress_type=method)
    if stream.tell() > MAX_UPLOAD:
        msg = 'Workflow ZIP exceeds upload limit.'
        raise ValueError(msg)
    return stream.getvalue()


def pack_project(snapshot: ProjectSnapshot) -> bytes:
    """Serialize selected workflows, definitions and source files without any data files."""
    manifest = Manifest(
        format='bflow/v1',
        kind='portable',
        project=snapshot.project,
        execution_order=[row.uid for row in snapshot.workflows],
        package_hash='',
    )
    custom_images = {tool.image_uid for tool in snapshot.tools.custom_tools}
    return _pack(
        manifest,
        {
            'README.md': (
                b'# BioFlow AI workflows\n\nReview custom tools and code, bind databases and inputs, '
                b'then enable in manifest order.\n'
            ),
            _TOOLS: snapshot.tools.model_dump_json().encode(),
            _IMAGES: _IMAGES_ADAPTER.dump_json([image for image in snapshot.images if image.uid in custom_images]),
            _RESOURCES: snapshot.resources.model_dump_json().encode(),
            **{f'workflows/{row.uid}.json': row.model_dump_json().encode() for row in snapshot.workflows},
            **{name: source.encode() for name, source in snapshot.code.items()},
        },
    )


def pack_missing_tools(payload: StaticTools) -> bytes:
    """Return an administrator handoff containing no project metadata or workflows."""
    manifest = Manifest(format='bflow/v1', kind='missing-tools', project=None, execution_order=[], package_hash='')
    return _pack(
        manifest,
        {
            _TOOLS: payload.model_dump_json(exclude={'images'}).encode(),
            _IMAGES: _IMAGES_ADAPTER.dump_json(payload.images),
        },
    )


def _read_files(raw: bytes) -> dict[str, bytes]:
    if len(raw) > MAX_UPLOAD:
        msg = 'Workflow ZIP exceeds upload limit.'
        raise ValueError(msg)
    files = {}
    total = 0
    with ZipFile(BytesIO(raw)) as archive:
        if len(archive.infolist()) > _MAX_FILES:
            msg = 'Too many archive entries.'
            raise ValueError(msg)
        for info in archive.infolist():
            name = info.orig_filename
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or '..' in path.parts
                or str(path) != name
                or ':' in name
                or '\\' in name
                or not name.isprintable()
                or len(path.parts) > _MAX_DEPTH
                or name in files
                or stat.S_ISLNK(info.external_attr >> 16)
                or info.flag_bits & 1
                or info.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
            ):
                msg = 'Unsafe or duplicate ZIP entry.'
                raise ValueError(msg)
            total += info.file_size
            if total > _MAX_TOTAL or info.file_size > _MAX_RATIO * info.compress_size:
                msg = 'Uncompressed size or compression ratio exceeds limit.'
                raise ValueError(msg)
            files[name] = archive.read(info)
    return files


def unpack(raw: bytes) -> tuple[Manifest, dict[str, bytes]]:
    """Verify the exact file set, per-entry checksums and content digest."""
    try:
        files = _read_files(raw)
    except (BadZipFile, zlib.error, EOFError, NotImplementedError) as error:
        msg = 'Invalid ZIP archive.'
        raise ValueError(msg) from error
    if files.pop(_CHECKSUMS, None) != checksums(files) or _MANIFEST not in files:
        msg = 'Missing manifest or invalid ZIP checksums.'
        raise ValueError(msg)
    manifest = Manifest.model_validate_json(files.pop(_MANIFEST))
    if manifest.package_hash != package_hash(manifest.model_dump(mode='json', exclude={'package_hash'}), files):
        msg = 'Invalid package hash.'
        raise ValueError(msg)
    return manifest, files


def read_static_tools(raw: bytes) -> StaticTools:
    """Accept only the dedicated, reviewed tool handoff."""
    manifest, files = unpack(raw)
    if manifest.kind != 'missing-tools' or files.keys() != {_TOOLS, _IMAGES}:
        msg = 'Expected a missing-tools.bflow.zip package.'
        raise ValueError(msg)
    definitions = orjson.loads(files[_TOOLS])
    if not isinstance(definitions, dict) or definitions.keys() != {'custom_tools'}:
        msg = 'Invalid custom tool definitions.'
        raise ValueError(msg)
    payload = StaticTools.model_validate({**definitions, 'images': orjson.loads(files[_IMAGES])})
    check_content(payload.model_dump(mode='json'))
    return payload


def read_project(raw: bytes) -> tuple[str, ProjectSnapshot]:
    """Check references against the actual graphs and restore CODE for preview and commit."""
    manifest, files = unpack(raw)
    order = manifest.execution_order
    if manifest.kind != 'portable' or not manifest.project or not order or len(set(order)) != len(order):
        msg = 'Expected a portable project workflow package.'
        raise ValueError(msg)
    required = {'README.md', _TOOLS, _IMAGES, _RESOURCES, *(f'workflows/{uid}.json' for uid in order)}
    if not required.issubset(files):
        msg = 'Missing required workflow package files.'
        raise ValueError(msg)
    files.pop('README.md')
    tools = PackageTools.model_validate_json(files.pop(_TOOLS))
    images = _IMAGES_ADAPTER.validate_json(files.pop(_IMAGES))
    StaticTools(custom_tools=tools.custom_tools, images=images)
    resources = PackageResources.model_validate_json(files.pop(_RESOURCES))
    rows = []
    used_tools = set()
    databases = set()
    code = {}
    for uid in order:
        row = PackageWorkflow.model_validate_json(files.pop(f'workflows/{uid}.json'))
        if row.uid != uid:
            msg = 'Workflow UID does not match the manifest.'
            raise ValueError(msg)
        row.workflow = WorkflowDefinition.model_validate(row.workflow).model_dump(mode='json')
        normalize_graph(row.workflow)
        for kind, data in nodes(row.workflow):
            if kind == 'tool':
                used_tools.add(UUID(str(data['tool_uid'])))
            elif kind in CODE_SUFFIX:
                ref = data.pop('code_ref', None)
                if (
                    not isinstance(ref, str)
                    or not ref.startswith('code/')
                    or not ref.endswith(f'.{CODE_SUFFIX[kind]}')
                    or ref not in files
                    or 'code' in data
                ):
                    msg = 'Invalid CODE source reference.'
                    raise ValueError(msg)
                code[ref] = data['code'] = files.pop(ref).decode()
            elif kind == 'resource_db':
                if 'db_id' in data or not isinstance(data.get('resource_ref'), str):
                    msg = 'Packaged database nodes must use logical references.'
                    raise ValueError(msg)
                databases.add(data['resource_ref'])
        rows.append(row)
    declared = [tool.uid for tool in [*tools.prebuilt_tools, *tools.custom_tools]]
    expected_inputs = {(item.kind, item.ref, tuple(item.required_index)) for item in input_requirements(rows)}
    declared_inputs = {(item.kind, item.ref, tuple(item.required_index)) for item in resources.input_requirements}
    if (
        files
        or len(declared) != len(used_tools)
        or set(declared) != used_tools
        or tools.tool_ports.keys() != used_tools
        or databases != {item.resource_ref for item in resources.databases}
        or len(databases) != len(resources.databases)
        or declared_inputs != expected_inputs
    ):
        msg = 'Package contents do not match workflow dependencies.'
        raise ValueError(msg)
    snapshot = ProjectSnapshot(
        project=manifest.project, workflows=rows, tools=tools, images=images, resources=resources, code=code
    )
    check_content(snapshot.model_dump(mode='json'))
    return manifest.package_hash, snapshot
