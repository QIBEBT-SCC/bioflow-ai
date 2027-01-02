"""Render tool commands and resolve writable workspaces and read-only inputs."""

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import container  # noqa: TID252
from .files import exists, relative  # noqa: TID252
from .formatting import PartialFormatter, render_template  # noqa: TID252

OUTPUT = '/data/output'


@dataclass
class Workspace:
    path: Path
    run_uid: str
    mounts: dict[str, Path]
    allowed_roots: set[Path]
    continued: bool = False

    def check(self, paths: list[Path]) -> None:
        """Check the effective mount trees, including symlinks within writable inputs."""
        scanned = []
        for path in sorted(set(paths), key=lambda p: len(p.parts)):
            resolved = path.resolve(strict=True)
            if not any(resolved.is_relative_to(root) for root in self.allowed_roots):
                msg = f'Pass-through path escapes managed storage: {path}'
                raise ValueError(msg)
            if path.is_dir() and not any(path.is_relative_to(root) for root in scanned):
                scanned.append(path)
                for link in path.rglob('*'):
                    if link.is_symlink() and not any(
                        link.resolve(strict=True).is_relative_to(r) for r in self.allowed_roots
                    ):
                        msg = f'External symlink in pass-through data: {link}'
                        raise ValueError(msg)


@dataclass(frozen=True)
class Value:
    """One edge value. Path adapters preserve the producer and its copy policy."""

    value: Path | str
    sample: str = ''
    origin: Path | None = None
    isolate: bool = False
    workspace: Workspace | None = None
    parameter: str = ''

    @property
    def path(self) -> Path:
        """Require a file or directory handle rather than literal text."""
        if not isinstance(self.value, Path):
            msg = f'Expected a file or directory, got {self.value!r}'
            raise TypeError(msg)
        return self.value


type Inputs = dict[str, list[Value]]


@dataclass
class ToolOutput:
    result: dict[str, Value] = field(default_factory=dict)
    reports: dict[str, Value] = field(default_factory=dict)
    log: Value | None = None
    workspace: Workspace | None = None
    selected_case: str | None = None

    def get(self, handle: str) -> Value:
        """Resolve a public result, log or report by name."""
        if handle == 'log' and self.log:
            return self.log
        return self.reports[handle] if handle in self.reports else self.result[handle]


def prefix(names: list[str]) -> str:
    """Derive the common sample name from tagged inputs."""
    return os.path.commonprefix([name for name in names if name]).rstrip('.-_rR')


def _workspace(bindings: list[tuple[dict, Value]], directory: Path, run_uid: str, managed_root: Path) -> Workspace:
    parent = None
    roots = {managed_root}
    for file, value in bindings:
        if not value.origin or not isinstance(value.value, Path) or not value.value.exists():
            msg = f'Pass-through requires a workflow-produced copy of {value.value}. Use copy2folder first.'
            raise ValueError(msg)
        roots.add(value.origin)
        if ws := value.workspace:
            roots.update(ws.allowed_roots)
            if value.path.resolve().is_relative_to(ws.path) or file['mount_path'] == OUTPUT:
                if ws.run_uid != run_uid or ws.continued or (parent and parent is not ws):
                    msg = 'Pass-through requires one unbranched workspace in the current run'
                    raise ValueError(msg)
                parent = ws
    if parent:
        parent.continued = True
        return Workspace(parent.path, run_uid, parent.mounts.copy(), roots)
    return Workspace(directory, run_uid, {OUTPUT: directory}, roots)


def _bind_writable(ws: Workspace, host: Path, target: str) -> str:
    host = host.resolve(strict=True)
    for mount, source in sorted(ws.mounts.items(), key=lambda pair: len(pair[1].parts), reverse=True):
        if host.is_relative_to(source):
            return str(PurePosixPath(mount) / host.relative_to(source))
    if target in ws.mounts or not target.startswith('/data/') or '..' in PurePosixPath(target).parts:
        msg = f'Invalid or conflicting pass-through mount: {target}'
        raise ValueError(msg)
    ws.mounts[target] = host if host.is_dir() else host.parent
    return target if host.is_dir() else f'{target}/{host.name}'


def _read_mounts(inputs: list[tuple[dict, Value]], mounts: container.Mounts, values: dict[str, str]) -> None:
    groups = defaultdict(dict)
    for file, value in inputs:
        manifest = None
        if value.origin and isinstance(value.value, str) and value.value.startswith('mountlist:'):
            manifest = json.loads(Path(value.value.removeprefix('mountlist:')).read_bytes())
            host = Path(manifest['root_dir'])
            if manifest['type'] != 'mount_dir_list' or host != value.origin / 'mount_root':
                msg = f'Invalid mount list: {value.value}'
                raise ValueError(msg)
        else:
            host = value.path
        if not exists(host):
            raise FileNotFoundError(host)
        source = host if host.is_dir() else host.parent
        groups[file['mount_path']].setdefault(source, []).append((file['name'], host, manifest))

    for target, sources in groups.items():
        for source, entries in sources.items():
            actual = target if len(sources) == 1 else f'{target}/{source.name}'
            index = 0
            while actual in mounts and len(sources) > 1:
                index += 1
                actual = f'{target}/{source.name}_{index}'
            if actual in mounts:
                msg = f'Conflicting mount: {actual}'
                raise ValueError(msg)
            mounts[actual] = (source, False)
            for name, host, manifest in entries:
                values[name] = str(PurePosixPath(actual) / host.relative_to(source))
                if manifest:
                    for entry in manifest['entries']:
                        sub = relative(entry['mount_name'])
                        child = Path(entry['source_path']).resolve(strict=True)
                        nested = f'{actual}/{sub}'
                        if nested in mounts and mounts[nested] != (child, False):
                            msg = f'Conflicting mount-list target: {nested}'
                            raise ValueError(msg)
                        (source / sub).mkdir(parents=True, exist_ok=True)
                        mounts[nested] = (child, False)


def execute_tool(
    tool: dict,
    image: str,
    params: str | None,
    inputs: Inputs,
    directory: Path,
    sample: str,
    runtime: str,
    run_uid: str,
    managed_root: Path,
) -> ToolOutput:
    """Run one embedded definition and publish paths at their effective container bindings."""
    paths: dict[str, Path | None] = {}
    values = {}
    shared = []
    ordinary = []
    names = []
    outputs = []
    for file in tool['file_mounts']:
        name = file['name']
        if file['file_type'] == 'OUTPUT':
            outputs.append(file)
            continue
        (value,) = inputs[name]
        paths[name] = None
        if file['file_path'].startswith('value:'):
            values[name] = str(value.value)
            continue
        names.append(value.sample)
        if isinstance(value.value, Path):
            paths[name] = value.path
        if file['file_path'].startswith('passthrough:'):
            shared.append((file, value))
        else:
            ordinary.append((file, value))

    if shared and tool['tool_type'] != 1:
        msg = 'Pass-through inputs require tool_type=1'
        raise ValueError(msg)
    ws = _workspace(shared, directory, run_uid, managed_root) if tool['tool_type'] == 1 else None
    root = ws.path if ws else directory
    sample = prefix(names) or sample
    values.update(output_dir=OUTPUT, sample_name=sample)
    output = ToolOutput(workspace=ws)
    required = []
    writable = ws.mounts if ws else {OUTPUT: root}
    if ws:
        for file, value in shared:
            name = file['name']
            values[name] = _bind_writable(ws, value.path, file['mount_path'])
            output.result[name] = Value(value.path, sample, value.origin, workspace=ws)
            required.append(value.path)
        ws.check([*writable.values(), *required])

    formatter = PartialFormatter(input_paths=paths, strict=True)
    mounts: container.Mounts = {target: (path, True) for target, path in writable.items()}
    _read_mounts(ordinary, mounts, values)
    for file in outputs:
        target = file['mount_path']
        if target not in mounts:
            mounts[target] = (root, True)
            writable[target] = root
    targets = sorted(mounts, key=lambda key: len(PurePosixPath(key).parts), reverse=True)
    output.result['workdir'] = Value(root, sample, managed_root, workspace=ws)
    for file in outputs:
        name = file['name']
        template = file['file_path']
        if file['is_log'] and root != directory and '{log}' in tool['command_template']:
            template = '{output_dir}/' + directory.name + '.log'
        path = PurePosixPath(formatter.format(template, output_dir=file['mount_path'], sample_name=sample))
        if '..' in path.parts or not path.is_relative_to(file['mount_path']):
            msg = f'Output escapes declared mount: {path}'
            raise ValueError(msg)
        target = next(key for key in targets if path.is_relative_to(key))
        source, writable_target = mounts[target]
        if not writable_target:
            msg = f'Output is hidden by a read-only input: {path}'
            raise ValueError(msg)
        host = source / path.relative_to(target)
        origin = next(r for r in ws.allowed_roots if host.is_relative_to(r)) if ws else managed_root
        result = Value(host, sample, origin, workspace=ws)
        values[name] = str(path)
        if file['is_log']:
            values['log'] = str(path)
            output.log = result
        elif file['is_report']:
            output.reports[name] = result
        else:
            output.result[name] = result
        if file['is_required']:
            required.append(host)
    templates = {f['name']: f['file_path'] for f in tool['file_mounts'] if f['file_type'] == 'INPUT'}
    template = render_template(
        tool['command_template'],
        tool['dynamic_params'],
        tool['immutable_static_params'],
        tool['modifiable_static_params'] if params is None else params,
        templates,
    )
    command = PartialFormatter(input_paths=paths).format(template, **values)
    container.run(runtime, image, mounts, OUTPUT, command, directory / 'console.log')
    if missing := [str(path) for path in required if not exists(path)]:
        msg = f'Missing required tool outputs: {missing}'
        raise RuntimeError(msg)
    if ws:
        ws.check(list(writable.values()))
    return output
