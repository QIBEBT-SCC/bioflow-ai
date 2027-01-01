"""Execution of resource, processor, CODE and tool nodes."""

import json
import logging
import shlex
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from . import branch_semantics, container, files  # noqa: TID252
from .mounts import Inputs, ToolOutput, Value, execute_tool, prefix  # noqa: TID252

logger = logging.getLogger(__name__)

_MAX_TEXT = 5 * 1024 * 1024


@dataclass
class Project:
    bundle: Path
    output: Path
    runtime: str
    tools: dict[str, dict]
    images: dict[str, str]
    resources: dict
    resource_dir: Path
    sample_dir: Path
    samples: dict[str, dict[str, str]]
    marks: dict[tuple[str, str], Value] = field(default_factory=dict)
    internal_marks: set[str] = field(default_factory=set)

    def local(self, raw: str, *, sample_file: bool = False, index: bool = False) -> Path:
        """Resolve local inputs relative to their configuration, allowing index prefixes."""
        if not raw:
            msg = 'Empty resource path'
            raise ValueError(msg)
        path = ((self.sample_dir if sample_file else self.resource_dir) / Path(raw).expanduser()).resolve()
        if not (files.exists(path) if index else path.exists()):
            raise FileNotFoundError(path)
        return path

    def collection(self, mark: str) -> Path:
        """Require at least one materialized sample, reporting partial coverage."""
        root = self.output / 'collections' / mark
        covered = [name for name in self.samples if (root / name).is_dir() and any((root / name).iterdir())]
        logger.info('Collection %s: %d/%d samples %s', mark, len(covered), len(self.samples), covered)
        if not covered:
            msg = f'No sample has an output for mark {mark}'
            raise FileNotFoundError(msg)
        return root

    def external(self, ref: str, sample: str) -> Path:
        """Load the scoped file binding from its configuration file."""
        scope, key = ref.split(':', 1)
        if scope == 'proj':
            return self.local(self.resources['project_files'][key])
        return self.local(self.samples[sample][ref if key == 'sample_name' else key], sample_file=True)

    def metadata(self, sample: str, key: str) -> str:
        """Use the explicit metadata column when a file tag has the same name."""
        row = self.samples[sample]
        text = row.get(f'metadata:{key}', row.get(key))
        if not text:
            msg = f'Missing metadata {key!r} for {sample}'
            raise ValueError(msg)
        return text


@dataclass
class Run:
    project: Project
    managed_root: Path
    sample: str
    item_name: str = ''
    run_uid: str = field(default_factory=lambda: uuid4().hex)

    def resource(self, ref: str, name: str) -> Value:
        """Resolve a scoped Mark before consulting external file bindings."""
        scope, key = ref.split(':', 1)
        sample_file = scope == 'sample'
        if sample_file and not self.sample:
            msg = f'No current sample for {ref}'
            raise ValueError(msg)
        if marked := self.project.marks.get((self.sample if sample_file else '', key)):
            return replace(marked, sample=name, workspace=None, isolate=True)
        if ref in self.project.internal_marks:
            msg = f'Internal mark {ref} was not produced for {self.sample or "project"}'
            raise FileNotFoundError(msg)
        return Value(self.project.external(ref, self.sample), name, isolate=True)

    def mark(self, kind: str, key: str, value: Value) -> None:
        """Remember the actual producer root even when the file came through an adapter."""
        if bool(self.sample) != (kind == 'sample_mark'):
            msg = f'Invalid execution scope for {kind}'
            raise ValueError(msg)
        if not files.exists(value.path):
            raise FileNotFoundError(value.path)
        if (self.sample, key) in self.project.marks:
            msg = f'Multiple active producers for mark {key}'
            raise ValueError(msg)
        self.project.marks[self.sample, key] = value
        if self.sample:
            folder = self.project.output / 'collections' / key / self.sample
            files.publish(value.path, folder, isolate=value.isolate)
        logger.info('%s %s -> %s', kind, key, value.path)


def _code(run: Run, kind: str, data: dict, inputs: Inputs, directory: Path) -> ToolOutput:
    language = kind.removeprefix('code_').lower()
    image = run.project.resources['code_images'][language]
    commands = {
        'bash': ['bash', '/workspace/script.sh'],
        'r': ['Rscript', '--vanilla', '/workspace/script.R'],
        'python': ['uv', 'run', '--no-project'],
    }
    args = commands[language]
    if language == 'python':
        for dep in dict.fromkeys(['click', 'loguru', *data.get('dependencies', [])]):
            args.extend(['--with', dep])
        args.append('/workspace/main.py')
    shutil.copyfile(run.project.bundle / data['code_ref'], directory / Path(args[-1]).name)
    (directory / 'output').mkdir()
    mounts: container.Mounts = {'/workspace': (directory, True)}
    names = []
    seen = set()
    for handle in ('input_files', 'input_values'):
        for i, value in enumerate(inputs.get(handle, []), 1):
            param = value.parameter
            if not param.startswith('-') or param in seen:
                msg = f'Expected a unique bind_param option, got {param!r}'
                raise ValueError(msg)
            seen.add(param)
            names.append(value.sample)
            if handle == 'input_files':
                path = value.path.resolve(strict=True)
                suffix = ''.join(path.suffixes) if path.is_file() else ''
                arg = f'/input_{i:03d}{suffix}'
                mounts[arg] = (path, False)
            else:
                arg = str(value.value)
            args.extend([param, arg])
    log = directory / '11_run.log'
    container.run(run.project.runtime, image, mounts, '/workspace', shlex.join(args), log)
    name = prefix(names)
    return ToolOutput(
        {'output_folder': Value(directory / 'output', name, run.managed_root)},
        log=Value(log, name, run.managed_root),
    )


def _mount_list(dirs: list[Value], directory: Path) -> Value:
    root = directory / 'mount_root'
    root.mkdir()
    entries = []
    for i, value in enumerate(dirs, 1):
        if not value.path.is_dir() or value.workspace:
            msg = f'Expected a directory outside pass-through workspaces: {value.path}'
            raise ValueError(msg)
        entries.append({'mount_name': f'{i:03d}_{files.segment(value.path.name)}', 'source_path': str(value.path)})
    manifest = directory / 'mount_manifest.json'
    manifest.write_text(
        json.dumps(
            {
                'version': 1,
                'type': 'mount_dir_list',
                'root_dir': str(root),
                'entries': entries,
            }
        ),
        encoding='utf-8',
    )
    return Value(f'mountlist:{manifest}', prefix([v.sample for v in dirs]), origin=directory)


def genome(project: Project, key: str, handles: set[str]) -> ToolOutput:
    """Resolve the configured local assembly, annotations and index handles."""
    mapping = project.resources['genomes'][key]
    return ToolOutput(
        {
            handle: Value(project.local(mapping[handle], index=handle.endswith('_index')), isolate=True)
            for handle in handles
        }
    )


def execute(run: Run, kind: str, data: dict, inputs: Inputs, directory: Path, handles: set[str]) -> ToolOutput:
    """Execute one node with resolved input handles."""
    project = run.project

    def one(key: str) -> Value:
        (value,) = inputs[key]
        return value

    def produced(handle: str, path: Path, sample: str = '') -> ToolOutput:
        return ToolOutput({handle: Value(path, sample, run.managed_root)})

    match kind:
        case 'switch':
            value = one('path')
            if not value.path.exists():
                raise FileNotFoundError(value.path)
            raw = str(one('value').value) if data['rule']['kind'] == 'value' else None
            decision = branch_semantics.evaluate_rule_switch(data, folder=value.path, raw_value=raw)
            selected = decision['selected_case']
            logger.info('Switch selected %s', selected)
            return ToolOutput({selected: value}, selected_case=selected)
        case 'merge':
            value = one('candidates')
            path = value.path
            if not path.exists():
                raise FileNotFoundError(path)
            expected = data.get('output_kind', 'any')
            if (expected == 'file' and not path.is_file()) or (expected == 'directory' and not path.is_dir()):
                msg = f'Merge expected {expected}: {path}'
                raise ValueError(msg)
            return ToolOutput({'path': value})
        case 'tool':
            tool = project.tools[data['tool_uid']]
            return execute_tool(
                tool,
                project.images[tool['image_uid']],
                data.get('modifiable_params'),
                inputs,
                directory,
                run.item_name or run.sample,
                project.runtime,
                run.run_uid,
                run.managed_root,
            )
        case 'code_python' | 'code_bash' | 'code_R':
            return _code(run, kind, data, inputs, directory)
        case 'resource_file' | 'resource_sequence':
            tags = [ref.split(':', 1)[1] for ref in data.values()]
            tag = tags[0] if kind == 'resource_file' else prefix(tags)
            name = f'{run.sample}_{tag}' if run.sample and tag else run.sample
            return ToolOutput({key: run.resource(ref, name) for key, ref in data.items()})
        case 'resource_text_file':
            path = directory / files.relative(data['file_name'])
            path.write_text(data['content'], encoding='utf-8')
            return produced('file_path', path)
        case 'value_string':
            text = data['value']
            if text.startswith('sample:'):
                text = project.metadata(run.sample, text.removeprefix('sample:'))
            return ToolOutput({'value': Value(text)})
        case 'resource_db':
            db = project.resources['databases'][data['resource_ref']]
            return ToolOutput({'file_path': Value(project.local(db), isolate=True)})
        case 'resource_GRCh38' | 'resource_GRCm39' | 'resource_ncbi_genome':
            key = kind.removeprefix('resource_')
            if kind == 'resource_ncbi_genome':
                key = str(one('ncbi_tax_id' if 'ncbi_tax_id' in inputs else 'species_name').value)
            return genome(project, key, handles.union(data.get('required_index', [])))
        case 'sample_mark' | 'project_mark':
            if inputs.get('file'):
                run.mark(kind, data['mark_name'], one('file'))
            return ToolOutput()
        case 'resource_sample_mark_collection':
            if run.sample:
                msg = 'Sample mark collections require a project-level workflow'
                raise ValueError(msg)
            return ToolOutput({'folder_path': Value(project.collection(data['mark_name']), isolate=True)})
        case 'bind_param':
            return ToolOutput({'file_with_param': replace(one('file'), parameter=data['parameter'])})
        case 'join_path':
            base = one('base_path')
            return ToolOutput({'path': replace(base, value=base.path / files.relative(data['relative_path']))})
        case 'select_file_in_folder' | 'read_file_content':
            folder = one('folder_path')
            pattern = files.relative(data['file_name'])
            matches = sorted(p for p in folder.path.glob(pattern) if kind == 'select_file_in_folder' or p.is_file())
            if not matches:
                raise FileNotFoundError(folder.path / pattern)
            path = matches[0]
            if kind == 'select_file_in_folder':
                return ToolOutput({'file_path': replace(folder, value=path)})
            with path.open('rb') as stream:
                content = stream.read(_MAX_TEXT + 1)
            if len(content) > _MAX_TEXT:
                msg = f'Text input exceeds 5 MiB: {path}'
                raise ValueError(msg)
            return ToolOutput({'value': Value(content.decode(), folder.sample)})
        case 'copy2folder':
            for value in inputs.get('files', []):
                files.materialize(value.path, directory / value.path.name, isolate=value.isolate)
            return produced('folder_path', directory)
        case 'collect_mount_dirs':
            return ToolOutput({'mount_dir_list': _mount_list(inputs['dirs'], directory)})
        case 'optional_file':
            value = one('file')
            return ToolOutput({'file_path': value} if files.exists(value.path) else {})
        case 'rename_file':
            value = one('old_file')
            target = directory / files.relative(data['new_file_name'])
            shutil.copy2(value.path, target)
            return produced('renamed_file', target, value.sample)
        case 'compress':
            value = one('input_path')
            target = directory / files.relative(data['compressed_file_name'])
            files.compress(value.path, target, data['compression_format'])
            return produced('compressed_path', target, value.sample)
        case 'decompress':
            value = one('compressed_path')
            return produced('output_path', files.decompress(value.path, directory), value.sample)
        case _:
            msg = f'Unsupported node type: {kind}'
            raise ValueError(msg)
