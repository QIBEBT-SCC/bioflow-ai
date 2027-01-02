"""Compile interface ports into a DAG and execute deterministic serial batches."""

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from graphlib import TopologicalSorter
from hashlib import sha256
from pathlib import Path

from . import branch_semantics as branches  # noqa: TID252
from . import files, nodes  # noqa: TID252
from .mounts import Inputs, ToolOutput, Value  # noqa: TID252

logger = logging.getLogger(__name__)

type Key = tuple[str, ...]
type Port = tuple[Key, str]


@dataclass
class Step:
    kind: str
    data: dict
    incoming: list[tuple[Port, str]] = field(default_factory=list)
    handles: set[str] = field(default_factory=set)


class Plan:
    """Namespace nested nodes by tuple paths, keeping only ForEach as a boundary."""

    def __init__(self, graph: dict, tools: dict[str, dict], *, batch: bool = False) -> None:
        self.steps: dict[Key, Step] = {}
        self.children: dict[Key, Plan] = {}
        self.tools = tools
        self.inputs, self.outputs = self._expand(graph, ())
        if batch:
            if self.children:
                msg = 'Nested ForEach is not supported'
                raise ValueError(msg)
            for key, step in self.steps.items():
                if step.kind == 'tool' and tools[step.data['tool_uid']]['tool_type'] == 1:
                    msg = f'Pass-through is forbidden inside ForEach: {key}'
                    raise ValueError(msg)
            for key, handle in self.outputs.values():
                self.steps[key].handles.add(handle)
        self.order = list(
            TopologicalSorter(
                {key: [source for (source, _), _ in step.incoming] for key, step in self.steps.items()}
            ).static_order()
        )

        self.internal_marks: set[str] = set()
        self._validate_branches(batch=batch)

    def _validate_branches(self, *, batch: bool) -> None:
        guards: dict[Key, branches.Guard] = {}
        all_cases: branches.Guard = {}

        def guard(key: Key, handle: str) -> branches.Guard:
            if self.steps[key].kind == 'switch':
                return {**guards[key], json.dumps(key): frozenset({handle})}
            return guards[key]

        for key in self.order:
            step = self.steps[key]
            if step.kind == 'switch':
                if step.data['mode'] != 'rule':
                    msg = 'Standalone workflows require rule switches'
                    raise ValueError(msg)
                all_cases[json.dumps(key)] = frozenset(case['id'] for case in step.data['cases'])
            if step.kind in {'sample_mark', 'project_mark'}:
                if batch:
                    msg = 'Marks are forbidden inside ForEach'
                    raise ValueError(msg)
                scope = 'sample' if step.kind == 'sample_mark' else 'proj'
                self.internal_marks.add(f'{scope}:{step.data["mark_name"]}')
            incoming = [guard(*port) for port, _ in step.incoming]
            guards[key] = (
                branches.merge_guards(incoming, all_cases)
                if step.kind == 'merge'
                else branches.intersect_guards(incoming)
            )
        if batch and any(guard(*port) for port in self.outputs.values()):
            msg = 'ForEach outputs must cover every switch case'
            raise ValueError(msg)

    def _expand(self, graph: dict, path: Key) -> tuple[dict[str, list[Port]], dict[str, Port]]:
        children = {}
        for node in graph['nodes']:
            key = (*path, node['id'])
            kind, data = node['type'], node['data']
            if kind == 'subgraph' and not data.get('foreach'):
                children[node['id']] = self._expand(data['workflow'], key)
                continue
            if kind in {'foreach', 'subgraph'}:
                kind = 'foreach'
                self.children[key] = Plan(data['workflow'], self.tools, batch=True)
            self.steps[key] = Step(kind, data)

        def source(uid: str, handle: str) -> Port:
            return children[uid][1][handle] if uid in children else ((*path, uid), handle)

        def targets(uid: str, handle: str) -> list[Port]:
            return children[uid][0][handle] if uid in children else [((*path, uid), handle)]

        for edge in graph['edges']:
            a, b = edge['source'], edge['target']
            origin = source(a, edge['sourceHandle'].removeprefix(f'{a}-out-'))
            for key, handle in targets(b, edge['targetHandle'].removeprefix(f'{b}-in-')):
                if self.steps[key].kind not in {'note', 'image_preview'}:
                    self.steps[key].incoming.append((origin, handle))
                    self.steps[origin[0]].handles.add(origin[1])
        interface = graph.get('interface') or {}
        inputs = {
            port['id']: [binding for item in port['targets'] for binding in targets(item['node_id'], item['handle'])]
            for port in interface.get('inputs', [])
        }
        outputs = {
            port['id']: source(port['source']['node_id'], port['source']['handle'])
            for port in interface.get('outputs', [])
        }
        return inputs, outputs

    def execute(self, run: nodes.Run, bindings: Inputs | None = None) -> ToolOutput:
        """Dispatch the graph in dependency order and retain each node's output provenance."""
        run.project.internal_marks.update(self.internal_marks)
        results: dict[Key, ToolOutput] = {}
        statuses: dict[Key, str] = {}
        injected = defaultdict(list)
        for port, values in (bindings or {}).items():
            for key, handle in self.inputs[port]:
                injected[key].append((handle, values))
        for i, key in enumerate(self.order, 1):
            step = self.steps[key]
            kind, data = step.kind, step.data
            if kind in {'note', 'image_preview'}:
                continue
            states = [
                branches.classify_binding(
                    statuses[source], handle, results[source].selected_case if source in results else None
                )
                for (source, handle), _ in step.incoming
            ]
            status = branches.decide_merge_node(states) if kind == 'merge' else branches.decide_ordinary_node(states)
            if status == 'skipped':
                statuses[key] = status
                logger.info('  %s %s skipped', '/'.join(key), kind)
                continue
            if status != 'ready':
                msg = f'{key} is {status}'
                raise ValueError(msg)
            inputs: Inputs = defaultdict(list)
            for ((source, handle), target), state in zip(step.incoming, states, strict=True):
                if state == branches.BindingState.INACTIVE:
                    continue
                output = results[source]
                if self.steps[source].kind == 'optional_file' and not output.result:
                    continue
                value = output.get(handle)
                if self.steps[source].kind == 'tool' and kind != 'optional_file' and not files.exists(value.path):
                    raise FileNotFoundError(value.path)
                inputs[target].append(value)
            for handle, values in injected[key]:
                inputs[handle].extend(values)
            label = data.get('folder_name') or key[-1]
            directory = run.managed_root / f'{i:03d}_{files.segment(label)}'
            if kind == 'copy2folder' and data['folder_name'].strip():
                named = run.managed_root / files.segment(data['folder_name'])
                if not named.exists():
                    directory = named
            logger.info('  %s %s', '/'.join(key), kind)
            if kind in {
                'tool',
                'foreach',
                'copy2folder',
                'collect_mount_dirs',
                'compress',
                'decompress',
                'rename_file',
                'resource_text_file',
            } or kind.startswith('code_'):
                directory.mkdir(parents=True)
            if kind == 'foreach':
                result = _foreach(run, data, inputs, directory, self.children[key])
            else:
                result = nodes.execute(run, kind, data, inputs, directory, step.handles)
            results[key] = result
            statuses[key] = 'succeeded'
        return ToolOutput(
            {port: results[key].get(handle) for port, (key, handle) in self.outputs.items()} if bindings else {}
        )


def _freeze(folder: Path, pattern: str, directory: Path) -> list[Path]:
    folder = folder.resolve(strict=True)
    matches = sorted(
        (
            p
            for p in folder.glob(files.relative(pattern))
            if not p.is_symlink() and p.is_file() and p.resolve().is_relative_to(folder)
        ),
        key=lambda p: p.relative_to(folder).as_posix(),
    )
    if not matches:
        msg = f'No files match {pattern!r} in {folder}'
        raise ValueError(msg)
    items = []
    for path in matches:
        relative = path.relative_to(folder).as_posix()
        items.append(
            {
                'key': sha256(relative.encode()).hexdigest()[:24],
                'name': path.name,
                'relative_path': relative,
                'path': str(path),
            }
        )
    (directory / 'collection.json').write_text(json.dumps({'version': 1, 'items': items}), encoding='utf-8')
    return matches


def _item_stem(path: Path) -> str:
    stem = re.sub(
        r'(?i)(\.(?:fa|fasta|fna|faa|fq|fastq|gff3?|gtf|gbk|gbff|tsv|csv|txt|bed|vcf|sam|json|xml|tar))\.(gz|bz2|xz|zst)$',
        r'\1',
        path.name,
    )
    return files.segment(Path(stem).stem)


def _foreach(run: nodes.Run, data: dict, inputs: Inputs, directory: Path, plan: Plan) -> ToolOutput:
    config = data.get('foreach') or data
    port = config.get('input_port_id') or config['item_port_id']
    (folder,) = inputs[port]
    if any(v.workspace for values in inputs.values() for v in values):
        msg = 'ForEach cannot consume a pass-through workspace'
        raise ValueError(msg)
    paths = _freeze(folder.path, config['pattern'], directory)
    stems = list(map(_item_stem, paths))
    counts = Counter(stems)
    used = {stem for stem, count in counts.items() if count == 1}
    outputs = {}
    for output in data['workflow']['interface']['outputs']:
        dest = directory / 'results' / files.segment(output['name'])
        dest.mkdir(parents=True)
        outputs[output['id']] = Value(dest, origin=run.managed_root)
    base = folder.sample or next((v.sample for vs in inputs.values() for v in vs if v.sample), run.sample)
    for i, (path, stem) in enumerate(zip(paths, stems, strict=True), 1):
        name = stem
        if counts[stem] > 1:
            parent = path.relative_to(folder.path.resolve()).parent
            name = files.segment(f'{parent}_{stem}') if parent.parts else ''
            suffix = 1
            while not name or name in used:
                name = f'{stem}_{suffix}'
                suffix += 1
            used.add(name)
        sample = re.sub(r'[^A-Za-z0-9._-]', '_', path.stem).strip('._-') or f'item_{i}'
        if base and sample != base and not sample.startswith(tuple(base + sep for sep in '._-')):
            sample = f'{base}.{sample}'
        bindings = {key: [replace(v, sample=sample) for v in values] for key, values in inputs.items()}
        bindings[port] = [replace(folder, value=path, sample=sample)]
        child = nodes.Run(run.project, directory / 'items' / name, run.sample, item_name=sample)
        result = plan.execute(child, bindings)
        for key, value in result.result.items():
            files.publish(value.path, outputs[key].path / name, isolate=value.isolate)
    return ToolOutput(outputs)
