"""Export an executable, self-contained project with embedded tool and image definitions."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import orjson
import yaml
from sqlalchemy.orm import Session

from bioflow_ai.schemas.workflow_package import ExportRequest, ProjectSnapshot
from bioflow_ai.services.code.workspace import BASH_CODE_IMAGE, PYTHON_CODE_IMAGE, R_CODE_IMAGE
from bioflow_ai.services.workflow.package import archive, dependencies
from bioflow_ai.services.workflow.package.snapshot import reviewed_snapshot
from bioflow_ai.utils.file.paths import attachment_header, to_safe_path_segment

_PROJECT = """[project]
name = "standalone-workflows"
version = "1.0.0"
requires-python = ">=3.12"
dependencies = ["pyyaml>=6.0"]
"""


def _examples(snapshot: ProjectSnapshot) -> tuple[str, str]:
    files = {}
    metadata = {}
    project = {}
    genomes = {}
    for item in snapshot.resources.input_requirements:
        key = item.ref.partition(':')[2]
        match item.kind:
            case 'sample_file' | 'sample_mark_collection':
                files[key] = f'inputs/sample1/{key}'
            case 'sample_metadata':
                metadata[key] = 'example'
            case 'project_file':
                project[key] = f'inputs/{key}'
            case 'genome':
                genomes[item.ref.removeprefix('resource_')] = {
                    'genome_fasta': '',
                    'annotation_gff': '',
                    'annotation_gtf': '',
                    'required_index': item.required_index,
                    **dict.fromkeys(item.required_index, ''),
                }
    columns = {'sample_name': 'sample1'}
    for key, value in files.items():
        columns[f'sample:{key}' if key == 'sample_name' else key] = value
    for key, value in metadata.items():
        columns[f'metadata:{key}' if key in columns else key] = value
    stream = StringIO()
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerows([columns.keys(), columns.values()])
    resources = {
        'project_files': project,
        'databases': {db.resource_ref: f'inputs/{db.resource_ref}' for db in snapshot.resources.databases},
        'genomes': genomes,
        'code_images': {
            'bash': BASH_CODE_IMAGE.get_image(),
            'python': PYTHON_CODE_IMAGE.get_image(),
            'r': R_CODE_IMAGE.get_image(),
        },
    }
    return stream.getvalue(), yaml.safe_dump(resources, sort_keys=False, allow_unicode=True)


def _bundle(snapshot: ProjectSnapshot) -> dict[str, bytes]:
    manifest = {
        'format': 'bflow/v1',
        'kind': 'standalone',
        'dependency_mode': 'embedded',
        'project': snapshot.project.model_dump(),
        'execution_order': [str(row.uid) for row in snapshot.workflows],
        'mark_dependencies': {
            str(uid): sorted({str(value) for value in refs.values()})
            for uid, refs in dependencies.mark_dependencies(snapshot.workflows).items()
        },
    }
    tools = [*snapshot.prebuilt_definitions, *snapshot.tools.custom_tools]
    files = {
        'dependencies/tools.json': orjson.dumps([tool.model_dump(mode='json') for tool in tools]),
        'dependencies/images.json': orjson.dumps([image.model_dump(mode='json') for image in snapshot.images]),
        'dependencies/resources.json': snapshot.resources.model_dump_json().encode(),
        **{f'workflows/{row.uid}.json': row.model_dump_json().encode() for row in snapshot.workflows},
        **{name: source.encode() for name, source in snapshot.code.items()},
    }
    manifest['package_hash'] = archive.package_hash(manifest, files)
    files['manifest.json'] = orjson.dumps(manifest)
    files['checksums.sha256'] = archive.checksums(files)
    return files


def build_standalone_export_zip(session: Session, project_id: int, options: ExportRequest) -> tuple[str, bytes]:
    """Write the reviewed bundle and the same Python modules checked in this repository."""
    snapshot = reviewed_snapshot(session, project_id, options)
    for row in snapshot.workflows:
        if any(kind == 'switch' and data['mode'] == 'llm' for kind, data in dependencies.nodes(row.workflow)):
            msg = f'Workflow "{row.name}" contains an LLM switch. Convert it to rule mode before standalone export.'
            raise ValueError(msg)
    samples, resources = _examples(snapshot)
    stages = '\n'.join(
        f'{i}. {row.name} ({"project_level" if row.execution_scope else "sample_level"}, `{row.uid}`)'
        for i, row in enumerate(snapshot.workflows, 1)
    )
    readme = Path(__file__).with_name('standalone.md').read_text(encoding='utf-8')
    stream = BytesIO()
    with ZipFile(stream, 'w', compression=ZIP_DEFLATED) as output:
        output.writestr('README.md', readme.format(name=snapshot.project.name, stages=stages))
        output.writestr('pyproject.toml', _PROJECT)
        output.writestr('run.py', "from runner.engine import main\n\nif __name__ == '__main__':\n    main()\n")
        output.writestr('samples.example.tsv', samples)
        output.writestr('resources.example.yaml', resources)
        output.write(Path(__file__).parents[1] / 'branch_semantics.py', 'runner/branch_semantics.py')
        for path in sorted(Path(__file__).with_name('runner').glob('*.py')):
            output.write(path, f'runner/{path.name}')
        for name, content in _bundle(snapshot).items():
            output.writestr(f'bundle/{name}', content)
    filename = to_safe_path_segment(snapshot.project.name, max_bytes=220)
    return attachment_header(f'{filename}.standalone.zip', 'workflows.standalone.zip'), stream.getvalue()
