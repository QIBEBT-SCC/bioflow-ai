import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from bioflow_ai.schemas.react_flow import Node, WorkflowDefinition
from bioflow_ai.schemas.tool_config import FileMount, ToolType
from bioflow_ai.schemas.tools import WorkflowToolDefinition
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.schemas.workflow_nodes import SampleMarkCollectionSchema
from bioflow_ai.schemas.workflow_run import NodeRunStatus
from bioflow_ai.services.resource import collections
from bioflow_ai.services.tools.execution import ResolvedToolInput, build_tool_mounts
from bioflow_ai.services.workflow import fingerprint as fingerprint_service
from bioflow_ai.services.workflow.validation.core import run_rules
from bioflow_ai.services.workflow.validation.types import ValidationContext
from bioflow_ai.tasks.file_operation import collect_sample_marks


@pytest.fixture
def storage_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(collections.get_settings().persistent.storage, 'STORAGE_PATH', str(tmp_path))
    return tmp_path


def test_sync_file_uses_hardlink_and_replaces_existing_entry(storage_root: Path) -> None:
    run_file_1 = storage_root / 'proj' / '1' / 'runs' / 'wf' / 's1' / 'first.tsv'
    run_file_1.parent.mkdir(parents=True)
    run_file_1.write_text('a\t1\n', encoding='utf-8')

    entry_dir = collections.sync_sample_collection_entry(1, 'abundance_table', 'Sample A', run_file_1)
    materialized_1 = entry_dir / 'first.tsv'
    assert entry_dir == storage_root / 'proj' / '1' / 'collections' / 'abundance_table' / 'sample-a'
    assert materialized_1.is_file()
    assert materialized_1.stat().st_ino == run_file_1.stat().st_ino

    # Rerunning with a different filename clears the sample subfolder before materializing the new output.
    run_file_2 = storage_root / 'proj' / '1' / 'runs' / 'wf' / 's1' / 'second.tsv'
    run_file_2.write_text('b\t2\n', encoding='utf-8')
    collections.sync_sample_collection_entry(1, 'abundance_table', 'Sample A', run_file_2)

    assert not materialized_1.exists()
    materialized_2 = entry_dir / 'second.tsv'
    assert materialized_2.read_text(encoding='utf-8') == 'b\t2\n'
    assert materialized_2.stat().st_ino == run_file_2.stat().st_ino


def test_sync_directory_remove_and_rename(storage_root: Path) -> None:
    src_dir = storage_root / 'proj' / '2' / 'runs' / 'wf' / 's1' / 'fastqc_out'
    (src_dir / 'nested').mkdir(parents=True)
    root_report = src_dir / 'summary.txt'
    nested_data = src_dir / 'nested' / 'data.tsv'
    root_report.write_text('ok', encoding='utf-8')
    nested_data.write_text('1\t2', encoding='utf-8')

    entry_dir = collections.sync_sample_collection_entry(2, 'fastqc_dir', 'S1', src_dir)
    assert (entry_dir / 'summary.txt').stat().st_ino == root_report.stat().st_ino
    assert (entry_dir / 'nested' / 'data.tsv').stat().st_ino == nested_data.stat().st_ino

    collections.rename_sample_collection_entries(2, 'S1', 'S1 Renamed')
    renamed_dir = storage_root / 'proj' / '2' / 'collections' / 'fastqc_dir' / 's1-renamed'
    assert not entry_dir.exists()
    assert (renamed_dir / 'nested' / 'data.tsv').read_text(encoding='utf-8') == '1\t2'

    collections.remove_sample_collection_entry(2, 'fastqc_dir', 'S1 Renamed')
    assert not renamed_dir.exists()
    assert not (storage_root / 'proj' / '2' / 'collections' / 'fastqc_dir').exists()


def test_collect_sample_marks_returns_materialized_folder_and_validates_scope(storage_root: Path) -> None:
    with pytest.raises(ValueError, match='project-level'):
        collect_sample_marks(project_id=None, sample_uid=None, mark_name='abundance_table')

    with pytest.raises(ValueError, match='sample-level'):
        collect_sample_marks(project_id=1, sample_uid=str(uuid.uuid4()), mark_name='abundance_table')

    with pytest.raises(FileNotFoundError, match='abundance_table'):
        collect_sample_marks(project_id=1, sample_uid=None, mark_name='abundance_table')

    sample_out = storage_root / 'sample_out.tsv'
    sample_out.write_text('gene\tcount\n', encoding='utf-8')
    collections.sync_sample_collection_entry(1, 'abundance_table', 'S1', sample_out)

    output = collect_sample_marks(project_id=1, sample_uid=None, mark_name='abundance_table')
    assert output.result == {
        'folder_path': storage_root / 'proj' / '1' / 'collections' / 'abundance_table',
    }


def test_sample_mark_collection_schema_accepts_single_mark_name() -> None:
    schema = SampleMarkCollectionSchema(mark_name='abundance_table')
    assert schema.mark_name == 'abundance_table'

    with pytest.raises(ValidationError):
        SampleMarkCollectionSchema(mark_name='')

    with pytest.raises(ValidationError):
        SampleMarkCollectionSchema(mark_name='Invalid-Name')


def test_validation_allows_collection_folder_for_code_processor_and_tool() -> None:
    tool_uid = uuid.uuid4()
    catalog = {
        str(tool_uid): WorkflowToolDefinition(
            uid=tool_uid,
            name='MultiQC',
            description='QC report aggregator',
            tags=[],
            command_template='multiqc {input_dir}',
            dynamic_params=[],
            immutable_static_params=None,
            modifiable_static_params='',
            tool_type=ToolType.DOCKER,
            file_mounts=[
                FileMount(
                    name='input_dir',
                    file_type='INPUT',
                    mount_path='/data/input',
                    file_path='{input_dir}',
                    description='Input directory',
                ),
                FileMount(
                    name='report',
                    file_type='OUTPUT',
                    mount_path='/data/output',
                    file_path='{output_dir}/out',
                    description='Report output',
                ),
            ],
        )
    }

    graph = {
        'nodes': [
            {'id': 'col1', 'type': 'resource_sample_mark_collection', 'data': {'mark_name': 'abundance_table'}},
            {'id': 'bind1', 'type': 'bind_param', 'data': {'parameter': '--input-dir'}},
            {'id': 'sel1', 'type': 'select_file_in_folder', 'data': {'file_name': 'S1/counts.tsv'}},
            {'id': 'code1', 'type': 'code_python', 'data': {'code': 'print("ok")', 'dependencies': []}},
            {'id': 'tool1', 'type': 'tool', 'data': {'tool_uid': str(tool_uid), 'modifiable_params': ''}},
        ],
        'edges': [
            {
                'id': 'e1',
                'source': 'col1',
                'sourceHandle': 'col1-out-folder_path',
                'target': 'bind1',
                'targetHandle': 'bind1-in-file',
            },
            {
                'id': 'e2',
                'source': 'bind1',
                'sourceHandle': 'bind1-out-file_with_param',
                'target': 'code1',
                'targetHandle': 'code1-in-input_files',
            },
            {
                'id': 'e3',
                'source': 'col1',
                'sourceHandle': 'col1-out-folder_path',
                'target': 'sel1',
                'targetHandle': 'sel1-in-folder_path',
            },
            {
                'id': 'e4',
                'source': 'col1',
                'sourceHandle': 'col1-out-folder_path',
                'target': 'tool1',
                'targetHandle': 'tool1-in-input_dir',
            },
        ],
    }

    result = run_rules(
        graph,
        context=ValidationContext(execution_scope='project_level'),
        catalog=catalog,
    )
    assert result.diagnostics == []

    # collect_mount_dirs still enforces mountlist.target when connected to bind_param.
    bad_mountlist_graph = {
        'nodes': [
            {'id': 'md1', 'type': 'collect_mount_dirs', 'data': {}},
            {'id': 'bind1', 'type': 'bind_param', 'data': {'parameter': '--dirs'}},
        ],
        'edges': [
            {
                'id': 'e1',
                'source': 'md1',
                'sourceHandle': 'md1-out-mount_dir_list',
                'target': 'bind1',
                'targetHandle': 'bind1-in-file',
            },
        ],
    }
    bad_result = run_rules(bad_mountlist_graph)
    assert any(diag.code == 'mountlist.target' for diag in bad_result.diagnostics)


def test_build_tool_mounts_marks_collection_dir_read_only(storage_root: Path) -> None:
    sample_out = storage_root / 's1.tsv'
    sample_out.write_text('x\n', encoding='utf-8')
    collections.sync_sample_collection_entry(1, 'abundance_table', 'S1', sample_out)
    collection_dir = collections.sample_collection_dir(1, 'abundance_table')

    file_mounts = [
        FileMount(
            name='input_dir',
            file_type='INPUT',
            mount_path='/data/input',
            file_path='{input_dir}',
            description='Input dir',
        ),
        FileMount(
            name='out',
            file_type='OUTPUT',
            mount_path='/data/output',
            file_path='{output_dir}/out.txt',
            description='Output file',
        ),
    ]
    _, mount_paths, read_only_mounts, _ = build_tool_mounts(
        file_mounts,
        str(storage_root / 'run_out'),
        'project',
        {'input_dir': ResolvedToolInput(value=str(collection_dir))},
    )

    assert mount_paths['/data/input'] == collection_dir.absolute()
    assert '/data/input' in read_only_mounts


def test_fingerprint_and_artifacts_intact_track_materialized_collection(
    storage_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_uid = uuid.uuid4()
    producer_run_uid = uuid.uuid4()
    src_file = storage_root / 'src_s1.tsv'
    src_file.write_text('v1\n', encoding='utf-8')

    fake_sample_file = SimpleNamespace(
        sample_uid=sample_uid,
        tag='abundance_table',
        file_path=str(src_file),
        producer_run_uid=producer_run_uid,
    )
    monkeypatch.setattr(
        fingerprint_service.sample_crud,
        'get_dynamic_files_by_tags',
        lambda _session, _project_id, _tags: [(fake_sample_file, 'S1')],
    )

    collections.sync_sample_collection_entry(1, 'abundance_table', 'S1', src_file, sample_uid=sample_uid)
    collection_dir = collections.sample_collection_dir(1, 'abundance_table')

    node = Node(
        id='col1',
        type='resource_sample_mark_collection',
        data={'mark_name': 'abundance_table'},
        dragHandle='.drag',
        zIndex=0,
    )
    graph = WorkflowDefinition(nodes=[node], edges=[])
    fake_session: Any = object()

    fp_initial = fingerprint_service.compute_graph_fingerprints(
        fake_session,
        graph,
        ['col1'],
        tool_definitions={},
        tool_images={},
        project_id=1,
        sample_uid=None,
        sample_name=None,
    )['col1']

    # Replacing a file directly inside collections/<mark_name>/ invalidates the fingerprint.
    replaced = collection_dir / 'sample-s1-manual' / 'extra.tsv'
    replaced.parent.mkdir(parents=True)
    replaced.write_text('v2\n', encoding='utf-8')
    fp_modified = fingerprint_service.compute_graph_fingerprints(
        fake_session,
        graph,
        ['col1'],
        tool_definitions={},
        tool_images={},
        project_id=1,
        sample_uid=None,
        sample_name=None,
    )['col1']
    assert fp_initial != fp_modified

    old_node = SimpleNamespace(
        status=NodeRunStatus.SUCCEEDED,
        base_dir=None,
        node_type='resource_sample_mark_collection',
        tool_uid=None,
        prepared_data={},
        tool_output=ToolOutput(result={'folder_path': collection_dir}),
    )
    fake_run = SimpleNamespace(uid=uuid.uuid4(), base_dir=str(storage_root))
    assert fingerprint_service.node_artifacts_intact(fake_session, fake_run, old_node, tool_definitions={})

    collections.remove_sample_collection_entry(1, 'abundance_table', 'S1', sample_uid=sample_uid)
    (collection_dir / 'sample-s1-manual' / 'extra.tsv').unlink()
    (collection_dir / 'sample-s1-manual').rmdir()
    assert not fingerprint_service.node_artifacts_intact(fake_session, fake_run, old_node, tool_definitions={})
