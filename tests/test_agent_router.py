# ruff: noqa: RUF001
import asyncio
import json
import uuid
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from bioflow_ai.schemas.agent import (
    AgentName,
    AgentRunCreate,
    ImageMessagePart,
    PDFMessagePart,
    WorkflowNodeMessagePart,
    WorkflowNodeReference,
)
from bioflow_ai.services.agents import router as router_service
from bioflow_ai.services.agents import sessions as agent_service
from bioflow_ai.services.workflow.fix import format_fixer_node_reference


def _sample_node_ref(run_uid: uuid.UUID | None = None) -> WorkflowNodeReference:
    return WorkflowNodeReference(
        run_uid=run_uid or uuid.uuid4(),
        generation=1,
        subgraph_path=[],
        node_id='node-1',
    )


def _sample_image_part() -> ImageMessagePart:
    return ImageMessagePart(
        url='/api/v1/agent-sessions/images/1',
        media_type='image/png',
        filename='plot.png',
        width=100,
        height=100,
        source_format='PNG',
    )


def _sample_pdf_part() -> PDFMessagePart:
    return PDFMessagePart(id=1, file_id='pdf-1', filename='paper.pdf')


def test_agent_run_create_validation() -> None:
    # Default and blank agent_name normalize to AUTO.
    created_default = AgentRunCreate(text='hello')
    assert created_default.agent_name == AgentName.AUTO

    created_blank = AgentRunCreate.model_validate({'agent_name': '   ', 'text': 'hello'})
    assert created_blank.agent_name == AgentName.AUTO

    # Blank text is rejected even when attachments or a node are supplied.
    with pytest.raises(ValidationError):
        AgentRunCreate(agent_name=AgentName.PROJECT_PLANNER, text='   ', images=[_sample_image_part()])
    with pytest.raises(ValidationError):
        AgentRunCreate(agent_name=AgentName.WORKFLOW_ASSISTANT, text='', pdfs=[_sample_pdf_part()])
    with pytest.raises(ValidationError):
        AgentRunCreate(agent_name=AgentName.AUTO, text='', node=_sample_node_ref())

    # Node attachments are allowed for AUTO, WORKFLOW_ASSISTANT, and WORKFLOW_FIXER only.
    node_ref = _sample_node_ref()
    assert AgentRunCreate(agent_name=AgentName.AUTO, text='check', node=node_ref).node == node_ref
    assert AgentRunCreate(agent_name=AgentName.WORKFLOW_ASSISTANT, text='check', node=node_ref).node == node_ref
    assert AgentRunCreate(agent_name=AgentName.WORKFLOW_FIXER, text='fix threads', node=node_ref).node == node_ref

    for disallowed in (AgentName.PROJECT_PLANNER, AgentName.WORKFLOW_BUILDER, AgentName.TOOL_GENERATOR):
        with pytest.raises(ValidationError):
            AgentRunCreate(agent_name=disallowed, text='do work', node=node_ref)


def test_create_run_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    session = MagicMock()
    session.refresh = lambda _obj: None
    project_session = SimpleNamespace(uid=uuid.uuid4(), owner_id=7, project_id=12, title='')
    global_session = SimpleNamespace(uid=uuid.uuid4(), owner_id=7, project_id=None, title='')
    source_run_uid = uuid.uuid4()
    source_run = SimpleNamespace(uid=source_run_uid, owner_id=7, project_id=12, generation=1)

    monkeypatch.setattr(agent_service.run_crud, 'get', lambda _s, uid: source_run if uid == source_run_uid else None)
    monkeypatch.setattr(agent_service.agent_crud, 'get_active_run', lambda _s, _uid: None)
    monkeypatch.setattr(agent_service.agent_crud, 'insert_run_records', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(agent_service, 'committing', lambda _s: nullcontext())
    monkeypatch.setattr(
        agent_service,
        '_resolve_node',
        lambda _s, _run, node: WorkflowNodeMessagePart(
            **node.model_dump(),
            name='fastqc',
            node_type='tool',
            subgraph_labels=[],
        ),
    )

    # Global scope rejects AUTO (only tool-generator is allowed globally).
    with pytest.raises(agent_service.AgentServiceError, match=agent_service.GLOBAL_SCOPE_ERROR):
        agent_service.create_run(session, global_session, AgentName.AUTO, 'build something')  # type: ignore[arg-type]

    # Empty text is rejected for all agents.
    with pytest.raises(agent_service.AgentServiceError):
        agent_service.create_run(session, project_session, AgentName.PROJECT_PLANNER, '   ')  # type: ignore[arg-type]

    # source_run_uid is rejected for tool-generator.
    with pytest.raises(agent_service.AgentServiceError, match=agent_service.WORKFLOW_RUN_TARGET_NOT_ALLOWED_ERROR):
        agent_service.create_run(
            session,
            project_session,  # type: ignore[arg-type]
            AgentName.TOOL_GENERATOR,
            'make a tool',
            source_run_uid=source_run_uid,
        )

    # AUTO works without source_run_uid (project root) and with source_run_uid (run instance).
    root_run = agent_service.create_run(session, project_session, AgentName.AUTO, 'plan my rnaseq')  # type: ignore[arg-type]
    assert root_run.agent_name == AgentName.AUTO.value

    node_ref = _sample_node_ref(source_run_uid)
    auto_node_run = agent_service.create_run(
        session,
        project_session,  # type: ignore[arg-type]
        AgentName.AUTO,
        'change threads to 8',
        source_run_uid=source_run_uid,
        node=node_ref,
    )
    assert auto_node_run.agent_name == AgentName.AUTO.value

    fixer_node_run = agent_service.create_run(
        session,
        project_session,  # type: ignore[arg-type]
        AgentName.WORKFLOW_FIXER,
        'change threads to 8',
        source_run_uid=source_run_uid,
        node=node_ref,
    )
    assert fixer_node_run.agent_name == AgentName.WORKFLOW_FIXER.value


class _FakeRunnable:
    def __init__(self, output: object, *, error: Exception | None = None) -> None:
        self._output = output
        self._error = error

    async def ainvoke(self, _messages: object) -> object:
        if self._error is not None:
            raise self._error
        return {'raw': AIMessage(content='{}'), 'parsed': self._output, 'parsing_error': None}


class _FakeModel:
    def __init__(self, output: object = None, *, error: Exception | None = None) -> None:
        self._output = output
        self._error = error
        self.calls = 0

    def with_structured_output(self, _schema: object, **_kwargs: object) -> _FakeRunnable:
        self.calls += 1
        return _FakeRunnable(self._output, error=self._error)


def _make_agent_run(*, project_id: int = 10) -> MagicMock:
    run = MagicMock()
    run.uid = uuid.uuid4()
    run.session_uid = uuid.uuid4()
    run.project_id = project_id
    run.agent_session = SimpleNamespace(owner_id=1)
    return run


def test_route_project_root_deterministic_planner_without_plan_or_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_model = _FakeModel()
    monkeypatch.setattr(router_service, 'get_simple_model', lambda: fake_model)
    monkeypatch.setattr(router_service.run_crud, 'has_project_runs', lambda _s, _pid: False)

    decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='我想分析一批 RNA-seq 数据'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert decision.target_agent == AgentName.PROJECT_PLANNER
    assert decision.direct_reply is None
    assert fake_model.calls == 0


def test_route_project_root_no_plan_with_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(router_service.run_crud, 'has_project_runs', lambda _s, _pid: True)
    monkeypatch.setattr(router_service.agent_crud, 'list_recent_session_messages', lambda *_args, **_kwargs: [])

    help_model = _FakeModel(router_service.ProjectRootNoPlanWithRunsChoice(route='workflow-run-help'))
    monkeypatch.setattr(router_service, 'get_simple_model', lambda: help_model)
    help_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='帮我看看运行为什么失败了'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert help_decision.target_agent is None
    assert help_decision.direct_reply == router_service.REDIRECT_WITH_RUNS_ZH

    planner_model = _FakeModel(router_service.ProjectRootNoPlanWithRunsChoice(route='project-planner'))
    monkeypatch.setattr(router_service, 'get_simple_model', lambda: planner_model)
    planner_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='帮我重新规划实验方案'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert planner_decision.target_agent == AgentName.PROJECT_PLANNER


def test_route_project_root_with_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / 'PLAN.md').write_text('# Plan', encoding='utf-8')
    (tmp_path / 'SAMPLES.md').write_text('# Samples', encoding='utf-8')
    monkeypatch.setattr(router_service.agent_crud, 'list_recent_session_messages', lambda *_args, **_kwargs: [])

    # Builder route
    monkeypatch.setattr(router_service.run_crud, 'has_project_runs', lambda _s, _pid: True)
    monkeypatch.setattr(
        router_service,
        'get_simple_model',
        lambda: _FakeModel(router_service.ProjectRootWithPlanChoice(route='workflow-builder')),
    )
    build_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='好的，开始构建工作流吧'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert build_decision.target_agent == AgentName.WORKFLOW_BUILDER

    # Planner route
    monkeypatch.setattr(
        router_service,
        'get_simple_model',
        lambda: _FakeModel(router_service.ProjectRootWithPlanChoice(route='project-planner')),
    )
    plan_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='质控步骤为什么用 fastp？'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert plan_decision.target_agent == AgentName.PROJECT_PLANNER

    # Run help when no runs exist yet (zh and en)
    monkeypatch.setattr(router_service.run_crud, 'has_project_runs', lambda _s, _pid: False)
    monkeypatch.setattr(
        router_service,
        'get_simple_model',
        lambda: _FakeModel(router_service.ProjectRootWithPlanChoice(route='workflow-run-help')),
    )
    no_runs_zh = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='帮我修一下运行报错'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert no_runs_zh.direct_reply == router_service.REDIRECT_NO_RUNS_ZH

    no_runs_en = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='Fix the failed workflow'),
            project_root=tmp_path,
            source_run=None,
            language='en',
        )
    )
    assert no_runs_en.direct_reply == router_service.REDIRECT_NO_RUNS_EN


def test_route_workflow_run_instance_and_scoping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source_run = SimpleNamespace(uid=uuid.uuid4(), status='failed')
    captured: dict[str, object] = {}

    class _CapturingRunnable:
        def __init__(self, route: str) -> None:
            self._route = route

        async def ainvoke(self, messages: list[HumanMessage]) -> object:
            captured['prompt'] = messages[1].content
            return {
                'raw': AIMessage(content='{}'),
                'parsed': router_service.WorkflowRunChoice(route=self._route),  # type: ignore[arg-type]
                'parsing_error': None,
            }

    class _CapturingModel:
        def __init__(self, route: str) -> None:
            self._route = route

        def with_structured_output(self, _schema: object, **_kwargs: object) -> _CapturingRunnable:
            return _CapturingRunnable(self._route)

    target_msg = SimpleNamespace(role='assistant', parts=[{'type': 'text', 'text': '建议把 threads 改为 8'}])
    monkeypatch.setattr(
        router_service.agent_crud,
        'list_target_messages',
        lambda _s, _sid, target_uid, **_kw: (
            [(target_msg, 'workflow-assistant')] if target_uid == source_run.uid else []
        ),
    )
    monkeypatch.setattr(
        router_service.agent_crud,
        'list_recent_session_messages',
        lambda *_args, **_kwargs: pytest.fail('Run instance routing must scope history via list_target_messages'),
    )
    monkeypatch.setattr(
        router_service,
        'load_latest_diagnosis_report',
        lambda *_args, **_kwargs: SimpleNamespace(run_uid=uuid.uuid4(), content='diagnosis'),
    )
    monkeypatch.setattr(router_service, 'get_simple_model', lambda: _CapturingModel('workflow-fixer'))

    decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(
                content='按建议改一下',
                additional_kwargs={
                    'workflow_node': {'node_id': 'node-2', 'name': 'hisat2', 'node_type': 'tool', 'subgraph_labels': []}
                },
            ),
            project_root=tmp_path,
            source_run=source_run,  # type: ignore[arg-type]
            language='zh',
        )
    )
    assert decision.target_agent == AgentName.WORKFLOW_FIXER
    prompt = str(captured['prompt'])
    assert 'has_diagnosis_report: true' in prompt
    assert '建议把 threads 改为 8' in prompt
    assert '"node_id": "node-2"' in prompt


def test_route_fallbacks_on_model_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / 'PLAN.md').write_text('# Plan', encoding='utf-8')
    (tmp_path / 'SAMPLES.md').write_text('# Samples', encoding='utf-8')
    monkeypatch.setattr(router_service.run_crud, 'has_project_runs', lambda _s, _pid: True)
    monkeypatch.setattr(router_service.agent_crud, 'list_recent_session_messages', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(router_service.agent_crud, 'list_target_messages', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(router_service, 'load_latest_diagnosis_report', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(router_service, 'get_simple_model', lambda: _FakeModel(error=RuntimeError('boom')))

    root_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='开始构建工作流'),
            project_root=tmp_path,
            source_run=None,
            language='zh',
        )
    )
    assert root_decision.target_agent == AgentName.PROJECT_PLANNER

    run_decision = asyncio.run(
        router_service.route_agent_request(
            MagicMock(),
            run=_make_agent_run(),
            current_message=HumanMessage(content='直接把线程改成 4'),
            project_root=tmp_path,
            source_run=SimpleNamespace(uid=uuid.uuid4(), status='failed'),  # type: ignore[arg-type]
            language='zh',
        )
    )
    assert run_decision.target_agent == AgentName.WORKFLOW_ASSISTANT


def test_format_fixer_node_reference() -> None:
    top_level = format_fixer_node_reference(
        {'node_id': 'raw_node', 'subgraph_path': [], 'name': 'FastQC', 'node_type': 'tool'},
        {'raw_node': 'tool_1'},
    )
    top_payload = json.loads(top_level.split('<current_node_reference>\n')[1].split('\n</current_node_reference>')[0])
    assert top_payload['node_id'] == 'raw_node'
    assert top_payload['panel_node_id'] == 'tool_1'

    nested = format_fixer_node_reference(
        {'node_id': 'inner_1', 'subgraph_path': ['sg_raw', 'sg_nested'], 'name': 'STAR', 'node_type': 'tool'},
        {'sg_raw': 'subgraph_2'},
    )
    nested_payload = json.loads(nested.split('<current_node_reference>\n')[1].split('\n</current_node_reference>')[0])
    assert nested_payload['panel_subgraph_path'] == ['subgraph_2', 'sg_nested']
    assert 'panel_node_id' not in nested_payload
