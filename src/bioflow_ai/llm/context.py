from pathlib import Path

from pydantic import BaseModel, ConfigDict

from bioflow_ai.schemas.code import CodeNodeType


class BaseContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: int
    language: str | None = None
    verbose: bool = False
    delegate_human_requests: bool = False
    save_message: bool = True


class CreateToolContext(BaseContext):
    test_run_id: str
    project_id: int | None = None

    auto_save: bool = True
    skip_search: bool = False


class TestRunContext(BaseContext):
    test_run_id: str
    project_id: int | None = None


class ToolGeneratorContext(BaseContext):
    test_run_id: str
    validation_root: Path
    project_id: int | None = None


class ProjectContext(BaseContext):
    project_id: int
    workdir: str
    auto_approve: bool = False
    subgraph_only: bool = False


class AutoExecutorContext(ProjectContext):
    agent_run_uid: str
    execution_uid: str


class WorkflowAssistantContext(ProjectContext):
    agent_run_uid: str
    source_run_uid: str
    workflow_uid: str | None = None
    run_base_dir: str | None = None
    source_generation: int | None = None


class WorkflowEditorContext(ProjectContext):
    """Optional page targets for a project editing turn."""

    agent_run_uid: str
    workflow_uid: str | None = None
    source_run_uid: str | None = None
    source_generation: int | None = None


class FolderContext(BaseContext):
    output_path: str


class CodingContext(BaseContext):
    """Trusted session workspace and target language, hidden from tool arguments."""

    workspace_path: Path
    node_type: CodeNodeType


class DownstreamBuilderContext(ProjectContext):
    """Trusted downstream workflow workspace and interactive agent run pointers."""

    agent_run_uid: str
    downstream_workflow_uid: str
    workspace_path: Path
    downstream_run_uid: str


class BioDbCreatorContext(BaseContext):
    """Runtime context for the interactive BioDb acquisition agent."""

    auto_approve: bool = False
    staging_dir: str = ''
    session_label: str = ''
