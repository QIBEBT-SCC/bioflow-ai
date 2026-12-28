"""Wire contracts shared by workflow package previews, archives and commits."""

from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bioflow_ai.schemas.project_workflow import Revision
from bioflow_ai.schemas.tool_config import FileMount, ParamDefine, ToolType
from bioflow_ai.schemas.tools import Handle, ToolImageData
from bioflow_ai.schemas.workflow_config import ExecutionScope


class WorkflowRevision(Revision):
    uid: UUID


class ExportSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')

    selection: Literal['enabled', 'selected'] = 'enabled'
    workflows: list[WorkflowRevision] = Field(default_factory=list)
    include_upstream: bool = True


class ExportRequest(ExportSelection):
    mode: Literal['portable', 'standalone'] = 'portable'
    review_hash: str | None = None


class ImportOptions(BaseModel):
    """Use sample:/proj: for file and mark keys, metadata: for sample metadata."""

    model_config = ConfigDict(extra='forbid')

    package_hash: str
    database_bindings: dict[str, int] = Field(default_factory=dict)
    input_bindings: dict[str, str] = Field(default_factory=dict)
    mark_renames: dict[str, str] = Field(default_factory=dict)


class ProjectImportOptions(ImportOptions):
    name: str | None = Field(None, pattern=r'\S')
    description: str | None = None


class PackageProject(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra='forbid')
    name: str
    description: str


class PackageWorkflow(BaseModel):
    name: str = Field(pattern=r'\S')
    description: str
    execution_scope: ExecutionScope
    workflow: dict[str, Any]
    uid: UUID
    revision: int = Field(ge=1)


class ToolReference(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra='forbid')
    uid: UUID
    name: str


class StaticTool(ToolReference):
    """Complete executable definition without instance-local taxonomy or help document keys."""

    image_uid: UUID
    description: str
    tool_type: ToolType
    command_template: str
    dynamic_params: list[ParamDefine]
    immutable_static_params: str | None
    modifiable_static_params: str | None
    file_mounts: list[FileMount]


class StaticImage(ToolImageData):
    model_config = ConfigDict(from_attributes=True, extra='forbid')
    uid: UUID


class StaticTools(BaseModel):
    custom_tools: list[StaticTool]
    images: list[StaticImage]

    @model_validator(mode='after')
    def check_images(self) -> Self:
        """Require a single definition per UID and exactly the referenced images."""
        images = {image.uid for image in self.images}
        if images != {tool.image_uid for tool in self.custom_tools} or len(images) != len(self.images):
            msg = 'Image definitions do not match custom tools.'
            raise ValueError(msg)
        if len({tool.uid for tool in self.custom_tools}) != len(self.custom_tools):
            msg = 'Duplicate custom tool UID.'
            raise ValueError(msg)
        return self


class ToolPorts(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    input_handles: list[Handle]
    output_handles: list[Handle]


class DatabaseRequirement(BaseModel):
    resource_ref: str
    name: str
    description: str | None


class InputRequirement(BaseModel):
    kind: Literal['sample_file', 'project_file', 'sample_metadata', 'sample_mark_collection', 'genome']
    ref: str
    required_index: list[str] = Field(default_factory=list)


class PackageResources(BaseModel):
    databases: list[DatabaseRequirement]
    input_requirements: list[InputRequirement]


class Manifest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    format: Literal['bflow/v1']
    kind: Literal['portable', 'missing-tools']
    project: PackageProject | None
    execution_order: list[UUID]
    package_hash: str


class ImportResult(BaseModel):
    project_id: int
    workflow_uids: list[UUID]


class StaticToolsImportResult(BaseModel):
    created_tools: list[UUID]
    created_images: list[UUID]
    reused_tools: list[UUID]


class PackageTools(BaseModel):
    prebuilt_tools: list[ToolReference]
    custom_tools: list[StaticTool]
    tool_ports: dict[UUID, ToolPorts]


class ProjectSnapshot(BaseModel):
    project: PackageProject
    workflows: list[PackageWorkflow]
    tools: PackageTools
    prebuilt_definitions: list[StaticTool] = Field(default_factory=list)
    images: list[StaticImage]
    resources: PackageResources
    code: dict[str, str]


class ExportReview(BaseModel):
    review_hash: str
    project: PackageProject
    workflows: list[PackageWorkflow]
    execution_order: list[UUID]
    mark_dependencies: dict[UUID, dict[str, UUID]]
    prebuilt_tools: list[ToolReference]
    custom_tools: list[StaticTool]
    resources: PackageResources
    warnings: list[str]


class ThirdPartyTool(BaseModel):
    tool: StaticTool
    image: StaticImage
    image_exists: bool


class MissingToolsPayload(StaticTools):
    filename: Literal['missing-tools.bflow.zip'] = 'missing-tools.bflow.zip'
    zip_base64: str


class DatabaseCandidate(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str


class DatabaseBinding(DatabaseRequirement):
    candidates: list[DatabaseCandidate]


class ImportReview(BaseModel):
    package_hash: str
    project: PackageProject
    workflows: list[PackageWorkflow]
    tool_ports: dict[UUID, ToolPorts]
    reused_tools: list[UUID]
    missing_prebuilt_tools: list[ToolReference]
    third_party_tools: list[ThirdPartyTool]
    missing_tools_payload: MissingToolsPayload | None
    database_bindings: list[DatabaseBinding]
    input_requirements: list[InputRequirement]
    mark_dependencies: dict[UUID, dict[str, UUID]]
    mark_conflicts: dict[str, list[str]]
    blockers: list[str]
    warnings: list[str]
