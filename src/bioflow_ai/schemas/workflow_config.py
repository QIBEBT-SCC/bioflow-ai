from enum import IntEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.schemas.passthrough import ToolWorkspace


class WorkflowType(IntEnum):
    SUBMODULE = 0
    TEMPLATE = 1


class ExecutionScope(IntEnum):
    SAMPLE_LEVEL = 0
    PROJECT_LEVEL = 1


class SwitchDecision(BaseModel):
    mode: Literal['rule', 'llm']
    selected_case: str
    observed_value: str | int | float | None = None
    observation_signature: str | None = None
    reason: str | None = None
    model_id: int | None = None
    model_name: str | None = None
    decision_version: int = 1


class MergeSelection(BaseModel):
    selected_source_uid: str
    selected_handle: str


class ToolOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    control: SwitchDecision | MergeSelection | None = None
    workspace: ToolWorkspace | None = None
    result: dict[str, Path | str] = Field(default_factory=dict)
    log: Path | None = None
    reports: dict[str, Path | str] = Field(default_factory=dict)
    sample_name: str | None = None

    def all_files(self) -> dict[str, Path | str]:
        """Return all declared output paths or path-like references."""
        files = (self.result | self.reports).copy()
        if self.log:
            files['log'] = self.log
        return files
