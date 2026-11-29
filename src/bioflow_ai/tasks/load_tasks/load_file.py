from pathlib import Path

from sqlalchemy.orm import Session

from bioflow_ai.infrastructure.database import engine
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.services.workflow.execution_context import get_prefix, resolve_path
from bioflow_ai.services.workflow.output_validation import output_path_exists


def _resolve_existing_path(
    path_or_reference: str,
    session: Session,
    project_id: int | None,
    sample_uid: str | None,
) -> tuple[Path, str | None]:
    """Resolve a load path and ensure the target exists."""
    file_path, file_tag = resolve_path(path_or_reference, session, project_id, sample_uid)
    if not output_path_exists(file_path):
        err_msg = f'File "{file_path}" not found.'
        raise FileNotFoundError(err_msg)

    return file_path, file_tag


def load_file(
    *,
    file: str,
    project_id: int | None = None,
    sample_uid: str | None = None,
    sample_name: str | None = None,
) -> ToolOutput:
    """加载普通文件."""
    with Session(engine) as session:
        file_path, file_tag = _resolve_existing_path(file, session, project_id, sample_uid)

    if sample_name is None:
        return ToolOutput(result={'file_path': file_path})

    source_sample_name = f'{sample_name}_{file_tag}' if file_tag else sample_name
    return ToolOutput(result={'file_path': file_path}, sample_name=source_sample_name)


def load_sequence(
    *,
    r1: str,
    r2: str,
    project_id: int | None = None,
    sample_uid: str | None = None,
    sample_name: str | None = None,
) -> ToolOutput:
    """加载双端序列文件."""
    with Session(engine) as session:
        r1_path, r1_tag = _resolve_existing_path(r1, session, project_id, sample_uid)
        r2_path, r2_tag = _resolve_existing_path(r2, session, project_id, sample_uid)

    if sample_name is None:
        return ToolOutput(result={'r1': r1_path, 'r2': r2_path})

    common_tag = get_prefix([r1_tag, r2_tag])
    source_sample_name = f'{sample_name}_{common_tag}' if common_tag else sample_name
    return ToolOutput(result={'r1': r1_path, 'r2': r2_path}, sample_name=source_sample_name)
