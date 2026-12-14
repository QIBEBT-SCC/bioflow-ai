from pathlib import Path

from sqlalchemy.orm import Session

from bioflow_ai.infrastructure.database import engine
from bioflow_ai.schemas.workflow_config import ToolOutput
from bioflow_ai.services.resource import bio_db as db_service


def load_bio_db(*, db_id: int) -> ToolOutput:
    """Load the ready filesystem path for a registered BioDb."""
    with Session(engine) as session:
        bio_db = db_service.get_bio_db(session, db_id)

    raw_path = (bio_db.path or '').strip()
    if not raw_path:
        msg = f'BioDb {db_id} has no configured path.'
        raise FileNotFoundError(msg)

    resolved = Path(raw_path).expanduser()
    if not resolved.exists():
        msg = f'BioDb {db_id} path does not exist: {resolved}'
        raise FileNotFoundError(msg)

    return ToolOutput(result={'file_path': resolved})
