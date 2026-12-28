# ruff: noqa: D103

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from bioflow_ai.models.agent import (
    AgentEvent,
    AgentMessage,
    AgentRun,
    AgentRunDownstreamTarget,
    AgentRunTarget,
    AgentSession,
)
from bioflow_ai.schemas.agent import ACTIVE_AGENT_RUN_STATUSES, AgentEventType


def get_session(session: Session, session_uid: uuid.UUID) -> AgentSession | None:
    return session.get(AgentSession, session_uid)


def get_sessions_page(
    session: Session,
    owner_id: int | None,
    project_id: int | None,
    cursor: datetime | None,
    limit: int,
) -> Sequence[AgentSession]:
    statement = select(AgentSession).where(AgentSession.project_id == project_id)
    if owner_id is not None:
        statement = statement.where(AgentSession.owner_id == owner_id)
    if cursor is not None:
        statement = statement.where(AgentSession.update_time < cursor)
    return session.scalars(statement.order_by(AgentSession.update_time.desc()).limit(limit + 1)).all()


def get_run(session: Session, run_uid: uuid.UUID) -> AgentRun | None:
    return session.get(AgentRun, run_uid)


def get_run_target(session: Session, run_uid: uuid.UUID) -> AgentRunTarget | None:
    return session.get(AgentRunTarget, run_uid)


def get_run_downstream_target(session: Session, run_uid: uuid.UUID) -> AgentRunDownstreamTarget | None:
    return session.get(AgentRunDownstreamTarget, run_uid)


def get_latest_session_downstream_target(session: Session, session_uid: uuid.UUID) -> AgentRunDownstreamTarget | None:
    statement = (
        select(AgentRunDownstreamTarget)
        .join(AgentRun, AgentRun.uid == AgentRunDownstreamTarget.agent_run_uid)
        .where(AgentRun.session_uid == session_uid)
        .order_by(AgentRun.create_time.desc(), AgentRun.uid.desc())
        .limit(1)
    )
    return session.scalar(statement)


def insert_run_downstream_target(session: Session, target: AgentRunDownstreamTarget) -> AgentRunDownstreamTarget:
    session.add(target)
    session.flush()
    return target


def list_completed_diagnoses(
    session: Session,
    session_uid: uuid.UUID,
    source_run_uid: uuid.UUID,
) -> Sequence[AgentRun]:
    """List completed assistant runs for this conversation and target, newest first."""
    statement = (
        select(AgentRun)
        .join(AgentRunTarget, AgentRunTarget.agent_run_uid == AgentRun.uid)
        .where(
            AgentRun.session_uid == session_uid,
            AgentRun.agent_name == 'workflow-assistant',
            AgentRun.status == 'completed',
            AgentRunTarget.source_run_uid == source_run_uid,
        )
        .order_by(AgentRun.end_time.desc().nullslast(), AgentRun.create_time.desc(), AgentRun.uid.desc())
    )
    return session.scalars(statement).all()


def get_latest_run(session: Session, session_uid: uuid.UUID) -> AgentRun | None:
    statement = (
        select(AgentRun).where(AgentRun.session_uid == session_uid).order_by(AgentRun.create_time.desc()).limit(1)
    )
    return session.scalar(statement)


def list_runs(session: Session, session_uid: uuid.UUID) -> Sequence[AgentRun]:
    statement = (
        select(AgentRun)
        .where(AgentRun.session_uid == session_uid)
        .order_by(AgentRun.create_time.asc(), AgentRun.uid.asc())
    )
    return session.scalars(statement).all()


def has_retry(session: Session, run_uid: uuid.UUID) -> bool:
    statement = select(AgentRun.uid).where(AgentRun.retry_of_uid == run_uid).limit(1)
    return session.scalar(statement) is not None


def get_active_run(session: Session, session_uid: uuid.UUID) -> AgentRun | None:
    statement = (
        select(AgentRun)
        .where(
            AgentRun.session_uid == session_uid,
            AgentRun.status.in_([status.value for status in ACTIVE_AGENT_RUN_STATUSES]),
        )
        .order_by(AgentRun.create_time.desc())
        .limit(1)
    )
    return session.scalar(statement)


def has_active_project_run(session: Session, project_id: int) -> bool:
    statement = (
        select(AgentRun.uid)
        .where(
            AgentRun.project_id == project_id,
            AgentRun.status.in_([status.value for status in ACTIVE_AGENT_RUN_STATUSES]),
        )
        .limit(1)
    )
    return session.scalar(statement) is not None


def list_project_artifact_runs(session: Session, project_id: int, owner_id: int | None) -> Sequence[AgentRun]:
    statement = (
        select(AgentRun)
        .join(AgentSession, AgentSession.uid == AgentRun.session_uid)
        .where(
            AgentRun.project_id == project_id,
            AgentRun.status == 'completed',
            AgentRun.agent_name.in_(['workflow-assistant', 'workflow-editor']),
        )
        .order_by(AgentRun.end_time.desc().nullslast(), AgentRun.create_time.desc(), AgentRun.uid.desc())
    )
    if owner_id is not None:
        statement = statement.where(AgentSession.owner_id == owner_id)
    return session.scalars(statement).all()


def list_messages(session: Session, session_uid: uuid.UUID) -> Sequence[AgentMessage]:
    statement = (
        select(AgentMessage)
        .where(AgentMessage.session_uid == session_uid)
        .order_by(AgentMessage.create_time.asc(), AgentMessage.uid.asc())
    )
    return session.scalars(statement).all()


def list_target_messages(
    session: Session,
    session_uid: uuid.UUID,
    source_run_uid: uuid.UUID,
    *,
    exclude_run_uid: uuid.UUID | None = None,
) -> Sequence[tuple[AgentMessage, str]]:
    """List session messages targeted at a specific workflow run with their agent names."""
    statement = (
        select(AgentMessage, AgentRun.agent_name)
        .join(AgentRun, AgentRun.uid == AgentMessage.run_uid)
        .join(AgentRunTarget, AgentRunTarget.agent_run_uid == AgentRun.uid)
        .where(
            AgentMessage.session_uid == session_uid,
            AgentRunTarget.source_run_uid == source_run_uid,
        )
        .order_by(AgentMessage.create_time.asc(), AgentMessage.uid.asc())
    )
    if exclude_run_uid is not None:
        statement = statement.where(AgentMessage.run_uid != exclude_run_uid)
    return [(row[0], row[1]) for row in session.execute(statement).all()]


def list_recent_session_messages(
    session: Session,
    session_uid: uuid.UUID,
    *,
    exclude_run_uid: uuid.UUID | None = None,
) -> Sequence[tuple[AgentMessage, str]]:
    """List session messages chronologically together with each run's agent name."""
    statement = (
        select(AgentMessage, AgentRun.agent_name)
        .join(AgentRun, AgentRun.uid == AgentMessage.run_uid)
        .where(AgentMessage.session_uid == session_uid)
        .order_by(AgentMessage.create_time.asc(), AgentMessage.uid.asc())
    )
    if exclude_run_uid is not None:
        statement = statement.where(AgentMessage.run_uid != exclude_run_uid)
    return [(row[0], row[1]) for row in session.execute(statement).all()]


def initial_payload(session: Session, run_uid: uuid.UUID) -> dict:
    """Recover the initial page target or workflow wakeup even after a human interrupt."""
    event = session.scalar(
        select(AgentEvent)
        .where(AgentEvent.run_uid == run_uid, AgentEvent.event_type == AgentEventType.QUEUED.value)
        .order_by(AgentEvent.id)
        .limit(1)
    )
    return event.payload if event else {}


def editor_target(session: Session, run_uid: uuid.UUID) -> uuid.UUID | None:
    """Recover the immutable workflow selection."""
    value = initial_payload(session, run_uid).get('workflow_uid')
    return uuid.UUID(value) if value else None


def list_events(session: Session, run_uid: uuid.UUID, after_id: int = 0) -> Sequence[AgentEvent]:
    statement = (
        select(AgentEvent).where(AgentEvent.run_uid == run_uid, AgentEvent.id > after_id).order_by(AgentEvent.id.asc())
    )
    return session.scalars(statement).all()


INPUT_EVENT_TYPES = (AgentEventType.INPUT_QUEUED, AgentEventType.INPUT_APPLIED, AgentEventType.INPUT_CLOSED)


def list_input_events(
    session: Session,
    run_uid: uuid.UUID,
    after_id: int = 0,
    event_types: Sequence[AgentEventType] = INPUT_EVENT_TYPES,
) -> Sequence[AgentEvent]:
    """Read the durable input journal independently of progress events."""
    return session.scalars(
        select(AgentEvent)
        .where(
            AgentEvent.run_uid == run_uid,
            AgentEvent.id > after_id,
            AgentEvent.event_type.in_([event_type.value for event_type in event_types]),
        )
        .order_by(AgentEvent.id)
    ).all()


def list_session_events(
    session: Session, session_uid: uuid.UUID, event_types: Iterable[AgentEventType]
) -> Sequence[AgentEvent]:
    """List the given event types across every run of a session, oldest first."""
    return session.scalars(
        select(AgentEvent)
        .join(AgentRun, AgentRun.uid == AgentEvent.run_uid)
        .where(
            AgentRun.session_uid == session_uid,
            AgentEvent.event_type.in_([event_type.value for event_type in event_types]),
        )
        .order_by(AgentEvent.id.asc())
    ).all()


def insert_run_records(
    session: Session,
    run: AgentRun,
    message: AgentMessage,
    event: AgentEvent,
    target: AgentRunTarget | None,
    downstream_target: AgentRunDownstreamTarget | None = None,
) -> None:
    """Flush the parent run before staging records that reference it."""
    session.add(run)
    session.flush()
    records: list[object] = [message, event]
    if target is not None:
        records.append(target)
    if downstream_target is not None:
        records.append(downstream_target)
    session.add_all(records)


def insert_session(session: Session, agent_session: AgentSession) -> None:
    """Stage a conversation without flushing or committing."""
    session.add(agent_session)


def delete_session(session: Session, agent_session: AgentSession) -> None:
    """Stage conversation deletion in the caller's transaction."""
    session.delete(agent_session)


def insert_event(session: Session, event: AgentEvent) -> None:
    """Stage an event alongside its run state change."""
    session.add(event)


def insert_message(session: Session, message: AgentMessage) -> None:
    """Stage a message in the caller's transaction."""
    session.add(message)


def refresh_run_for_update(session: Session, run: AgentRun) -> None:
    """Refresh and lock a run before the service validates its transition."""
    session.refresh(run, with_for_update=True)
