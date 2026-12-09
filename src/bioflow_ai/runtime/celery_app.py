from celery import Celery
from celery.signals import worker_process_init, worker_process_shutdown

from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.database import engine
from bioflow_ai.runtime.worker_loop import close_worker_loop, reset_worker_loop

celery_app = Celery(
    'tasks',
    broker=get_settings().persistent.database.CELERY_BROKER.unicode_string(),
    backend=get_settings().persistent.database.CELERY_BACKEND.unicode_string(),
)

celery_app.conf.update(
    worker_concurrency=4,
    task_serializer='pickle',
    result_serializer='pickle',
    accept_content=['pickle', 'json'],
    broker_transport_options={'confirm_publish': True},
    task_publish_retry=True,
    task_track_started=True,
    task_routes={
        'bioflow_ai.tasks.agent_run.execute_agent_run': {'queue': 'agent'},
        'bioflow_ai.tasks.code_editing.execute_code_turn': {'queue': 'agent'},
        'bioflow_ai.tasks.load_tasks.load_bio_db.download_bio_db_task': {'queue': 'resource'},
        'bioflow_ai.tasks.load_tasks.load_genome.download_genome_admin_task': {'queue': 'resource'},
        'bioflow_ai.tasks.load_tasks.load_genome.build_genome_index_admin_task': {'queue': 'resource'},
        'bioflow_ai.tasks.workflow.execute_node': {'queue': 'workflow-v2'},
        'bioflow_ai.tasks.downstream.execute_downstream_run': {'queue': 'workflow-v2'},
    },
    enable_utc=True,
    timezone='Asia/Shanghai',
)
celery_app.autodiscover_tasks(
    [
        'bioflow_ai.tasks.load_tasks.load_bio_db',
        'bioflow_ai.tasks.load_tasks.load_genome',
        'bioflow_ai.tasks.agent_run',
        'bioflow_ai.tasks.code_editing',
        'bioflow_ai.tasks.workflow',
        'bioflow_ai.tasks.downstream',
    ],
    # ty: ignore[invalid-argument-type]
    None,
)


@worker_process_init.connect
def on_worker_process_init(**kwargs) -> None:  # noqa: ARG001
    """Fork 后重置数据库连接池与事件循环状态, 防止多进程共享同一连接."""
    engine.dispose()
    reset_worker_loop()


@worker_process_shutdown.connect
def on_worker_process_shutdown(**kwargs) -> None:  # noqa: ARG001
    """Close the worker process's persistent asyncio event loop on exit."""
    close_worker_loop()
