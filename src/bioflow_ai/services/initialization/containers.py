import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import orjson
from pydantic import BaseModel, ConfigDict, Field

from bioflow_ai.infrastructure import health_check
from bioflow_ai.services.initialization.common import run_command
from bioflow_ai.services.initialization.ports import UpdatePort

if TYPE_CHECKING:
    from bioflow_ai.core.config import ContainerConfig

from bioflow_ai.core.paths import DEPLOY_DIR

COMPOSE_TEMPLATE_ROOT = DEPLOY_DIR
COMPOSE_FILE = Path('docker-compose.yml')
VOLUME_INIT_SERVICES = frozenset({'milvus-volume-init', 'rustfs-volume-init'})
REQUIRED_SERVICES = frozenset(
    {
        'etcd',
        'rustfs',
        'standalone',
        'rabbitmq-db',
        'redis-db',
        'postgres-db',
        'web-ui',
    }
)
SERVICE_HEALTH_CHECKS: dict[str, Callable[[list[str], Path], bool]] = {
    'postgres-db': health_check.check_postgres,
    'rustfs': health_check.check_rustfs,
    'standalone': health_check.check_milvus,
}
SERVICE_READY_TIMEOUT_SECONDS = 180.0
SERVICE_READY_POLL_SECONDS = 2.0


class ComposeCommandResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    command: list[str] | None = None
    error: str | None = None
    warning: str | None = None


class ComposeFileResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    success: bool
    written: bool = False
    updated_port: list[str] = Field(default_factory=list)
    error: str | None = None


class RunningServicesResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    success: bool
    services: list[str]
    error: str | None = None


class OperationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    success: bool
    message: str | None = None
    error: str | None = None


class DockerProxyInfo(BaseModel):
    """Proxy and registry-mirror configuration reported by the Docker daemon."""

    model_config = ConfigDict(frozen=True)

    http_proxy: str = ''
    https_proxy: str = ''
    mirrors: tuple[str, ...] = ()


def inspect_docker_proxy() -> DockerProxyInfo | None:
    """Inspect Docker daemon proxy and registry mirror settings."""
    result = run_command(['docker', 'info', '--format', '{{json .}}'])
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        payload = orjson.loads(result.stdout)
    except orjson.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    registry_config = payload.get('RegistryConfig')
    raw_mirrors = registry_config.get('Mirrors') if isinstance(registry_config, dict) else None
    mirrors = (
        tuple(str(item).strip() for item in raw_mirrors if str(item).strip()) if isinstance(raw_mirrors, list) else ()
    )
    return DockerProxyInfo(
        http_proxy=str(payload.get('HTTPProxy') or '').strip(),
        https_proxy=str(payload.get('HTTPSProxy') or '').strip(),
        mirrors=mirrors,
    )


def compose_template_file(runtime: str) -> Path:
    """Return the compose template for the selected runtime."""
    return COMPOSE_TEMPLATE_ROOT / runtime / 'docker-compose.yml'


def check_compose_command(container: 'ContainerConfig') -> ComposeCommandResult:
    """Detect the selected container runtime and a usable compose command."""
    runtime = container.ENGINE
    if shutil.which(runtime) is None:
        return ComposeCommandResult(
            command=None, error=f'The {runtime} command was not found. Install {runtime} first.'
        )

    if runtime == 'docker':
        compose_command = ['docker', 'compose']
        compose_result = run_command([*compose_command, 'version'])
        if compose_result.returncode == 0:
            return ComposeCommandResult(command=compose_command)

        return ComposeCommandResult(
            command=None,
            error='Docker is installed, but `docker compose` is unavailable. Install the Docker Compose plugin.',
        )

    if shutil.which('podman-compose') is not None:
        compose_command = ['podman-compose']
        compose_result = run_command([*compose_command, 'version'])
        if compose_result.returncode == 0:
            return ComposeCommandResult(command=compose_command)

    return ComposeCommandResult(
        command=None,
        error='Podman is installed, but `podman-compose` is unavailable. Install `podman-compose` first.',
    )


def _replace_exact_once(content: str, target: str, replacement: str, *, description: str) -> str:
    """Replace one exact template snippet, failing if it is missing or ambiguous."""
    matches = content.count(target)
    if matches != 1:
        msg = f'Expected exactly one {description} entry ({target!r}), found {matches}.'
        raise ValueError(msg)
    return content.replace(target, replacement, 1)


def load_compose_file(
    api_port: int,
    update_port: UpdatePort | None,
    template_file: Path,
) -> ComposeFileResult:
    """Render root docker-compose.yml from the fixed compose template."""
    if not template_file.exists():
        return ComposeFileResult(
            success=False,
            error=f'Compose template {template_file} was not found; project containers cannot be started.',
        )

    content = template_file.read_text(encoding='utf-8')
    updated_port: list[str] = []

    try:
        content = _replace_exact_once(
            content,
            'BACKEND_API_URL: http://host.docker.internal:8000/api/v1',
            f'BACKEND_API_URL: http://host.docker.internal:{api_port}/api/v1',
            description='web-ui BACKEND_API_URL',
        )
        if update_port:
            if update_port.api:
                updated_port.append(f'web-ui BACKEND_API_URL port: {api_port}')
            port_mappings = (
                (update_port.postgres, 5432, 'PostgreSQL host port'),
                (update_port.redis, 6379, 'Redis host port'),
                (update_port.rabbitmq, 5672, 'RabbitMQ host port'),
                (update_port.rustfs, 9000, 'RustFS/S3 host port'),
                (update_port.milvus, 19530, 'Milvus host port'),
                (update_port.web_ui, 3000, 'Web UI host port'),
            )
            for host_port, container_port, label in port_mappings:
                if host_port is None:
                    continue
                content = _replace_exact_once(
                    content,
                    f'- "{container_port}:{container_port}"',
                    f'- "{host_port}:{container_port}"',
                    description=label,
                )
                updated_port.append(f'{label}: {host_port}')
    except ValueError as exc:
        return ComposeFileResult(success=False, error=f'The Compose template has an invalid structure: {exc}')

    COMPOSE_FILE.write_text(content, encoding='utf-8')

    return ComposeFileResult(success=True, written=True, updated_port=updated_port)


def check_exist_container(compose_command: list[str], runtime: str) -> RunningServicesResult:
    """Check whether this compose project already has running services."""
    if runtime == 'docker':
        result = run_command([*compose_command, '-f', str(COMPOSE_FILE), 'ps', '--services', '--status', 'running'])
        if result.returncode != 0:
            return RunningServicesResult(
                success=False,
                services=[],
                error=f'Unable to read Compose service status: {result.stderr.strip()}',
            )
        services = sorted(line.strip() for line in result.stdout.splitlines() if line.strip())
        return RunningServicesResult(success=True, services=services)

    result = run_command([*compose_command, '-f', str(COMPOSE_FILE), 'ps', '--format', 'json'])
    if result.returncode != 0:
        return RunningServicesResult(
            success=False,
            services=[],
            error=f'Unable to read Compose service status: {result.stderr.strip()}',
        )

    try:
        records = _parse_compose_ps_json(result.stdout)
    except (TypeError, ValueError) as exc:
        return RunningServicesResult(success=False, services=[], error=f'Unable to parse Compose service status: {exc}')

    services = sorted(
        {
            service
            for record in records
            if _podman_ps_state(record) == 'running' and (service := _podman_ps_service(record))
        }
    )
    return RunningServicesResult(success=True, services=services)


def _parse_compose_ps_json(output: str) -> list[dict[str, object]]:
    """Parse a JSON array or newline-delimited objects emitted by Compose ps."""
    content = output.strip()
    if not content:
        return []

    try:
        parsed = orjson.loads(content)
    except orjson.JSONDecodeError:
        parsed = [orjson.loads(line) for line in content.splitlines() if line.strip()]

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or any(not isinstance(record, dict) for record in parsed):
        msg = f'Expected a list of JSON objects, got {type(parsed).__name__}'
        raise TypeError(msg)
    return parsed


def _podman_ps_state(record: dict[str, object]) -> str:
    """Return a normalized state from a Podman container record."""
    state = record.get('State', record.get('state', ''))
    return str(state).strip().lower()


def _podman_ps_service(record: dict[str, object]) -> str:
    """Return the podman-compose service label from a Podman container record."""
    labels = record.get('Labels', record.get('labels', {}))
    if isinstance(labels, dict):
        if value := labels.get('io.podman.compose.service'):
            return str(value).strip()
    elif isinstance(labels, str):
        for label in labels.split(','):
            key, separator, value = label.partition('=')
            if separator and key.strip() == 'io.podman.compose.service':
                return value.strip()
    return ''


def check_unready_volume_initializers(compose_command: list[str], runtime: str) -> list[str]:
    """Verify Docker initializer exits. Podman checks the exit codes before starting services."""
    if runtime == 'podman':
        return []
    result = run_command([*compose_command, '-f', str(COMPOSE_FILE), 'ps', '--all', '--format', 'json'])
    if result.returncode != 0:
        return sorted(VOLUME_INIT_SERVICES)

    try:
        records = _parse_compose_ps_json(result.stdout)
    except (TypeError, ValueError):
        return sorted(VOLUME_INIT_SERVICES)

    completed = set()
    for record in records:
        if _podman_ps_state(record) in {'exited', 'stopped'} and record.get('ExitCode') == 0:
            completed.add(str(record.get('Service', '')))
    return sorted(VOLUME_INIT_SERVICES - completed)


def check_unready_services(compose_command: list[str], runtime: str) -> list[str]:
    """Return missing, stopped, or unhealthy project services."""
    running_result = check_exist_container(compose_command, runtime)
    if not running_result.success:
        return sorted(REQUIRED_SERVICES)

    running_services = set(running_result.services)
    unready = set(REQUIRED_SERVICES - running_services)
    unready.update(check_unready_volume_initializers(compose_command, runtime))
    for service, check_service in SERVICE_HEALTH_CHECKS.items():
        if service in running_services and not check_service(compose_command, COMPOSE_FILE):
            unready.add(service)
    return sorted(unready)


def wait_for_project_services(
    compose_command: list[str],
    runtime: str,
    *,
    timeout: float = SERVICE_READY_TIMEOUT_SECONDS,
    poll_interval: float = SERVICE_READY_POLL_SECONDS,
) -> OperationResult:
    """Wait for volume initialization, running services, and dependency health checks."""
    deadline = time.monotonic() + timeout
    while True:
        unready_services = check_unready_services(compose_command, runtime)
        if not unready_services:
            return OperationResult(success=True, message='Project services are ready.')
        if time.monotonic() >= deadline:
            names = ', '.join(unready_services)
            return OperationResult(success=False, error=f'Timed out waiting for project services: {names}')
        time.sleep(poll_interval)


def project_pull_command(compose_command: list[str], runtime: str) -> list[str] | None:
    """Return the pre-pull command for Podman so image pulls can use a proxy without leaking into containers."""
    if runtime != 'podman':
        return None
    return [*compose_command, '-f', str(COMPOSE_FILE), 'pull']


def project_start_commands(compose_command: list[str], runtime: str) -> list[list[str]]:
    """Run Podman volume jobs outside the long-running services' dependency graph."""
    command = [*compose_command, '-f', str(COMPOSE_FILE)]
    up = [*command, 'up', '-d']
    if runtime == 'podman':
        run = [*command, '--profile', 'volume-init', 'run', '--rm', '-T', '--no-deps']
        return [[*run, service] for service in sorted(VOLUME_INIT_SERVICES)] + [up]
    return [up]


def start_project_services(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Start the rendered Compose services using their native command."""
    return subprocess.run(command, check=False, env=env)
