import asyncio
import threading

from docker.types import Mount

from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.containers._general import (
    CONTAINER_ROOT_USER,
    ContainerCancelledError,
    ContainerCommandTimeoutError,
    ContainerMount,
    ContainerRunSnapshot,
)
from bioflow_ai.schemas.tool_config import ImageConfig


def _convert_to_podman_mount(mounts: list[ContainerMount]) -> list[dict]:
    return [
        {'type': 'bind', 'target': m.target, 'source': m.source, 'read_only': m.read_only, 'relabel': 'z'}
        for m in mounts
    ]


def _convert_to_docker_mount(mounts: list[ContainerMount]) -> list[Mount]:
    return [Mount(target=m.target, source=m.source, type='bind', read_only=m.read_only) for m in mounts]


def create_container(image: ImageConfig, mounts: list[ContainerMount]) -> str:
    """Create container by image."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import create_container

        container_id = create_container(image, _convert_to_podman_mount(mounts))
    else:
        from bioflow_ai.infrastructure.containers.docker import create_container

        container_id = create_container(image, _convert_to_docker_mount(mounts))  # ty: ignore[invalid-argument-type]

    return container_id


def run_command(
    image_cfg: ImageConfig,
    mounts: list[ContainerMount],
    command: str,
    workdir: str | None = None,
    *,
    ensure_ascii: bool = True,
    user: str | None = CONTAINER_ROOT_USER,
    timeout: int | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[int, str]:
    """Execute shell commands within a specified container environment.

    Args:
        image_cfg: An image configuration object containing the name of the image to run and related metadata.
        mounts: A list of mount configurations defining file/directory
        command: The full command string to be executed inside the container.
        workdir: The working directory of command execution.
        ensure_ascii: Whether to ensure the output is ASCII-encoded. Defaults to True.
        user: User identity inside the container. Defaults to container root; the rootless runtime maps it to the host user that owns the daemon.
        timeout: Optional execution timeout in seconds. When exceeded, the container is killed and ContainerCommandTimeoutError is raised.
        cancel_event: Optional event signalling caller cancellation so the running container is killed promptly.

    Returns:
        A tuple containing two elements:
            - status (int): The exit status code after command execution (0 typically indicates success).
            - output (str): The standard output and standard error content after command execution.
    """
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import run_podman

        status, output = run_podman(
            image_cfg,
            command,
            _convert_to_podman_mount(mounts),
            workdir,
            user=user,
            timeout=timeout,
            cancel_event=cancel_event,
        )
    else:
        from bioflow_ai.infrastructure.containers.docker import run_docker

        status, output = run_docker(
            image_cfg,
            command,
            _convert_to_docker_mount(mounts),
            workdir,
            ensure_ascii=ensure_ascii,
            user=user,
            timeout=timeout,
            cancel_event=cancel_event,
        )

    return status, output


def start_command_container(
    image_cfg: ImageConfig,
    mounts: list[ContainerMount],
    command: str,
    workdir: str | None = None,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    labels: dict[str, str] | None = None,
) -> str:
    """Start a detached command container and return its container ID."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import start_podman_command_container

        return start_podman_command_container(
            image_cfg,
            command,
            _convert_to_podman_mount(mounts),
            workdir,
            user=user,
            labels=labels,
        )

    from bioflow_ai.infrastructure.containers.docker import start_docker_command_container

    return start_docker_command_container(
        image_cfg,
        command,
        _convert_to_docker_mount(mounts),
        workdir,
        user=user,
        labels=labels,
    )


def inspect_command_container(
    container_id: str,
    *,
    tail: int = 40,
    ensure_ascii: bool = True,
) -> ContainerRunSnapshot:
    """Inspect a detached command container and return its current status and logs."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import inspect_podman_command_container

        return inspect_podman_command_container(container_id, tail=tail, ensure_ascii=ensure_ascii)

    from bioflow_ai.infrastructure.containers.docker import inspect_docker_command_container

    return inspect_docker_command_container(container_id, tail=tail, ensure_ascii=ensure_ascii)


def stop_command_container(
    container_id: str,
    *,
    ensure_ascii: bool = True,
) -> str:
    """Kill and remove a detached command container, returning its captured logs."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import stop_podman_command_container

        return stop_podman_command_container(container_id, ensure_ascii=ensure_ascii)

    from bioflow_ai.infrastructure.containers.docker import stop_docker_command_container

    return stop_docker_command_container(container_id, ensure_ascii=ensure_ascii)


def remove_containers_by_label(label_key: str, label_value: str) -> int:
    """Force-remove all containers matching ``label_key=label_value``."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import remove_podman_containers_by_label

        return remove_podman_containers_by_label(label_key, label_value)

    from bioflow_ai.infrastructure.containers.docker import remove_docker_containers_by_label

    return remove_docker_containers_by_label(label_key, label_value)


async def run_command_async(
    image_cfg: ImageConfig,
    mounts: list[ContainerMount],
    command: str,
    workdir: str | None = None,
    *,
    ensure_ascii: bool = True,
    user: str | None = CONTAINER_ROOT_USER,
    timeout: int | None = None,
) -> tuple[int, str]:
    """Run a blocking container command without blocking the asyncio event loop.

    Docker and Podman SDK calls are synchronous, including image pulls and the
    wait for command completion. Running them in a worker thread keeps unrelated
    tasks such as Redis lock renewal and agent heartbeats schedulable.

    Cancellation signals ``cancel_event`` so the running container is killed
    promptly and waits for the worker to remove the container before propagating.
    """
    cancel_event = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            run_command,
            image_cfg,
            mounts,
            command,
            workdir,
            ensure_ascii=ensure_ascii,
            user=user,
            timeout=timeout,
            cancel_event=cancel_event,
        ),
        name='container-command',
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
        if not worker.cancelled():
            worker.exception()
        raise


def run_command_background(  # noqa: ANN201
    image_cfg: ImageConfig,
    command: str,
    mounts: list[ContainerMount],
    working_dir: str,
    interval: float = 1.0,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    cancel_event: threading.Event | None = None,
):
    """后台运行容器命令, 实时 yield 资源占用统计, 自动分发到 podman 或 docker."""
    if get_settings().container.ENGINE == 'podman':
        from bioflow_ai.infrastructure.containers.podman import run_podman_background

        yield from run_podman_background(
            image_cfg,
            command,
            _convert_to_podman_mount(mounts),
            interval=interval,
            workdir=working_dir,
            user=user,
            cancel_event=cancel_event,
        )
    else:
        from bioflow_ai.infrastructure.containers.docker import run_docker_background

        yield from run_docker_background(
            image_cfg,
            command,
            _convert_to_docker_mount(mounts),
            working_dir,
            interval=interval,
            user=user,
            cancel_event=cancel_event,
        )


def run_command_in_container(container_id: str, command: str, workdir: str | None = None) -> tuple[int, str]:
    """在已经创建的容器中运行命令."""
    if get_settings().container.ENGINE == 'docker':
        from bioflow_ai.infrastructure.containers.docker import run_docker_by_id

        code, out = run_docker_by_id(container_id, command, workdir)
    else:
        from bioflow_ai.infrastructure.containers.podman import run_podman_by_id

        code, out = run_podman_by_id(container_id, command, workdir)

    return code, out


def remove_container(container_id: str) -> None:
    """移除指定容器."""
    if get_settings().container.ENGINE == 'docker':
        from bioflow_ai.infrastructure.containers.docker import remove_container

        remove_container(container_id)
    else:
        from bioflow_ai.infrastructure.containers.podman import remove_container

        remove_container(container_id)


__all__ = [
    'CONTAINER_ROOT_USER',
    'ContainerCancelledError',
    'ContainerCommandTimeoutError',
    'ContainerMount',
    'ContainerRunSnapshot',
    'create_container',
    'inspect_command_container',
    'remove_container',
    'remove_containers_by_label',
    'run_command',
    'run_command_async',
    'run_command_background',
    'run_command_in_container',
    'start_command_container',
    'stop_command_container',
]
