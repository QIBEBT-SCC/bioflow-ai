import datetime
import threading
import time
from collections.abc import Generator
from contextlib import suppress
from functools import lru_cache
from typing import Any, Optional

import docker
import requests
from docker.errors import APIError, ImageNotFound, NotFound
from docker.types import DeviceRequest, Mount
from loguru import logger

from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.containers._general import (
    CONTAINER_ROOT_USER,
    ContainerCancelledError,
    ContainerCommandTimeoutError,
    ContainerRunSnapshot,
    _strip_ansi_escape_sequences,
)
from bioflow_ai.schemas.tool_config import ImageConfig

client = docker.from_env()
settings = get_settings().container


@lru_cache
def _check_runtime_mode() -> None:
    """Return whether Docker reports that the connected daemon is rootless."""
    security_options = client.info().get('SecurityOptions') or []
    rootless = any(str(option).split(',', maxsplit=1)[0] == 'name=rootless' for option in security_options)
    if not rootless:
        logger.warning('Docker daemon mode: rootful; bind-mount outputs created by container root may be root-owned')


def _check_image(image_cfg: ImageConfig) -> None:
    try:
        client.images.get(image_cfg.get_image())
    except ImageNotFound:
        logger.error(f'image {image_cfg.get_image()} not found, pull from {image_cfg.registry}')
        image_ref = f'{image_cfg.registry}/{image_cfg.namespace}/{image_cfg.repository}'
        auth_config = settings.get_auth_config(image_cfg.registry)
        if auth_config is not None:
            client.images.pull(image_ref, image_cfg.tag, auth_config=auth_config)
        else:
            client.images.pull(image_ref, image_cfg.tag)
        time.sleep(1)


def _read_container_logs(container: Any, *, ensure_ascii: bool) -> str:
    raw_logs = container.logs(stderr=True)
    text = (
        raw_logs.decode('utf-8', errors='replace').rstrip() if isinstance(raw_logs, bytes) else str(raw_logs).rstrip()
    )
    if ensure_ascii:
        return _strip_ansi_escape_sequences(text)
    return text


def _read_container_log_tail(container: Any, *, tail: int = 40, ensure_ascii: bool = True) -> str:
    raw_logs = container.logs(stderr=True, tail=tail)
    text = (
        raw_logs.decode('utf-8', errors='replace').rstrip() if isinstance(raw_logs, bytes) else str(raw_logs).rstrip()
    )
    if ensure_ascii:
        return _strip_ansi_escape_sequences(text)
    return text


def _get_gpu_device_requests() -> list[DeviceRequest] | None:
    if not settings.ENABLE_GPU:
        return None
    gpu_count = -1 if settings.GPU_DEVICES == 'all' else len(settings.GPU_DEVICES.split(','))
    device_requests = [DeviceRequest(count=gpu_count, capabilities=[['gpu']])]
    if settings.GPU_DEVICES != 'all':
        device_requests[0]['device_ids'] = settings.GPU_DEVICES.split(',')
    return device_requests


def run_docker(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[Mount],
    workdir: Optional[str] = None,
    *,
    ensure_ascii: bool = True,
    user: str | None = CONTAINER_ROOT_USER,
    timeout: int | None = None,
    cancel_event: threading.Event | None = None,
    **kwargs,
) -> tuple[int, str]:
    """在docker容器中运行命令并返回执行结果.

    同步运行容器命令, 等待命令执行完成后返回退出状态码和输出日志。
    适用于短时间运行的命令, 容器会在命令执行完成后自动清理。

    Args:
        image_cfg (ImageConfig): 容器镜像设置
        command (str): 容器内执行的命令
        mounts (list[Mount]): 文件挂载列表
        workdir: 命令运行的工作目录
        ensure_ascii: 是否过滤命令行富文本格式
        user: 容器内的用户身份。默认使用容器 root, 由 rootless Docker 映射到 daemon 所属宿主机用户
        timeout: 可选超时时间 (秒); 超时后会终止并清理容器并抛出 ContainerCommandTimeoutError
        cancel_event: 可选取消事件; 置位后会立即终止并清理容器
        **kwargs: 其他容器参数, 如环境变量、端口映射等

    Returns:
        tuple[int, str]: (容器退出状态码, 命令输出日志)
            - 退出状态码: 0表示成功, 非0表示失败
            - 输出日志: 命令的标准输出和错误输出

    Raises:
        ContainerCommandTimeoutError: 命令超过指定超时时间并被终止时抛出
        docker.errors.ContainerError: 容器运行失败时抛出
        docker.errors.ImageNotFound: 镜像不存在且拉取失败时抛出
    """
    _check_runtime_mode()
    _check_image(image_cfg)
    if cancel_event is not None and cancel_event.is_set():
        return -1, ''

    # 处理 GPU 配置
    device_requests = _get_gpu_device_requests()
    if user is not None:
        kwargs['user'] = user

    container = client.containers.run(
        image_cfg.get_image(),
        [command],
        stderr=True,
        entrypoint=['/bin/sh', '-c'],
        working_dir=workdir,
        auto_remove=False,
        detach=True,
        mounts=mounts,
        device_requests=device_requests,
        **kwargs,
    )

    try:
        if timeout is None and cancel_event is None:
            status_code = container.wait()['StatusCode']
        else:
            deadline = time.monotonic() + timeout if timeout is not None else None
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    with suppress(NotFound, APIError):
                        container.kill()
                    return -1, _read_container_logs(container, ensure_ascii=ensure_ascii)
                container.reload()
                if container.status in {'exited', 'dead'}:
                    status_code = container.wait()['StatusCode']
                    break
                remaining = deadline - time.monotonic() if deadline is not None else None
                if timeout is not None and remaining is not None and remaining <= 0:
                    with suppress(NotFound, APIError):
                        container.kill()
                    partial_output = _read_container_logs(container, ensure_ascii=ensure_ascii)
                    raise ContainerCommandTimeoutError(timeout=timeout, output=partial_output)
                sleep_for = min(0.25, remaining) if remaining is not None else 0.25
                if cancel_event is not None:
                    cancel_event.wait(sleep_for)
                else:
                    time.sleep(sleep_for)
        return status_code, _read_container_logs(container, ensure_ascii=ensure_ascii)
    finally:
        if container:
            with suppress(NotFound):
                container.remove(force=True)


def start_docker_command_container(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[Mount],
    workdir: Optional[str] = None,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    labels: dict[str, str] | None = None,
    **kwargs: Any,
) -> str:
    """Start a detached command container without waiting for completion and return its container ID."""
    _check_runtime_mode()
    _check_image(image_cfg)

    device_requests = _get_gpu_device_requests()
    if user is not None:
        kwargs['user'] = user
    if labels is not None:
        kwargs['labels'] = labels

    container = client.containers.run(
        image_cfg.get_image(),
        [command],
        stderr=True,
        entrypoint=['/bin/sh', '-c'],
        working_dir=workdir,
        auto_remove=False,
        detach=True,
        mounts=mounts,
        device_requests=device_requests,
        **kwargs,
    )
    return str(container.id)


def inspect_docker_command_container(
    container_id: str,
    *,
    tail: int = 40,
    ensure_ascii: bool = True,
) -> ContainerRunSnapshot:
    """Inspect a detached command container and return its current status and logs."""
    try:
        container = client.containers.get(container_id)
        container.reload()
    except NotFound:
        return ContainerRunSnapshot(status='missing')

    if container.status in {'exited', 'dead'}:
        try:
            status_code = container.wait()['StatusCode']
            logs = _read_container_logs(container, ensure_ascii=ensure_ascii)
        except NotFound:
            return ContainerRunSnapshot(status='missing')
        return ContainerRunSnapshot(status='exited', exit_code=status_code, log_tail=logs)

    try:
        log_tail = _read_container_log_tail(container, tail=tail, ensure_ascii=ensure_ascii)
    except NotFound:
        return ContainerRunSnapshot(status='missing')
    return ContainerRunSnapshot(status='running', log_tail=log_tail)


def stop_docker_command_container(
    container_id: str,
    *,
    ensure_ascii: bool = True,
) -> str:
    """Kill and remove a detached command container, returning its captured logs."""
    try:
        container = client.containers.get(container_id)
    except NotFound:
        return ''

    with suppress(NotFound, APIError):
        container.reload()
        if container.status not in {'exited', 'dead'}:
            container.kill()
    logs = ''
    with suppress(NotFound, APIError):
        logs = _read_container_logs(container, ensure_ascii=ensure_ascii)
    with suppress(NotFound, APIError):
        container.remove(force=True)
    return logs


def remove_docker_containers_by_label(label_key: str, label_value: str) -> int:
    """Force-remove all Docker containers matching ``label_key=label_value``."""
    removed = 0
    for container in client.containers.list(all=True, filters={'label': f'{label_key}={label_value}'}):
        with suppress(NotFound, APIError):
            container.remove(force=True)
            removed += 1
    return removed


def run_docker_background(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[Mount],
    working_dir: str,
    interval: float = 1.0,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    cancel_event: threading.Event | None = None,
    **kwargs: Any,
) -> Generator[dict[str, Any] | None]:
    """后台运行docker容器, 并实时返回容器资源占用信息.

    在容器内运行长耗时任务, 定期采样并返回容器的资源使用情况,
    包括CPU、内存、网络I/O、块I/O等关键指标。

    Args:
        image_cfg: 容器镜像设置
        command: 容器内执行的命令
        mounts: 文件挂载列表
        working_dir: 工作目录
        interval: 资源采样间隔 (秒), 默认1.0秒
        cancel_event: 可选取消事件; 置位后会立即终止并清理容器
        **kwargs: 其他容器参数

    Yields:
        dict[str, Any]: 当前时刻容器的资源占用信息 (如CPU、内存等)

    Raises:
        ContainerCancelledError: 收到取消信号终止容器时抛出
        RuntimeError: 容器命令以非零退出码结束时抛出
        docker.errors.ImageNotFound: 镜像不存在且拉取失败时抛出
    """
    _check_runtime_mode()
    _check_image(image_cfg)
    if cancel_event is not None and cancel_event.is_set():
        msg = 'Container execution cancelled'
        raise ContainerCancelledError(msg)
    container = None
    cancelled = False

    # 处理 GPU 配置
    device_requests = None
    if settings.ENABLE_GPU:
        gpu_count = -1 if settings.GPU_DEVICES == 'all' else len(settings.GPU_DEVICES.split(','))
        device_requests = [DeviceRequest(count=gpu_count, capabilities=[['gpu']])]
        if settings.GPU_DEVICES != 'all':
            device_requests[0]['device_ids'] = settings.GPU_DEVICES.split(',')
    if user is not None:
        kwargs['user'] = user

    try:
        container = client.containers.run(
            image_cfg.get_image(),
            [command],
            mounts=mounts,
            entrypoint=['/bin/sh', '-c'],
            working_dir=working_dir,
            auto_remove=False,
            detach=True,
            device_requests=device_requests,
            **kwargs,
        )

        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                with suppress(APIError, NotFound):
                    container.kill()
                msg = 'Container execution cancelled'
                raise ContainerCancelledError(msg)
            container.reload()
            if container.status == 'exited':
                break
            stats = container.stats(stream=False)
            yield calculate_docker_stats(stats)  # ty: ignore[invalid-argument-type]
            if cancel_event is not None:
                cancel_event.wait(interval)
            else:
                time.sleep(interval)

        exit_code = container.wait()['StatusCode']
        if exit_code != 0:
            err_msg = f'Container command exited with code {exit_code}: {command}'
            raise RuntimeError(err_msg)

    finally:
        if not cancelled:
            timestamp = datetime.datetime.now(datetime.UTC)
            yield {
                'cpu_usage': 0.0,
                'mem_usage': 0.0,
                'mem_used': 0.0,
                'io_in': 0.0,
                'io_out': 0.0,
                'time': timestamp.strftime('%Y-%m-%dT%H:%M:%S.%f') + '000Z',
            }
        if container:
            with suppress(APIError, NotFound):
                container.remove(force=True)


def create_container(image_cfg: ImageConfig, mounts: list[Mount | dict], **kwargs: int) -> str:
    """创建容器并返回其ID.

    Args:
        image_cfg: 所使用的镜像
        mounts: 外部文件夹挂载
        **kwargs:

    Returns:
        容器的ID

    Raises:
        RuntimeError: 容器启动失败时抛出
    """
    _check_runtime_mode()
    _check_image(image_cfg)

    # 处理 GPU 配置
    device_requests = None
    if settings.ENABLE_GPU:
        gpu_count = -1 if settings.GPU_DEVICES == 'all' else len(settings.GPU_DEVICES.split(','))
        device_requests = [DeviceRequest(count=gpu_count, capabilities=[['gpu']])]
        if settings.GPU_DEVICES != 'all':
            device_requests[0]['device_ids'] = settings.GPU_DEVICES.split(',')

    container = client.containers.create(
        image_cfg.get_image(),
        command='"tail -f /dev/null"',  # 保证容器常驻
        mounts=mounts,
        entrypoint=['/bin/sh', '-c'],
        detach=True,
        user=CONTAINER_ROOT_USER,
        device_requests=device_requests,
        # ty: ignore[invalid-argument-type]
        **kwargs,
    )
    container.start()

    # 等待容器稳定并检查状态
    time.sleep(0.5)
    container.reload()

    if container.status != 'running':
        logs = container.logs().decode('utf-8', errors='replace')
        container.remove(force=True)
        err_msg = f'Container startup failed, status: {container.status}, image: {image_cfg.get_image()}, logs: {logs}'
        raise RuntimeError(err_msg)

    logger.debug(f'create container {container.name}')

    # ty: ignore[invalid-return-type]
    return container.id


def run_docker_by_id(container_id: str, command: str, workdir: Optional[str] = None) -> tuple[int, str]:
    """在特定容器中运行命令并返回结果.

    Args:
        container_id: 目标容器ID
        command: 要运行的指令
        workdir: 命令执行的工作目录

    Returns:
        - int: 运行的状态码
        - str: 日志输出结果 (去除 ANSI 转义序列)
    """
    container = client.containers.get(container_id)

    code, result = container.exec_run(['/bin/sh', '-c', command], tty=False, stream=False, workdir=workdir)
    if isinstance(result, bytes):
        try:
            result = result.decode()
        except UnicodeDecodeError as e:
            result = f'{e}'

    # ty: ignore[unresolved-attribute]
    result = _strip_ansi_escape_sequences(result.strip())
    # ty: ignore[invalid-return-type]
    return code, result


def remove_container(container_id: str) -> None:
    """停止并移除容器.

    Args:
        container_id: 要移除的容器ID
    """
    try:
        container = client.containers.get(container_id)
        container.remove(force=True)
    except NotFound:
        pass
    except requests.exceptions.ReadTimeout:
        pass


def calculate_docker_stats(stats: dict[str, Any]) -> Optional[dict[str, Any]]:
    """提取容器日志中的监控内容.

    从 Docker stats 输出中提取关键的监控指标, 包括CPU利用率、内存利用率、
    实际内存占用、网络I/O状态、块I/O状态等。

    Args:
        stats (dict[str, Any]): Docker stats 原始输出数据

    Returns:
        dict[str, float]: 格式化后的监控指标
            - cpu_usage: CPU 使用百分比
            - mem_usage: 内存使用百分比
            - mem_used: 内存使用量 (MB)
            - io_in: 输入统计
            - io_out: 输出统计
            - uptime_seconds: 日志时间戳

    Raises:
        KeyError: 当 stats 数据结构不符合预期时抛出
        ValueError: 当数值转换失败时抛出
    """
    try:
        # CPU 相关参数
        try:
            cpu_usage = (
                stats['cpu_stats']['cpu_usage']['total_usage'] - stats['precpu_stats']['cpu_usage']['total_usage']
            )
            system_cpu_usage = stats['cpu_stats']['system_cpu_usage'] - stats['precpu_stats']['system_cpu_usage']
            cpu_percent = (cpu_usage / system_cpu_usage) * 100.0 if system_cpu_usage > 0 else 0.0
        except TypeError:
            cpu_percent = 0.0

        # 内存相关参数
        try:
            mem_usage = stats['memory_stats']['usage']
            mem_limit = stats['memory_stats']['limit']
            mem_percent = (mem_usage / mem_limit) * 100.0 if mem_limit > 0 else 0.0
            mem_used_mb = mem_usage / (1024 * 1024)  # Convert to MB
        except TypeError:
            mem_percent = 0.0
            mem_used_mb = 0.0

        # IO 相关参数
        try:
            io_in = 0
            io_out = 0
            for io_stat in stats['blkio_stats']['io_service_bytes_recursive']:
                if io_stat['op'] == 'read':
                    io_in = io_stat['value']
                elif io_stat['op'] == 'write':
                    io_out = io_stat['value']
        except TypeError:
            io_in = 0
            io_out = 0

        # timestamp
        timestamp = stats['read']

        return {
            'cpu_usage': cpu_percent,
            'mem_usage': mem_percent,
            'mem_used': mem_used_mb,
            'io_in': io_in / (1024 * 1024),
            'io_out': io_out / (1024 * 1024),
            'time': timestamp,
        }
    except KeyError:
        return None
