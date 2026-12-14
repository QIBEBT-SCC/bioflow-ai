import datetime
import threading
import time
from collections.abc import Generator
from contextlib import suppress
from functools import lru_cache
from typing import Any, Optional

import psutil
from loguru import logger
from podman import PodmanClient
from podman.domain.containers import Container
from podman.errors import APIError, ImageNotFound, NotFound

from bioflow_ai.core.config import get_settings
from bioflow_ai.infrastructure.containers._general import (
    CONTAINER_ROOT_USER,
    ContainerCancelledError,
    ContainerCommandTimeoutError,
    ContainerRunSnapshot,
    _strip_ansi_escape_sequences,
)
from bioflow_ai.schemas.tool_config import ImageConfig
from bioflow_ai.utils.system import get_cpu_cores


@lru_cache
def _check_runtime_mode() -> None:
    """Warn when the connected Podman service is not rootless."""
    with PodmanClient() as client:
        host = client.info().get('host') or {}
        security = host.get('security') or {}
        if security.get('rootless') is not True:
            logger.warning(
                'Podman service mode: rootful; bind-mount outputs created by container root may be root-owned'
            )


def _check_image(client: PodmanClient, image_cfg: ImageConfig) -> None:
    """检查镜像是否存在.

    若不存在镜像, 会进行拉取, 并根据registry设置相应的身份验证

    Args:
        client: Podman client
        image_cfg: 镜像设置
    """
    try:
        client.images.get(image_cfg.get_image())
    except ImageNotFound:
        logger.error(f'image {image_cfg.get_image()} not found, pull from {image_cfg.registry}.')
        image_ref = f'{image_cfg.registry}/{image_cfg.namespace}/{image_cfg.repository}'
        auth_config = get_settings().container.get_auth_config(image_cfg.registry)
        if auth_config is not None:
            client.images.pull(image_ref, image_cfg.tag, auth_config=auth_config, progress_bar=True)
        else:
            client.images.pull(image_ref, image_cfg.tag, progress_bar=True)


def _get_gpu_devices() -> list[str]:
    """Return Podman CDI device names configured for container creation."""
    settings = get_settings().container
    if not settings.ENABLE_GPU:
        return []
    if settings.GPU_DEVICES == 'all':
        return ['nvidia.com/gpu=all']
    return [f'nvidia.com/gpu={gpu_id}' for gpu_id in settings.GPU_DEVICES.split(',')]


def _read_container_logs(container: Container, *, ensure_ascii: bool = False) -> str:
    raw_logs = container.logs()
    log = raw_logs if isinstance(raw_logs, bytes) else b''.join(raw_logs)
    text = log.decode('utf-8', errors='replace').rstrip()
    return _strip_ansi_escape_sequences(text) if ensure_ascii else text


def _read_container_log_tail(container: Container, *, tail: int = 40, ensure_ascii: bool = True) -> str:
    try:
        raw_logs = container.logs(tail=tail)
        log = raw_logs if isinstance(raw_logs, bytes) else b''.join(raw_logs)
        text = log.decode('utf-8', errors='replace').rstrip()
    except TypeError:
        lines = _read_container_logs(container).splitlines()
        text = '\n'.join(lines[-tail:])
    return _strip_ansi_escape_sequences(text) if ensure_ascii else text


def run_podman(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[dict],
    workdir: Optional[str] = None,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    timeout: int | None = None,
    cancel_event: threading.Event | None = None,
    **kwargs: Any,
) -> tuple[int, str]:
    """在podman容器中运行命令并返回执行结果.

    同步运行容器命令, 等待命令执行完成后返回退出状态码和输出日志。
    适用于短时间运行的命令, 容器会在命令执行完成后自动清理。

    Args:
        image_cfg: 容器镜像设置
        command: 容器内执行的命令
        mounts: 文件挂载列表
        workdir: 命令运行的工作目录
        user: 容器内的用户身份。默认使用容器 root, 由 rootless Podman 映射到 service 所属宿主机用户
        timeout: 可选超时时间 (秒); 超时后会终止并清理容器并抛出 ContainerCommandTimeoutError
        cancel_event: 可选取消事件; 置位后会立即终止并清理容器
        **kwargs: 其他容器参数, 如环境变量、端口映射等

    Returns:
        tuple[int, str]: (容器退出状态码, 命令输出日志)
            - 退出状态码: 0表示成功, 非0表示失败
            - 输出日志: 命令的标准输出和错误输出

    Raises:
        ContainerCommandTimeoutError: 命令超过指定超时时间并被终止时抛出
        podman.errors.ContainerError: 容器运行失败时抛出
        podman.errors.ImageNotFound: 镜像不存在且拉取失败时抛出
        AssertionError: Podman客户端连接失败时抛出
    """
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        _check_runtime_mode()
        _check_image(client, image_cfg)
        if cancel_event is not None and cancel_event.is_set():
            return -1, ''

        if user is not None:
            kwargs['user'] = user

        container: Container | None = None
        try:
            run_result = client.containers.run(
                image_cfg.get_image(),
                command,
                mounts=mounts,
                entrypoint=['/bin/sh', '-c'],
                remove=False,
                detach=True,
                workdir=workdir,
                devices=_get_gpu_devices(),
                **kwargs,
            )
            if not isinstance(run_result, Container):
                raise TypeError
            container = run_result
            if timeout is None and cancel_event is None:
                status_code = container.wait()
            else:
                deadline = time.monotonic() + timeout if timeout is not None else None
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        with suppress(APIError):
                            container.kill()
                        return -1, _read_container_logs(container)
                    container.reload()
                    if container.status in {'exited', 'stopped', 'dead'}:
                        status_code = container.wait()
                        break
                    remaining = deadline - time.monotonic() if deadline is not None else None
                    if timeout is not None and remaining is not None and remaining <= 0:
                        with suppress(APIError):
                            container.kill()
                        partial_output = _read_container_logs(container)
                        raise ContainerCommandTimeoutError(timeout=timeout, output=partial_output)
                    sleep_for = min(0.25, remaining) if remaining is not None else 0.25
                    if cancel_event is not None:
                        cancel_event.wait(sleep_for)
                    else:
                        time.sleep(sleep_for)
            return status_code, _read_container_logs(container)
        finally:
            if container:
                with suppress(APIError):
                    container.remove(force=True)


def start_podman_command_container(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[dict],
    workdir: Optional[str] = None,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    labels: dict[str, str] | None = None,
    **kwargs: Any,
) -> str:
    """Start a detached Podman command container without waiting for completion and return its ID."""
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        _check_runtime_mode()
        _check_image(client, image_cfg)
        if user is not None:
            kwargs['user'] = user
        if labels is not None:
            kwargs['labels'] = labels

        run_result = client.containers.run(
            image_cfg.get_image(),
            command,
            mounts=mounts,
            entrypoint=['/bin/sh', '-c'],
            remove=False,
            detach=True,
            workdir=workdir,
            devices=_get_gpu_devices(),
            **kwargs,
        )
        if not isinstance(run_result, Container):
            raise TypeError
        return str(run_result.id)


def inspect_podman_command_container(
    container_id: str,
    *,
    tail: int = 40,
    ensure_ascii: bool = True,
) -> ContainerRunSnapshot:
    """Inspect a detached Podman command container and return its status and logs."""
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError
        try:
            container = client.containers.get(container_id)
            container.reload()
        except NotFound:
            return ContainerRunSnapshot(status='missing')

        if container.status in {'exited', 'stopped', 'dead'}:
            try:
                status_code = container.wait()
                logs = _read_container_logs(container, ensure_ascii=ensure_ascii)
            except NotFound:
                return ContainerRunSnapshot(status='missing')
            return ContainerRunSnapshot(status='exited', exit_code=status_code, log_tail=logs)

        try:
            log_tail = _read_container_log_tail(container, tail=tail, ensure_ascii=ensure_ascii)
        except NotFound:
            return ContainerRunSnapshot(status='missing')
        return ContainerRunSnapshot(status='running', log_tail=log_tail)


def stop_podman_command_container(
    container_id: str,
    *,
    ensure_ascii: bool = True,
) -> str:
    """Kill and remove a detached Podman command container, returning its captured logs."""
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError
        try:
            container = client.containers.get(container_id)
        except NotFound:
            return ''

        with suppress(NotFound, APIError):
            container.reload()
            if container.status not in {'exited', 'stopped', 'dead'}:
                container.kill()
        logs = ''
        with suppress(NotFound, APIError):
            logs = _read_container_logs(container, ensure_ascii=ensure_ascii)
        with suppress(NotFound, APIError):
            container.remove(force=True)
        return logs


def remove_podman_containers_by_label(label_key: str, label_value: str) -> int:
    """Force-remove all Podman containers matching ``label_key=label_value``."""
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError
        removed = 0
        for container in client.containers.list(all=True, filters={'label': f'{label_key}={label_value}'}):
            with suppress(NotFound, APIError):
                container.remove(force=True)
                removed += 1
        return removed


def run_podman_background(
    image_cfg: ImageConfig,
    command: str,
    mounts: list[dict],
    interval: float = 1.0,
    workdir: Optional[str] = None,
    *,
    user: str | None = CONTAINER_ROOT_USER,
    cancel_event: threading.Event | None = None,
    **kwargs: Any,
) -> Generator[dict[str, Any] | None]:
    """后台运行podman容器, 并实时返回容器资源占用信息.

    在容器内运行长耗时任务, 定期采样并返回容器的资源使用情况,
    包括CPU、内存、网络I/O、块I/O等关键指标。

    Args:
        image_cfg: 容器镜像设置
        command: 容器内执行的命令
        mounts: 文件挂载列表
        interval: 资源采样间隔 (s), 默认1.0秒
        workdir: 命令运行的工作目录
        cancel_event: 可选取消事件; 置位后会立即终止并清理容器
        **kwargs: 其他容器参数

    Yields:
        dict[str, Any] | None: 当前时刻容器的资源占用信息, 容器在采样时已停止则返回 None

    Raises:
        ContainerCancelledError: 收到取消信号终止容器时抛出
        RuntimeError: 容器命令以非零退出码结束时抛出
        podman.errors.ImageNotFound: 镜像不存在且拉取失败时抛出
    """
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        _check_runtime_mode()
        _check_image(client, image_cfg)
        if cancel_event is not None and cancel_event.is_set():
            msg = 'Container execution cancelled'
            raise ContainerCancelledError(msg)
        container: Container | None = None
        cancelled = False

        if user is not None:
            kwargs['user'] = user

        try:
            run_result = client.containers.run(
                image_cfg.get_image(),
                command,
                mounts=mounts,
                entrypoint=['/bin/sh', '-c'],
                remove=False,
                detach=True,
                workdir=workdir,
                devices=_get_gpu_devices(),
                **kwargs,
            )
            if not isinstance(run_result, Container):
                raise TypeError
            container = run_result

            container_info = container.inspect()
            start_time = datetime.datetime.fromisoformat(container_info['State']['StartedAt'])
            pid = container_info['State']['Pid']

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

                try:
                    stat = container.stats(stream=False, decode=True)
                except APIError:
                    yield None
                else:
                    yield calculate_podman_stats(stat, start_time, pid) if isinstance(stat, dict) else None
                if cancel_event is not None:
                    cancel_event.wait(interval)
                else:
                    time.sleep(interval)
            exit_code = container.wait()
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


def create_container(
    image_cfg: ImageConfig,
    mounts: list[dict],
    *,
    debug: bool = False,
    **kwargs: int,
) -> str:
    """创建容器并返回其ID.

    Args:
        image_cfg: 所使用的镜像
        mounts: 外部文件夹挂载
        debug: 是否显示调试信息
        **kwargs:

    Returns:
        容器的ID
    """
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        _check_runtime_mode()
        _check_image(client, image_cfg)

        container = client.containers.create(
            image_cfg.get_image(),
            command='tail -f /dev/null',  # 保证容器常驻
            mounts=mounts,
            entrypoint=['/bin/sh', '-c'],
            remove=False,
            detach=True,
            user=CONTAINER_ROOT_USER,
            devices=_get_gpu_devices(),
            **kwargs,
        )
        container.start()
        if debug:
            logger.debug(f'create container {container.name}')

        return container.id


def run_podman_by_id(
    container_id: str,
    command: str,
    workdir: Optional[str] = None,
) -> tuple[int, str]:
    """在特定容器中运行命令并返回结果.

    Args:
        container_id: 目标容器ID
        command: 要运行的指令
        workdir: 命令执行的工作目录

    Returns:
        - int: 运行的状态码
        - str: 日志输出结果
    """
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        container = client.containers.get(container_id)
        exec_kwargs: dict[str, Any] = {'tty': False, 'stream': False}
        if workdir is not None:
            exec_kwargs['workdir'] = workdir
        code, raw_result = container.exec_run(['/bin/sh', '-c', command], **exec_kwargs)
        if isinstance(raw_result, bytes):
            try:
                result = raw_result.decode()
            except UnicodeDecodeError as e:
                result = f'{e}'
        elif isinstance(raw_result, str):
            result = raw_result
        else:
            result = str(raw_result)

        result = _strip_ansi_escape_sequences(result.strip())
        return (code if code is not None else -1), result


def remove_container(container_id: str) -> None:
    """停止并移除容器.

    Args:
        container_id: 要移除的容器ID
    """
    with PodmanClient() as client:
        if not client.ping():
            raise RuntimeError

        container = client.containers.get(container_id)
        container.remove(force=True)


def calculate_podman_stats(stats: dict[str, Any], start_time: datetime.datetime, pid: int) -> Optional[dict[str, Any]]:
    """提取容器日志中的监控内容.

    从 Podman stats 输出中提取关键的监控指标, 包括CPU利用率、内存利用率、
    实际内存占用、网络I/O状态、块I/O状态等。

    Args:
        stats (dict[str, Any]): Podman stats 原始输出数据
        start_time: 容器开始时间
        pid: 容器的宿主机pid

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
    if 'Stats' not in stats or not stats['Stats']:
        logger.error("Stats data is empty or missing 'Stats' key")
        return None

    try:
        container_stats: dict[str, Any] = stats['Stats'][0]

        # CPU 相关指标
        cpu_percent = container_stats.get('CPU', 0.0) / get_cpu_cores()

        # 内存相关指标
        mem_percent = container_stats.get('MemPerc', 0.0) * 100
        mem_used_mb = container_stats.get('MemUsage', 0.0) / (1024 * 1024)

        # IO 相关指标
        try:
            p = psutil.Process(pid)

            io_in = sum([sub_p.io_counters().read_bytes for sub_p in p.children()])
            io_out = sum([sub_p.io_counters().write_bytes for sub_p in p.children()])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            # logger.error(f'PID {pid} not found, skipping.')
            io_in = 0
            io_out = 0

        # 运行时间
        timestamp = start_time + datetime.timedelta(milliseconds=container_stats.get('Duration', 0.0) / 1000_000)

        return {
            'cpu_usage': cpu_percent,
            'mem_usage': mem_percent,
            'mem_used': mem_used_mb,
            'io_in': io_in / (1024 * 1024),
            'io_out': io_out / (1024 * 1024),
            'time': timestamp.strftime('%Y-%m-%dT%H:%M:%S.%f') + '000Z',
        }

    except (KeyError, ValueError, TypeError) as e:
        logger.error(f'Failed to format container stats: {e}')
        return None
