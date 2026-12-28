"""Execute commands through the local Docker or Podman CLI."""

import shutil
import subprocess
from functools import cache
from pathlib import Path

type Mounts = dict[str, tuple[Path, bool]]  # container target -> (host source, writable)


@cache
def detect(runtime: str) -> str:
    """Locate the requested runtime, preferring Docker in automatic mode."""
    for name in ('docker', 'podman') if runtime == 'auto' else (runtime,):
        if executable := shutil.which(name):
            return executable
    msg = f'Container runtime unavailable ({runtime}). Install Docker or Podman.'
    raise FileNotFoundError(msg)


def run(runtime: str, image: str, mounts: Mounts, workdir: str, command: str, log: Path) -> None:
    """Stream combined output to the node log and stop on container errors."""
    args = [detect(runtime), 'run', '--rm', '--entrypoint', '/bin/sh', '-w', workdir]
    for target, (source, writable) in mounts.items():
        args.extend(['-v', f'{source}:{target}:{"rw" if writable else "ro"}'])
    args.extend([image, '-c', command])
    with log.open('wb') as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        msg = f'{image} exited with status {result.returncode}. See {log}'
        raise RuntimeError(msg)
