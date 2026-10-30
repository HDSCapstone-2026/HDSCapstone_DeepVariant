#!/usr/bin/env python3
"""Small Singularity CLI adapter for Docker-saved images on the Brev VM.

The production workflow continues to use Singularity/Apptainer. This adapter
exists only for the explicitly unisolated single-host Brev E2E. Image paths
must be ``docker save`` archives with exactly one RepoTag in manifest.json.
GPU commands are serialized because five clients share one L40S.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


def image_ref(archive_path: Path) -> str:
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            manifest = json.load(archive.extractfile("manifest.json"))
    except (OSError, tarfile.TarError, json.JSONDecodeError, AttributeError) as exc:
        raise SystemExit(f"not a readable docker save archive: {archive_path}: {exc}") from exc
    tags = sorted({tag for entry in manifest for tag in entry.get("RepoTags", []) if tag})
    if len(tags) != 1:
        raise SystemExit(f"Docker archive must contain exactly one RepoTag, found: {tags}")
    return tags[0]


def parse_bind(value: str) -> list[tuple[str, str, str]]:
    result = []
    for item in value.split(","):
        fields = item.split(":")
        if len(fields) not in (2, 3) or not fields[0] or not fields[1]:
            raise SystemExit(f"unsupported bind mount {item!r}; expected host:container[:ro|rw]")
        source = str(Path(fields[0]).expanduser().resolve(strict=True))
        destination = fields[1]
        mode = fields[2] if len(fields) == 3 else "rw"
        if mode not in {"ro", "rw"}:
            raise SystemExit(f"unsupported bind mount mode in {item!r}")
        result.append((source, destination, mode))
    return result


def main() -> int:
    args = sys.argv[1:]
    if not args or args.pop(0) != "exec":
        raise SystemExit("usage: singularity_docker_wrapper.py exec [--nv] [--bind host:container] IMAGE.tar COMMAND...")

    use_gpu = False
    binds: list[tuple[str, str, str]] = []
    workdir = os.getcwd()
    envs: list[str] = []
    while args:
        token = args[0]
        if token in {"--nv", "--nvidia"}:
            use_gpu = True
            args.pop(0)
        elif token in {"--bind", "-B"}:
            args.pop(0)
            if not args:
                raise SystemExit(f"{token} requires a value")
            binds.extend(parse_bind(args.pop(0)))
        elif token in {"--pwd", "--cwd"}:
            args.pop(0)
            if not args:
                raise SystemExit(f"{token} requires a value")
            workdir = args.pop(0)
        elif token in {"--env", "-e"}:
            args.pop(0)
            if not args or "=" not in args[0]:
                raise SystemExit(f"{token} requires KEY=VALUE")
            envs.append(args.pop(0))
        elif token == "--cleanenv":
            args.pop(0)
        elif token.startswith("-"):
            raise SystemExit(f"unsupported Singularity option: {token}")
        else:
            break

    if len(args) < 2:
        raise SystemExit("an image archive and command are required")
    archive = Path(args.pop(0)).expanduser().resolve(strict=True)
    command = args
    if not archive.is_file():
        raise SystemExit(f"Docker image archive is not a file: {archive}")
    reference = image_ref(archive)

    # Singularity automatically exposes the current working directory. Mirror
    # that for Nextflow task paths without mounting the VM filesystem broadly.
    cwd = str(Path(workdir).expanduser().resolve(strict=True))
    if not any(destination == cwd for _, destination, _ in binds):
        binds.append((cwd, cwd, "rw"))

    # Checkpoint validation runs inside this same Docker image and calls the
    # wrapper again to execute DeepVariant tools. The nested container already
    # has the image filesystem, GPU access, and the outer call's bind mounts;
    # trying to start another Docker container from inside it fails because
    # the Docker CLI/daemon are host services. Allow same-image nested calls
    # to execute directly, but reject bind remapping that the current container
    # cannot honor.
    if os.environ.get("DVFED_BREV_ACTIVE_IMAGE") == reference:
        for source, destination, _mode in binds:
            if source != destination:
                raise SystemExit(
                    "nested same-image execution cannot remap bind paths: "
                    f"{source}:{destination}"
                )
            if not Path(destination).exists():
                raise SystemExit(
                    "nested same-image execution cannot access requested bind: "
                    f"{destination}"
                )
        nested_env = os.environ.copy()
        for value in envs:
            key, setting = value.split("=", 1)
            nested_env[key] = setting
        return subprocess.run(command, cwd=cwd, env=nested_env, check=False).returncode

    inspect = subprocess.run(["docker", "image", "inspect", reference],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if inspect.returncode:
        subprocess.run(["docker", "load", "--input", str(archive)], check=True)
        subprocess.run(["docker", "image", "inspect", reference], check=True,
                       stdout=subprocess.DEVNULL)

    # `singularity exec` starts the requested command directly; Docker images
    # may define an ENTRYPOINT that would otherwise prepend an unrelated CLI.
    # Keep stdin attached: staging pipes bcftools output between containers,
    # and the Docker default closes stdin even when the caller provides a pipe.
    docker = ["docker", "run", "--rm", "--init", "--interactive", "--entrypoint", "", "--user", f"{os.getuid()}:{os.getgid()}",
              "--workdir", cwd, "--shm-size", "8g", "--env", "HOME=/tmp/dvfed-brev-home",
              "--env", "TMPDIR=/tmp", "--env", f"DVFED_BREV_ACTIVE_IMAGE={reference}"]
    if use_gpu:
        docker.extend(["--gpus", "all"])
    for source, destination, mode in binds:
        docker.extend(["--volume", f"{source}:{destination}:{mode}"])
    for value in envs:
        docker.extend(["--env", value])
    docker.extend([reference, *command])

    if use_gpu:
        lock_path = Path.home() / ".cache" / "dvfed-brev-gpu.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return subprocess.run(docker, check=False).returncode
    return subprocess.run(docker, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
