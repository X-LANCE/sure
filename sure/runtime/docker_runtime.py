#!/usr/bin/env python3
"""Resolve, probe, and invoke the host Docker CLI for every SURE stage.

Three skills used to answer "which docker?" differently: onboard and infer each
carried a copy of the resolver, and approve called the bare name ``docker``,
which is a PATH lookup. On the host that reported the incident, onboard used
the site shim while approve used a wrapper that printed its failure to stdout
and still exited 0, so the audit recorded a container smoke that never ran.

The resolver is the single answer to that question now. It reads the same
explicit overrides every stage already documents, a repository pin file, and
only then falls back to fixed system paths and PATH. Whatever it returns is an
absolute executable that the caller keeps for its whole lifetime; a bare name
is never returned, because a name resolved twice can resolve to two programs.

Failure text is a second line of defence, not the gate: a wrapper that prints
``Error response from daemon: ...`` or ``argument list too long`` and exits 0
is reported as a swallowed failure so a caller can refuse it.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
PIN_PATH = Path(".sure") / "docker-bin"
SHARED_DOCKER_BIN_ENV = "SURE_DOCKER_BIN"
STAGE_DOCKER_BIN_ENV = {
    "onboard": "SURE_ONBOARD_DOCKER_BIN",
    "infer": "SURE_EVAL_DOCKER_BIN",
    "approve": "SURE_APPROVE_DOCKER_BIN",
}
SYSTEM_DOCKER_CANDIDATES = (
    Path("/usr/bin/docker"),
    Path("/usr/local/bin/docker"),
    Path("/bin/docker"),
)

# A wrapper that returns 0 while printing a failure. The daemon and CLI
# messages are matched at line start so a model's own output cannot easily
# imitate them, except for the two phrases that only a wrapper produces.
WRAPPER_FAILURE_PATTERNS = (
    (re.compile(r"(?m)^\s*Error response from daemon\s*:"), "daemon error"),
    (re.compile(r"(?i)client version\s+\S+\s+is too new"), "client API too new"),
    (re.compile(r"(?i)Maximum supported API version is"), "client API too new"),
    (re.compile(r"(?i)argument list too long"), "exec argument list too long"),
    (re.compile(r"(?m)^\s*Error: exit status [1-9][0-9]*\s*$"), "inner exit status"),
    (re.compile(r"(?m)^\s*启动命令失败"), "wrapper start failure"),
    (re.compile(r"(?i)^\s*Cannot connect to the Docker daemon"), "daemon unreachable"),
    (re.compile(r"(?i)permission denied while trying to connect to the docker"), "daemon permission"),
)

API_MISMATCH_RE = re.compile(
    r"(?i)(client version\s+\S+\s+is too new|Maximum supported API version is)"
)
API_VERSION_RE = re.compile(r"(?i)^\s*API version:\s*(\S+)\s*$")
VERSION_RE = re.compile(r"(?i)^\s*Version:\s*(\S+)\s*$")
SECTION_RE = re.compile(r"(?i)^\s*(Client|Server)\s*:")


class DockerError(ValueError):
    """A Docker call that a caller must not treat as success."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class DockerRuntime:
    """The resolved client, plus the rule that selected it.

    ``command`` is a tuple so a test can inject ``[sys.executable, fake.py]``;
    production always resolves a single absolute executable.
    """

    command: tuple[str, ...]
    source: str
    requested_api_version: str | None = None

    @property
    def binary(self) -> str:
        return self.command[0]


@dataclass(frozen=True)
class DockerProbe:
    client_version: str | None
    client_api: str | None
    server_version: str | None
    server_api: str | None
    output_sha256: str

    def as_evidence(self, runtime: DockerRuntime) -> dict[str, object]:
        return {
            "binary": runtime.binary,
            "command": list(runtime.command),
            "source": runtime.source,
            "requested_api_version": runtime.requested_api_version,
            "client_version": self.client_version,
            "client_api": self.client_api,
            "server_version": self.server_version,
            "server_api": self.server_api,
            "version_output_sha256": self.output_sha256,
        }


@dataclass(frozen=True)
class DockerInvocation:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    failure_text: str | None

    def tail(self, limit: int = 2000) -> str:
        combined = "\n".join(part for part in (self.stderr.strip(), self.stdout.strip()) if part)
        return combined[-limit:]


def _executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _from_override(env_name: str, raw: str, environ: Mapping[str, str]) -> DockerRuntime:
    value = raw.strip()
    if not value:
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"{env_name} is empty")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"{env_name} must be an absolute path: {value}")
    if not _executable_file(path):
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"{env_name} is not executable: {path}")
    return DockerRuntime((str(path),), f"env:{env_name}", environ.get("DOCKER_API_VERSION") or None)


def _from_pin(repo_root: Path, environ: Mapping[str, str]) -> DockerRuntime | None:
    pin = repo_root / PIN_PATH
    if not pin.is_file():
        return None
    try:
        lines = [line.strip() for line in pin.read_text(encoding="utf-8").splitlines()]
    except OSError as exc:
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"cannot read {PIN_PATH}: {exc}") from exc
    configured = next((line for line in lines if line and not line.startswith("#")), "")
    if not configured:
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"{PIN_PATH} is empty")
    configured = configured.strip("'\"")
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = (repo_root / path).resolve()
    if not _executable_file(path):
        raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"{PIN_PATH} is not an executable file: {path}")
    return DockerRuntime((str(path),), f"pin:{PIN_PATH.as_posix()}", environ.get("DOCKER_API_VERSION") or None)


def resolve_docker_runtime(
    stage: str | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    repo_root: Path | None = None,
    candidates: Sequence[Path] = SYSTEM_DOCKER_CANDIDATES,
) -> DockerRuntime:
    """Resolve the Docker client for one stage.

    Priority: the stage's own override, the shared override, the repository
    pin, the fixed system paths, then PATH. The system paths stay ahead of PATH
    because that is the order onboard and infer already shipped; the point of
    this change is that approve now follows it instead of bypassing it.
    """

    env = os.environ if environ is None else environ
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    stage_env = STAGE_DOCKER_BIN_ENV.get(stage or "")
    for env_name in (stage_env, SHARED_DOCKER_BIN_ENV):
        if env_name and env.get(env_name, "").strip():
            return _from_override(env_name, str(env[env_name]), env)
    pinned = _from_pin(root, env)
    if pinned is not None:
        return pinned
    for candidate in candidates:
        if _executable_file(candidate):
            return DockerRuntime((str(candidate),), f"system:{candidate}", env.get("DOCKER_API_VERSION") or None)
    found = which("docker")
    if found:
        path = Path(found)
        if not path.is_absolute():
            raise DockerError("DOCKER_RUNTIME_UNRESOLVED", f"docker on PATH is not an absolute path: {path}")
        return DockerRuntime((str(path),), "path:docker", env.get("DOCKER_API_VERSION") or None)
    raise DockerError(
        "DOCKER_RUNTIME_UNRESOLVED",
        "no Docker client found; set SURE_DOCKER_BIN, the stage override, or "
        f"write an executable path to {PIN_PATH.as_posix()}",
    )


def api_mismatch(*texts: str) -> bool:
    """True when the client was refused for requesting a too-new API version."""
    return any(API_MISMATCH_RE.search(text) for text in texts)


def wrapper_failure(stdout: str, stderr: str) -> str | None:
    """Return a short description of failure text a zero exit code hides."""
    for text in (stdout, stderr):
        for pattern, label in WRAPPER_FAILURE_PATTERNS:
            match = pattern.search(text)
            if match:
                return f"{label}: {match.group(0).strip()}"
    return None


def run_docker(
    runtime: DockerRuntime,
    args: Sequence[str],
    *,
    timeout: float,
    env: Mapping[str, str] | None = None,
) -> DockerInvocation:
    command = (*runtime.command, *args)
    completed = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=dict(env) if env is not None else None,
    )
    return DockerInvocation(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        failure_text=wrapper_failure(completed.stdout or "", completed.stderr or ""),
    )


def parse_version_output(text: str) -> dict[str, str | None]:
    """Read client/server version and API from ``docker version`` output.

    The site shim prints a client banner with no API version at all, so a
    missing client API is recorded as None rather than treated as a failure.
    """
    section: str | None = None
    values: dict[str, str | None] = {
        "client_version": None,
        "client_api": None,
        "server_version": None,
        "server_api": None,
    }
    for line in text.splitlines():
        header = SECTION_RE.match(line)
        if header:
            section = header.group(1).lower()
            continue
        if section is None:
            continue
        api = API_VERSION_RE.match(line)
        if api:
            values[f"{section}_api"] = api.group(1)
            continue
        version = VERSION_RE.match(line)
        if version:
            values[f"{section}_version"] = version.group(1)
    return values


def probe_docker(runtime: DockerRuntime, *, timeout: float = 30.0) -> DockerProbe:
    """Ask the selected client who it is before any state-changing call.

    A probe is diagnostic, but a client that cannot run at all is not usable:
    ``docker version`` must execute. Output it cannot parse is recorded, not
    treated as a failure, because the shim's own banner is not machine output.
    """
    try:
        invocation = run_docker(runtime, ("version",), timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise DockerError("DOCKER_CLIENT_UNUSABLE", f"{runtime.binary} version failed: {exc}") from exc
    if invocation.failure_text:
        raise DockerError("DOCKER_CLIENT_UNUSABLE", f"{runtime.binary} version: {invocation.failure_text}")
    if invocation.returncode != 0:
        raise DockerError(
            "DOCKER_CLIENT_UNUSABLE",
            f"{runtime.binary} version exited {invocation.returncode}: {invocation.tail(500)}",
        )
    parsed = parse_version_output(invocation.stdout + "\n" + invocation.stderr)
    return DockerProbe(
        client_version=parsed["client_version"],
        client_api=parsed["client_api"],
        server_version=parsed["server_version"],
        server_api=parsed["server_api"],
        output_sha256=sha256_text(invocation.stdout + invocation.stderr),
    )


def normalize_api_version(value: str | None) -> tuple[int, ...] | None:
    """Parse a ``1.43`` API version for comparisons; None when unrecognised."""
    if not value:
        return None
    parts = value.strip().lstrip("vV").split(".")
    if not parts or not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)
