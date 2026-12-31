#!/usr/bin/env python3
"""Prove a sealed candidate really ran, from evidence only this run can leave.

A Docker wrapper on the reporting host printed its failures to stdout and still
exited 0, so ``verify_runtime`` recorded a container smoke that never started a
container. An exit code alone cannot be audited. What can be:

* the digest-pinned image is actually present in the daemon (``image inspect``
  reports the reference in ``RepoDigests``);
* the four stage results the producer contract requires were written *during
  this run*, after the overlay's stale copies were removed;
* those results name the model directory the container sees, which is the
  container mount target and not the host path, so a wrapper that ran
  ``validate.py`` directly on the host cannot satisfy it.

The module is used by the container branch for the first three facts and by
the Python branch for the last two, so both profiles share one definition of
"this run produced passing stage evidence".
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from sure.runtime.docker_runtime import (
    DockerError,
    DockerRuntime,
    api_mismatch,
    probe_docker,
    run_docker,
    sha256_text,
)


STAGES = ("import", "load", "infer", "contract")
STAGE_FILES = tuple(f"{stage}_result.json" for stage in STAGES)
STAGE_KEYS = {stage: f"{stage}_passed" for stage in STAGES}
# Outputs the validation template rewrites on every invocation. Removing them
# from the writable copy makes "the file exists" mean "this run wrote it".
STALE_OUTPUTS = (*STAGE_FILES, "sample_output.json", "sample_outputs.jsonl", "validation.log")
IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
PULL_TIMEOUT_SECONDS = 1800.0
RUN_TIMEOUT_SECONDS = 1800.0
INSPECT_TIMEOUT_SECONDS = 120.0


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _norm_posix(value: str) -> str:
    return PurePosixPath(value.replace("\\", "/")).as_posix().rstrip("/")


def prune_stale_outputs(artifacts: Path) -> list[str]:
    """Remove template outputs from a writable copy, before the smoke runs."""
    removed: list[str] = []
    for name in STALE_OUTPUTS:
        path = artifacts / name
        if path.is_file() or path.is_symlink():
            path.unlink()
            removed.append(name)
    return removed


def _stage_value(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DockerError("RUNTIME_SMOKE_STAGE_INVALID", f"{path.name} is not readable JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DockerError("RUNTIME_SMOKE_STAGE_INVALID", f"{path.name} is not a JSON object")
    return value


def collect_stage_evidence(
    artifacts: Path,
    *,
    expected_model_dir: str,
    runtime_label: str,
    normalize: Callable[[str], str] = _norm_posix,
) -> dict[str, Any]:
    """Require this run's four passing stage results, bound to one runtime.

    ``runtime_label`` names the runtime in the diagnostics ("container" or
    "python") so the same failure reads correctly in both profiles.
    """
    missing = [name for name in STAGE_FILES if not (artifacts / name).is_file()]
    if missing:
        raise DockerError(
            "RUNTIME_SMOKE_NOT_EXECUTED",
            f"the {runtime_label} smoke produced no {'/'.join(missing)}; the container/wrapper "
            "did not execute validate.py for this run",
        )
    expected = normalize(expected_model_dir)
    results: list[dict[str, Any]] = []
    for stage in STAGES:
        name = f"{stage}_result.json"
        path = artifacts / name
        value = _stage_value(path)
        key = STAGE_KEYS[stage]
        if value.get(key) is not True:
            raise DockerError(
                "RUNTIME_SMOKE_STAGE_FAILED",
                f"{name} records {key}={value.get(key)!r}"
                + (f": {value.get('error')}" if value.get("error") else ""),
            )
        if value.get("error"):
            raise DockerError("RUNTIME_SMOKE_STAGE_FAILED", f"{name} reported an error: {value['error']}")
        recorded = value.get("model_dir")
        if not isinstance(recorded, str) or not recorded:
            raise DockerError(
                "RUNTIME_SMOKE_WRONG_RUNTIME",
                f"{name} does not record model_dir; regenerate validate.py from the SURE template",
            )
        if normalize(recorded) != expected:
            raise DockerError(
                "RUNTIME_SMOKE_WRONG_RUNTIME",
                f"{name} ran against {recorded!r}, not the {runtime_label} runtime at {expected_model_dir!r}",
            )
        results.append(
            {
                "name": name,
                "stage": stage,
                "sha256": sha256_text(path.read_text(encoding="utf-8", errors="replace")),
                "model_dir": recorded,
                "bytes": path.stat().st_size,
            }
        )
    return {"stage_results": results, "generated_this_run": len(results)}


def inspect_image(runtime: DockerRuntime, image_ref: str, *, timeout: float = INSPECT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Prove the digest-pinned reference is present; return its image id."""
    invocation = run_docker(runtime, ("image", "inspect", image_ref, "--format", "{{json .}}"), timeout=timeout)
    if invocation.failure_text or invocation.returncode != 0:
        raise DockerError(
            "DOCKER_IMAGE_UNVERIFIED",
            f"image inspect {image_ref} "
            + (invocation.failure_text or f"exited {invocation.returncode}")
            + f": {invocation.tail()}",
        )
    try:
        value = json.loads(invocation.stdout)
    except json.JSONDecodeError as exc:
        raise DockerError("DOCKER_IMAGE_UNVERIFIED", f"image inspect did not return JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DockerError("DOCKER_IMAGE_UNVERIFIED", "image inspect did not return a JSON object")
    image_id = value.get("Id")
    if not isinstance(image_id, str) or not IMAGE_DIGEST.fullmatch(image_id):
        raise DockerError("DOCKER_IMAGE_UNVERIFIED", f"image inspect returned no image id: {image_id!r}")
    repo_digests = value.get("RepoDigests") if isinstance(value.get("RepoDigests"), list) else []
    if image_ref not in repo_digests:
        raise DockerError(
            "DOCKER_IMAGE_UNVERIFIED",
            f"daemon RepoDigests do not contain the pinned reference {image_ref}: {repo_digests}",
        )
    return {
        "id": image_id,
        "repo_digests": repo_digests,
        "inspect_sha256": sha256_text(invocation.stdout),
    }


def _pull(runtime: DockerRuntime, image_ref: str) -> dict[str, Any]:
    invocation = run_docker(runtime, ("pull", image_ref), timeout=PULL_TIMEOUT_SECONDS)
    evidence = {
        "command": list(invocation.command),
        "exit_code": invocation.returncode,
        "stdout_sha256": sha256_text(invocation.stdout),
        "stdout_tail": invocation.stdout[-2000:],
        "stderr_tail": invocation.stderr[-2000:],
    }
    if invocation.failure_text:
        code = (
            "DOCKER_API_MISMATCH"
            if api_mismatch(invocation.stdout, invocation.stderr)
            else "DOCKER_WRAPPER_FAILED"
        )
        raise DockerError(
            code,
            f"docker pull {image_ref} failed despite exit {invocation.returncode}: {invocation.failure_text}",
        )
    if invocation.returncode != 0:
        raise DockerError("DOCKER_PULL_FAILED", f"docker pull {image_ref} exited {invocation.returncode}: {invocation.tail()}")
    return evidence


def _run_command(binding: dict[str, Any], image_ref: str, model_target: str, artifacts_target: str,
                 candidate: Path, validation_output: Path) -> list[str]:
    container = binding["container"]
    command = [
        "run",
        "--rm",
        "--mount",
        f"type=bind,src={candidate},dst={model_target},readonly",
        "--mount",
        f"type=bind,src={validation_output},dst={artifacts_target}",
        "--workdir",
        str(container["working_dir"]),
    ]
    if container.get("gpu_required") is True:
        command.extend(["--gpus", "all"])
    command.extend([image_ref, str(container["python_executable"]), f"{model_target}/validate.py"])
    return command


def verify_container_smoke(
    candidate: Path,
    binding: dict[str, Any],
    runtime: DockerRuntime,
    *,
    timeout: float = RUN_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run the sealed candidate once and return auditable evidence."""
    image_ref = str(binding.get("target_image_ref") or "")
    digest = str(binding.get("target_image_digest") or "")
    if not image_ref.endswith(f"@{digest}") or not IMAGE_DIGEST.fullmatch(digest):
        raise DockerError(
            "DOCKER_IMAGE_UNVERIFIED",
            f"deployment binding image reference is not digest-pinned: image_ref={image_ref!r} digest={digest!r}",
        )
    container = binding["container"]
    model_target = str(container["model_mount"]["target"])
    artifacts_target = str(PurePosixPath(model_target) / "artifacts")
    artifacts = candidate / "artifacts"
    if not artifacts.is_dir():
        raise DockerError("RUNTIME_SMOKE_NOT_EXECUTED", f"candidate has no artifacts/ directory: {artifacts}")
    probe = probe_docker(runtime)
    pull = _pull(runtime, image_ref)
    image = inspect_image(runtime, image_ref)
    with tempfile.TemporaryDirectory(prefix="sure-approve-validation-") as validation_root:
        validation_output = Path(validation_root)
        # The model mount is read-only; the image may run as a non-root USER, so
        # the overlay is copied and opened up, then stripped of every output the
        # template rewrites. Only this run can recreate them.
        shutil.copytree(artifacts, validation_output, dirs_exist_ok=True)
        removed = prune_stale_outputs(validation_output)
        for overlay_root, _dirs, overlay_files in os.walk(validation_output):
            os.chmod(overlay_root, 0o777)
            for name in overlay_files:
                os.chmod(Path(overlay_root) / name, 0o666)
        command = _run_command(binding, image_ref, model_target, artifacts_target, candidate, validation_output)
        started_at = now_iso()
        invocation = run_docker(runtime, command, timeout=timeout)
        finished_at = now_iso()
        smoke = {
            "command": list(invocation.command),
            "exit_code": invocation.returncode,
            "stdout_sha256": sha256_text(invocation.stdout),
            "stdout_tail": invocation.stdout[-2000:],
            "stderr": invocation.stderr[-2000:],
        }
        if invocation.failure_text:
            code = (
                "DOCKER_API_MISMATCH"
                if api_mismatch(invocation.stdout, invocation.stderr)
                else "RUNTIME_SMOKE_WRAPPER_FAILED"
            )
            raise DockerError(
                code,
                f"docker run failed despite exit {invocation.returncode}: {invocation.failure_text}; "
                f"stdout={invocation.stdout[-500:]!r}",
            )
        if invocation.returncode != 0:
            raise DockerError(
                "RUNTIME_SMOKE_EXITED_NONZERO",
                f"docker run exited {invocation.returncode}: {invocation.tail()}",
            )
        stage_evidence = collect_stage_evidence(
            validation_output,
            expected_model_dir=model_target,
            runtime_label="container",
        )
        smoke["overflow_removed"] = removed
        smoke["started_at"] = started_at
        smoke["finished_at"] = finished_at
    return {
        "mode": "container",
        "docker": probe.as_evidence(runtime),
        "pull": pull,
        "image": {"ref": image_ref, "digest": digest, **image},
        **smoke,
        "validate": stage_evidence,
    }
