#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sure.runtime import docker_runtime as dr


SHIM_VERSION = """Client: Docker Engine - Community (sure shim)
 Server:
  Version: 24.0.9
  API version: 1.43
  Go version: go1.20.13
  Git commit: fca702d
"""

REAL_VERSION = """Client: Docker Engine - Community
 Version:           27.3.1
 API version:       1.47
 Go version:        go1.22.7

Server: Docker Engine - Community
 Engine:
  Version:          24.0.9
  API version:      1.43
"""


def _executable(path: Path) -> None:
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    try:
        path.chmod(0o755)
    except OSError:
        pass


def _fake_docker(root: Path, text: str, *, returncode: int = 0) -> dr.DockerRuntime:
    script = root / "fake_docker.py"
    script.write_text(
        "import sys\n"
        f"sys.stdout.write({text!r})\n"
        f"raise SystemExit({returncode})\n",
        encoding="utf-8",
    )
    return dr.DockerRuntime((sys.executable, str(script)), "test")


class ResolverTests(unittest.TestCase):
    def test_stage_env_beats_shared_and_pin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = root / "stage-docker"
            shared = root / "shared-docker"
            for path in (stage, shared):
                _executable(path)
            pin = root / ".sure" / "docker-bin"
            pin.parent.mkdir(parents=True)
            pin.write_text(str(shared), encoding="utf-8")
            env = {
                dr.STAGE_DOCKER_BIN_ENV["approve"]: str(stage),
                dr.SHARED_DOCKER_BIN_ENV: str(shared),
            }
            runtime = dr.resolve_docker_runtime("approve", environ=env, repo_root=root, which=lambda _: None)
            self.assertEqual(runtime.binary, str(stage))
            self.assertEqual(runtime.source, f"env:{dr.STAGE_DOCKER_BIN_ENV['approve']}")

    def test_pin_beats_system_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shim = root / "shim"
            _executable(shim)
            pin = root / ".sure" / "docker-bin"
            pin.parent.mkdir(parents=True)
            pin.write_text("shim\n", encoding="utf-8")
            runtime = dr.resolve_docker_runtime(
                "approve",
                environ={},
                repo_root=root,
                which=lambda _: "/usr/bin/docker",
                candidates=(),
            )
            self.assertEqual(runtime.binary, str(shim.resolve()))
            self.assertEqual(runtime.source, "pin:.sure/docker-bin")

    def test_pin_must_be_executable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".sure").mkdir()
            (root / ".sure" / "docker-bin").write_text("missing/docker\n", encoding="utf-8")
            with self.assertRaises(dr.DockerError) as caught:
                dr.resolve_docker_runtime("approve", environ={}, repo_root=root, which=lambda _: None)
            self.assertEqual(caught.exception.code, "DOCKER_RUNTIME_UNRESOLVED")

    def test_relative_override_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(dr.DockerError):
                dr.resolve_docker_runtime(
                    "approve",
                    environ={dr.STAGE_DOCKER_BIN_ENV["approve"]: "docker"},
                    repo_root=Path(td),
                    which=lambda _: None,
                )

    def test_no_client_is_an_error_not_a_bare_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(dr.DockerError) as caught:
                dr.resolve_docker_runtime(
                    "approve", environ={}, repo_root=Path(td), which=lambda _: None, candidates=()
                )
            self.assertEqual(caught.exception.code, "DOCKER_RUNTIME_UNRESOLVED")

    def test_system_candidate_beats_which(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            system = root / "system-docker"
            _executable(system)
            runtime = dr.resolve_docker_runtime(
                "onboard",
                environ={},
                repo_root=root,
                which=lambda _: "/usr/bin/docker",
                candidates=(system,),
            )
            self.assertEqual(runtime.binary, str(system))


class FailureTextTests(unittest.TestCase):
    def test_api_mismatch_on_stdout_is_a_failure(self) -> None:
        failure = dr.wrapper_failure(
            "Error response from daemon: client version 1.53 is too new. "
            "Maximum supported API version is 1.43\n",
            "",
        )
        self.assertIsNotNone(failure)

    def test_e2big_on_stdout_is_a_failure(self) -> None:
        failure = dr.wrapper_failure(
            "启动命令失败: fork/exec /home/oref/.pi/agent/bin/.docker-ai: argument list too long\n",
            "",
        )
        self.assertIsNotNone(failure)

    def test_inner_exit_status_is_a_failure(self) -> None:
        self.assertIsNotNone(dr.wrapper_failure("", "Error: exit status 3\n"))

    def test_clean_output_is_not_a_failure(self) -> None:
        self.assertIsNone(dr.wrapper_failure("1.43: Pulling from demo\nStatus: Downloaded\n", ""))


class VersionParseTests(unittest.TestCase):
    def test_shim_without_client_api_is_recorded_as_none(self) -> None:
        parsed = dr.parse_version_output(SHIM_VERSION)
        self.assertIsNone(parsed["client_api"])
        self.assertEqual(parsed["server_api"], "1.43")
        self.assertEqual(parsed["server_version"], "24.0.9")

    def test_both_apis_are_read_when_present(self) -> None:
        parsed = dr.parse_version_output(REAL_VERSION)
        self.assertEqual(parsed["client_api"], "1.47")
        self.assertEqual(parsed["server_api"], "1.43")

    def test_api_version_is_not_hardcoded(self) -> None:
        parsed = dr.parse_version_output(REAL_VERSION.replace("1.43", "1.44"))
        self.assertEqual(parsed["server_api"], "1.44")
        self.assertEqual(
            dr.normalize_api_version(parsed["server_api"]),
            (1, 44),
        )

    def test_probe_records_runtime_and_output_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = _fake_docker(Path(td), SHIM_VERSION)
            probe = dr.probe_docker(runtime)
            evidence = probe.as_evidence(runtime)
        self.assertEqual(evidence["server_api"], "1.43")
        self.assertEqual(evidence["source"], "test")
        self.assertEqual(len(str(evidence["version_output_sha256"])), 64)

    def test_probe_refuses_a_client_that_cannot_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runtime = _fake_docker(Path(td), "boom\n", returncode=1)
            with self.assertRaises(dr.DockerError) as caught:
                dr.probe_docker(runtime)
            self.assertEqual(caught.exception.code, "DOCKER_CLIENT_UNUSABLE")


if __name__ == "__main__":
    unittest.main()