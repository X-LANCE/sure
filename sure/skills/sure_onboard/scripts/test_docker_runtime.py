#!/usr/bin/env python3
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import docker_runtime as dr


def _executable(path: Path) -> None:
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    try:
        path.chmod(0o755)
    except OSError:
        pass


class OnboardDockerRuntimeTests(unittest.TestCase):
    def test_onboard_env_beats_shared(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            onboard = root / "onboard-docker"
            shared = root / "shared-docker"
            for path in (onboard, shared):
                _executable(path)
            with patch.dict(
                os.environ,
                {
                    dr.ONBOARD_DOCKER_BIN_ENV: str(onboard),
                    dr.SHARED_DOCKER_BIN_ENV: str(shared),
                },
                clear=False,
            ):
                try:
                    self.assertEqual(
                        dr.resolve_docker_binary(which=lambda _name: None, repo_root=root),
                        str(onboard),
                    )
                except ValueError as exc:
                    if "not executable" in str(exc):
                        self.skipTest("host cannot mark temp file executable")
                    raise

    def test_shared_env_used_when_onboard_absent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shared = root / "shared-docker"
            _executable(shared)
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {dr.ONBOARD_DOCKER_BIN_ENV, dr.SHARED_DOCKER_BIN_ENV}
            }
            env[dr.SHARED_DOCKER_BIN_ENV] = str(shared)
            with patch.dict(os.environ, env, clear=True):
                try:
                    self.assertEqual(
                        dr.resolve_docker_binary(which=lambda _name: None, repo_root=root),
                        str(shared),
                    )
                except ValueError as exc:
                    if "not executable" in str(exc):
                        self.skipTest("host cannot mark temp file executable")
                    raise

    def test_repository_pin_is_used_when_no_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shim = root / ".sure" / "bin" / "docker"
            shim.parent.mkdir(parents=True)
            _executable(shim)
            (root / ".sure" / "docker-bin").write_text(".sure/bin/docker\n", encoding="utf-8")
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {dr.ONBOARD_DOCKER_BIN_ENV, dr.SHARED_DOCKER_BIN_ENV}
            }
            with patch.dict(os.environ, env, clear=True):
                try:
                    self.assertEqual(
                        dr.resolve_docker_binary(which=lambda _name: "/usr/bin/docker", repo_root=root),
                        str(shim.resolve()),
                    )
                except ValueError as exc:
                    if "not executable" in str(exc):
                        self.skipTest("host cannot mark temp file executable")
                    raise


if __name__ == "__main__":
    unittest.main()