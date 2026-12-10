#!/usr/bin/env python3
"""Regression suite for the approve runtime smoke.

Pinned to the incident: a site Docker wrapper printed its failure to stdout and
still exited 0, so the audit recorded a container smoke that never started.
Each test drives a real fake Docker process (``[python, fake.py]`` injected as
the resolved runtime) and asserts the audit refuses the false success.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import approval_core
from sure.runtime.docker_runtime import DockerRuntime


IMAGE_REF = "registry.example/demo@sha256:" + "a" * 64
IMAGE_DIGEST = "sha256:" + "a" * 64
MODEL_TARGET = "/workspace/model"

FAKE_DOCKER = '''\
import json
import os
import re
import sys
from pathlib import Path

config = json.loads(Path(os.environ["FAKE_DOCKER_CONFIG"]).read_text())
log = Path(os.environ["FAKE_DOCKER_LOG"])
with log.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps([sys.executable, *sys.argv]) + "\\n")
args = sys.argv[1:]
command = args[0] if args else ""

if command == "version":
    sys.stdout.write(config.get("version_stdout", ""))
    raise SystemExit(config.get("version_rc", 0))
if command == "pull":
    sys.stdout.write(config.get("pull_stdout", ""))
    sys.stderr.write(config.get("pull_stderr", ""))
    raise SystemExit(config.get("pull_rc", 0))
if command == "image":
    sys.stdout.write(json.dumps(config.get("image", {})))
    raise SystemExit(config.get("image_rc", 0))
if command == "run":
    sys.stdout.write(config.get("run_stdout", ""))
    sys.stderr.write(config.get("run_stderr", ""))
    model_target = ""
    artifacts_source = ""
    for index, value in enumerate(args):
        if value != "--mount":
            continue
        match = re.match(r"type=bind,src=(.*),dst=([^,]+)(,readonly)?$", args[index + 1])
        if not match:
            continue
        source, target = match.group(1), match.group(2)
        if target.endswith("/artifacts"):
            artifacts_source = source
            model_target = target[: -len("/artifacts")]
        elif match.group(3):
            model_target = target
    if config.get("write_stages", True) and artifacts_source:
        recorded = config.get("model_dir") or model_target
        for stage, passed in config.get("stages", {}).items():
            payload = {f"{stage}_passed": passed, "model_dir": recorded}
            if not passed:
                payload["error"] = "stage failed"
            Path(artifacts_source, f"{stage}_result.json").write_text(
                json.dumps(payload) + "\\n", encoding="utf-8"
            )
    raise SystemExit(config.get("run_rc", 0))
raise SystemExit(1)
'''


class RuntimeSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.candidate = self.root / "candidate"
        self.artifacts = self.candidate / "artifacts"
        self.artifacts.mkdir(parents=True)
        (self.artifacts / "artifact_manifest.json").write_text("{}\n", encoding="utf-8")
        # A passing copy of one stage ships in the bundle. It must never count
        # as this run's evidence.
        (self.artifacts / "infer_result.json").write_text(
            json.dumps({"infer_passed": True, "model_dir": MODEL_TARGET}) + "\n", encoding="utf-8"
        )
        self.binding = {
            "runtime_kind": "container",
            "target_image_ref": IMAGE_REF,
            "target_image_digest": IMAGE_DIGEST,
            "container": {
                "model_mount": {"target": MODEL_TARGET},
                "working_dir": MODEL_TARGET,
                "python_executable": "/usr/local/bin/python",
                "gpu_required": False,
            },
        }
        self.run_dir = self.root / "run"
        (self.run_dir / "artifacts").mkdir(parents=True)
        digest, _, _ = approval_core.tree_digest(self.candidate, publication=True)
        (self.run_dir / "artifacts" / "approval_manifest.json").write_text(
            json.dumps(
                {"candidate_dir": str(self.candidate.resolve()), "candidate_digest": digest, "model_name": "demo"}
            ),
            encoding="utf-8",
        )
        (self.run_dir / "artifacts" / "approve_input_resolved.json").write_text(
            json.dumps({"site_policy": {"path": str(self.root / "site.yaml")}}), encoding="utf-8"
        )
        self.fake = self.root / "fake_docker.py"
        self.fake.write_text(FAKE_DOCKER, encoding="utf-8")
        self.config_path = self.root / "fake.json"
        self.log_path = self.root / "calls.log"
        self.log_path.write_text("", encoding="utf-8")
        self.runtime = DockerRuntime((sys.executable, str(self.fake)), "test")

    def config(self, **overrides: object) -> dict[str, object]:
        value: dict[str, object] = {
            "version_stdout": "Client: Docker Engine - Community (sure shim)\nServer:\n API version: 1.43\n",
            "image": {"Id": "sha256:" + "c" * 64, "RepoDigests": [IMAGE_REF]},
            "stages": {"import": True, "load": True, "infer": True, "contract": True},
            "write_stages": True,
        }
        value.update(overrides)
        return value

    def verify(self, **overrides: object) -> dict:
        self.config_path.write_text(json.dumps(self.config(**overrides)), encoding="utf-8")
        with (
            mock.patch.dict(
                os.environ,
                {"FAKE_DOCKER_CONFIG": str(self.config_path), "FAKE_DOCKER_LOG": str(self.log_path)},
                clear=False,
            ),
            mock.patch.object(approval_core, "load_deployment_binding", return_value=self.binding),
            mock.patch.object(approval_core, "verify_server_contract", return_value={"status": "passed"}),
            mock.patch.object(approval_core, "resolve_docker_runtime", return_value=self.runtime),
        ):
            return approval_core.verify_runtime(self.run_dir)

    def calls(self) -> list[list[str]]:
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line]

    def test_success_records_tool_image_and_this_runs_stage_results(self) -> None:
        result = self.verify()

        self.assertEqual(result["status"], "passed")
        tool = result["tool"]
        self.assertEqual(tool["kind"], "container")
        self.assertEqual(tool["binary"], sys.executable)
        self.assertEqual(tool["source"], "test")
        self.assertEqual(tool["server_api"], "1.43")
        self.assertEqual(result["smoke"]["image"]["id"], "sha256:" + "c" * 64)
        self.assertEqual(result["smoke"]["validate"]["generated_this_run"], 4)
        names = sorted(item["name"] for item in result["smoke"]["validate"]["stage_results"])
        self.assertEqual(names, ["contract_result.json", "import_result.json", "infer_result.json", "load_result.json"])
        self.assertEqual(result["candidate_digest_before"], result["candidate_digest_after"])

    def test_pull_and_run_use_the_same_resolved_executable(self) -> None:
        self.verify()

        calls = self.calls()
        pull = next(call for call in calls if call[2] == "pull")
        run = next(call for call in calls if call[2] == "run")
        self.assertEqual(pull[0:2], run[0:2])
        self.assertEqual(pull[0:2], [sys.executable, str(self.fake)])

    def test_wrapper_exit_zero_with_api_mismatch_fails(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "DOCKER_API_MISMATCH"):
            self.verify(
                pull_stdout=(
                    "Error response from daemon: client version 1.53 is too new. "
                    "Maximum supported API version is 1.43\n"
                ),
                pull_rc=0,
            )

    def test_wrapper_exit_zero_with_argument_list_too_long_fails(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "DOCKER_WRAPPER_FAILED"):
            self.verify(
                pull_stdout=(
                    "启动命令失败: fork/exec /home/oref/.pi/agent/bin/.docker-ai: "
                    "argument list too long\n"
                ),
                pull_rc=0,
            )

    def test_nonzero_pull_fails(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "DOCKER_PULL_FAILED"):
            self.verify(pull_rc=1, pull_stderr="boom\n")

    def test_image_must_be_pinned_in_repo_digests(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "DOCKER_IMAGE_UNVERIFIED"):
            self.verify(image={"Id": "sha256:" + "c" * 64, "RepoDigests": []})

    def test_exit_zero_without_new_stage_results_fails(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "RUNTIME_SMOKE_NOT_EXECUTED"):
            self.verify(write_stages=False)

    def test_stale_stage_results_are_not_trusted(self) -> None:
        # The bundled passing infer_result.json was pruned; a run that writes
        # nothing must fail even though the file existed before it started.
        with self.assertRaisesRegex(approval_core.ApprovalError, "RUNTIME_SMOKE_NOT_EXECUTED"):
            self.verify(write_stages=False)

    def test_stage_results_from_the_host_path_fail(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "RUNTIME_SMOKE_WRONG_RUNTIME"):
            self.verify(model_dir=str(self.candidate))

    def test_a_failed_stage_fails(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "RUNTIME_SMOKE_STAGE_FAILED"):
            self.verify(
                stages={"import": True, "load": True, "infer": False, "contract": True},
            )

    def test_run_wrapper_failure_text_fails_even_on_exit_zero(self) -> None:
        with self.assertRaisesRegex(approval_core.ApprovalError, "RUNTIME_SMOKE_WRAPPER_FAILED"):
            self.verify(
                run_stdout="启动命令失败: fork/exec .docker-ai: argument list too long\n",
                write_stages=False,
            )

    def test_failed_smoke_writes_no_passing_artifact(self) -> None:
        self.config_path.write_text(json.dumps(self.config(write_stages=False)), encoding="utf-8")
        produces = self.run_dir / "artifacts" / "runtime_verification.json"
        argv = ["verify_candidate_runtime.py", "--run-dir", str(self.run_dir), "--produces", str(produces)]
        with (
            mock.patch.dict(
                os.environ,
                {"FAKE_DOCKER_CONFIG": str(self.config_path), "FAKE_DOCKER_LOG": str(self.log_path)},
                clear=False,
            ),
            mock.patch.object(approval_core, "load_deployment_binding", return_value=self.binding),
            mock.patch.object(approval_core, "verify_server_contract", return_value={"status": "passed"}),
            mock.patch.object(approval_core, "resolve_docker_runtime", return_value=self.runtime),
            mock.patch.object(sys, "argv", argv),
        ):
            code = approval_core.main_runtime()
        self.assertEqual(code, 1)
        self.assertFalse(produces.exists())


if __name__ == "__main__":
    unittest.main()