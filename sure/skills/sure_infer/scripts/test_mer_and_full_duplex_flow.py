#!/usr/bin/env python3
"""End-to-end tests for MER and FULL_DUPLEX in /sure_infer and /sure_eval."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
HARNESS_ROOT = SCRIPT_DIR.parents[3]
ENGINE_ROOT = HARNESS_ROOT / "sure" / "external" / "sure-evaluation"
MER_SMOKE_GT = HARNESS_ROOT / "fixtures" / "tasks" / "mer" / "mer_smoke" / "gt.jsonl"
FULL_DUPLEX_SMOKE_GT = HARNESS_ROOT / "fixtures" / "tasks" / "full_duplex" / "full_duplex_smoke" / "gt.jsonl"

sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(HARNESS_ROOT))

import evaluate_predictions as evaluation  # noqa: E402
import generate_predictions_via_server as generation  # noqa: E402
from validate_prediction_files import validate_prediction_file  # noqa: E402


class _EvaluationManager:
    def __init__(self, jsonl_path: Path) -> None:
        self._jsonl_path = jsonl_path

    def normalize_dataset_name(self, name: str) -> str:
        return name

    def get_jsonl_path(self, name: str) -> Path:
        return self._jsonl_path


class _SotaManager:
    def get_metric(self, dataset_name: str, fallback_names=()) -> str | None:
        return None

    def calculate_rps(self, dataset_name: str, score: float, fallback_names=()) -> float | None:
        return None


FAKE_FULL_DUPLEX_MCP_SERVER = r"""
import json
import os
import sys
from pathlib import Path

capture_path = Path(os.environ["CAPTURE_ARGS_PATH"])
response_payload = {
    "schema_version": 1,
    "key": "full_duplex_smoke_001",
    "time_unit": "seconds",
    "time_origin": "conversation_start",
    "system_segments": [
        {"id": "a1", "start": 2.75, "end": 6.25},
        {"id": "a2", "start": 8.4, "end": 9.0},
    ],
}

for raw in sys.stdin:
    if not raw.strip():
        continue
    req = json.loads(raw)
    req_id = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "evaluate_duplex_timing"}]}}
    elif method == "tools/call":
        arguments = (req.get("params") or {}).get("arguments") or {}
        record = {"arguments": arguments}
        timeline_path = arguments.get("timeline_jsonl")
        if isinstance(timeline_path, str) and Path(timeline_path).is_file():
            record["timeline_jsonl_rows"] = [
                json.loads(line)
                for line in Path(timeline_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        capture_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": json.dumps(response_payload)}]},
        }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class MerAndFullDuplexEvaluationBridgeTests(unittest.TestCase):
    def _eval_env_patches(self):
        return (
            mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
            mock.patch.object(
                evaluation,
                "_evaluation_runtime_binding",
                return_value={"runtime_id": "test-python", "python_executable": sys.executable},
            ),
            mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
        )

    def test_mer_static_structured_bridge_scores_rmse_through_real_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred_txt = root / "mer_smoke.txt"
            pred_jsonl = root / "mer_smoke.jsonl"
            rows = [
                {
                    "key": "mer_smoke_001",
                    "dataset": "mer_smoke",
                    "task": "MER",
                    "language": "any",
                    "prediction": {"valence": 0.88, "arousal": 0.82},
                    "normalized_prediction": '{"arousal":0.82,"valence":0.88}',
                },
                {
                    "key": "mer_smoke_002",
                    "dataset": "mer_smoke",
                    "task": "MER",
                    "language": "any",
                    "prediction": {"valence": 0.38, "arousal": 0.41},
                    "normalized_prediction": '{"arousal":0.41,"valence":0.38}',
                },
            ]
            pred_txt.write_text(
                "".join(f"{row['key']}\t{row['normalized_prediction']}\n" for row in rows),
                encoding="utf-8",
            )
            pred_jsonl.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            p1, p2, p3 = self._eval_env_patches()
            with p1, p2, p3:
                result = evaluation.evaluate_structured_prediction_file_external(
                    _EvaluationManager(MER_SMOKE_GT),
                    _SotaManager(),
                    "mer_smoke",
                    pred_txt,
                    engine_source="submodule",
                    engine_root=ENGINE_ROOT,
                    external_runs_dir=root / "external",
                    device="cpu",
                    cache_dir=None,
                    timeout=60,
                    metric_override="rmse",
                    task_override="MER",
                )

            self.assertEqual(result["pipeline_id"], "mer.any.rmse.mer_jsonl_v1.mer_regression_v1")
            self.assertEqual(result["metric"], "rmse")
            self.assertAlmostEqual(result["score"], 0.1, places=6)
            self.assertEqual(result["num_samples"], 2)

    def test_mer_dynamic_structured_bridge_scores_dynamic_rmse_through_real_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_jsonl = root / "mer_dynamic.jsonl"
            ref_rows = [
                {"key": "song1_15.5", "task": "MER", "music_id": "song1", "frame_time": 15.5, "valence": 0.5, "arousal": 0.6},
                {"key": "song1_16.0", "task": "MER", "music_id": "song1", "frame_time": 16.0, "valence": 0.7, "arousal": 0.8},
            ]
            ref_jsonl.write_text("".join(json.dumps(r) + "\n" for r in ref_rows), encoding="utf-8")

            pred_txt = root / "mer_dynamic_pred.txt"
            pred_jsonl = root / "mer_dynamic_pred.jsonl"
            pred_rows = [
                {"key": "song1_15.5", "task": "MER", "prediction": {"valence": 0.6, "arousal": 0.7}, "normalized_prediction": '{"arousal":0.7,"valence":0.6}'},
                {"key": "song1_16.0", "task": "MER", "prediction": {"valence": 0.8, "arousal": 0.9}, "normalized_prediction": '{"arousal":0.9,"valence":0.8}'},
            ]
            pred_txt.write_text("".join(f"{r['key']}\t{r['normalized_prediction']}\n" for r in pred_rows), encoding="utf-8")
            pred_jsonl.write_text("".join(json.dumps(r) + "\n" for r in pred_rows), encoding="utf-8")

            p1, p2, p3 = self._eval_env_patches()
            with p1, p2, p3:
                result = evaluation.evaluate_structured_prediction_file_external(
                    _EvaluationManager(ref_jsonl),
                    _SotaManager(),
                    "mer_dynamic",
                    pred_txt,
                    engine_source="submodule",
                    engine_root=ENGINE_ROOT,
                    external_runs_dir=root / "external",
                    device="cpu",
                    cache_dir=None,
                    timeout=60,
                    metric_override="dynamic_rmse",
                    task_override="MER",
                )

            self.assertEqual(result["pipeline_id"], "mer.any.dynamic_rmse.mer_jsonl_v1.mer_regression_v1")
            self.assertEqual(result["metric"], "dynamic_rmse")
            self.assertAlmostEqual(result["score"], 0.1, places=6)

    def test_full_duplex_structured_bridge_scores_ird_through_real_engine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred_txt = root / "full_duplex_smoke.txt"
            pred_jsonl = root / "full_duplex_smoke.jsonl"
            prediction_obj = {
                "system_segments": [
                    {"id": "a1", "start": 2.75, "end": 6.25},
                    {"id": "a2", "start": 8.4, "end": 9.0},
                ]
            }
            row = {
                "key": "full_duplex_smoke_001",
                "dataset": "full_duplex_smoke",
                "task": "FULL_DUPLEX",
                "language": "any",
                "prediction": prediction_obj,
                "normalized_prediction": json.dumps(prediction_obj, separators=(",", ":")),
            }
            pred_txt.write_text(f"{row['key']}\t{row['normalized_prediction']}\n", encoding="utf-8")
            pred_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")

            p1, p2, p3 = self._eval_env_patches()
            with p1, p2, p3:
                result = evaluation.evaluate_structured_prediction_file_external(
                    _EvaluationManager(FULL_DUPLEX_SMOKE_GT),
                    _SotaManager(),
                    "full_duplex_smoke",
                    pred_txt,
                    engine_source="submodule",
                    engine_root=ENGINE_ROOT,
                    external_runs_dir=root / "external",
                    device="cpu",
                    cache_dir=None,
                    timeout=60,
                    metric_override="ird",
                )

            self.assertEqual(result["pipeline_id"], "full_duplex.any.ird.duplex_timeline_v1.fdbench_timing_v1")
            self.assertEqual(result["metric"], "ird")
            self.assertAlmostEqual(result["score"], 250.0, places=6)

    def test_sure_eval_main_cli_scores_mer_and_full_duplex(self) -> None:
        for case_name, gt_path, task_name, metric_name, pred_obj, expected_score, expected_pid in (
            (
                "mer_smoke",
                MER_SMOKE_GT,
                "MER",
                "rmse",
                [
                    ("mer_smoke_001", {"valence": 0.78, "arousal": 0.72}),
                    ("mer_smoke_002", {"valence": 0.28, "arousal": 0.31}),
                ],
                0.0,
                "mer.any.rmse.mer_jsonl_v1.mer_regression_v1",
            ),
            (
                "full_duplex_smoke",
                FULL_DUPLEX_SMOKE_GT,
                "FULL_DUPLEX",
                "ird",
                [
                    (
                        "full_duplex_smoke_001",
                        {
                            "system_segments": [
                                {"id": "a1", "start": 2.75, "end": 6.25},
                                {"id": "a2", "start": 8.4, "end": 9.0},
                            ]
                        },
                    )
                ],
                250.0,
                "full_duplex.any.ird.duplex_timeline_v1.fdbench_timing_v1",
            ),
        ):
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                run_dir = root / "eval_run"
                pred_dir = run_dir / "predictions"
                pred_dir.mkdir(parents=True)
                pred_txt = pred_dir / f"{case_name}.txt"
                pred_jsonl = pred_dir / f"{case_name}.jsonl"
                txt_lines = []
                jsonl_lines = []
                for key, pred in pred_obj:
                    norm = json.dumps(pred, sort_keys=True, separators=(",", ":"))
                    txt_lines.append(f"{key}\t{norm}\n")
                    jsonl_lines.append(
                        json.dumps(
                            {
                                "key": key,
                                "dataset": case_name,
                                "task": task_name,
                                "language": "any",
                                "prediction": pred,
                                "normalized_prediction": norm,
                            }
                        )
                        + "\n"
                    )
                pred_txt.write_text("".join(txt_lines), encoding="utf-8")
                pred_jsonl.write_text("".join(jsonl_lines), encoding="utf-8")
                output_json = run_dir / "eval_summary.json"
                argv = [
                    "evaluate_predictions.py",
                    "--dataset",
                    case_name,
                    "--pred-dir",
                    str(pred_dir),
                    "--run-dir",
                    str(run_dir),
                    "--output",
                    str(output_json),
                    "--metric",
                    metric_name,
                    "--evaluation-backend",
                    "external",
                    "--evaluation-device",
                    "cpu",
                    "--evaluation-engine-root",
                    str(ENGINE_ROOT),
                ]
                p1, p2, p3 = self._eval_env_patches()
                with (
                    p1,
                    p2,
                    p3,
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(evaluation.Config, "from_env"),
                    mock.patch.object(evaluation, "DatasetManager", return_value=_EvaluationManager(gt_path)),
                    mock.patch.object(evaluation, "SOTAManager", return_value=_SotaManager()),
                    mock.patch("builtins.print"),
                ):
                    evaluation.main()

                summary = json.loads(output_json.read_text(encoding="utf-8"))
                self.assertEqual(len(summary["results"]), 1)
                entry = summary["results"][0]
                self.assertEqual(entry["metric"], metric_name)
                self.assertEqual(entry["pipeline_id"], expected_pid)
                self.assertAlmostEqual(entry["result"]["score"], expected_score, places=6)


class FullDuplexInferenceArgumentsTests(unittest.TestCase):
    def test_build_tool_arguments_passes_timeline_jsonl_and_fields_without_audio_path(self) -> None:
        sample = json.loads(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8").strip())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = generation._build_tool_arguments(
                repo_root=root,
                sample=sample,
                task="FULL_DUPLEX",
                language="any",
                argument_name="audio_path",
                audio_path=None,
                output_audio_dir=root / "outputs",
                timeline_dir=root / "timelines",
            )
            self.assertNotIn("audio_path", arguments)
            timeline_path = Path(arguments["timeline_jsonl"])
            self.assertTrue(timeline_path.is_file())
            written = json.loads(timeline_path.read_text(encoding="utf-8").strip())
            self.assertEqual(written, sample)
            self.assertEqual(arguments["user_segments"], sample["user_segments"])
            self.assertEqual(arguments["duration"], sample["duration"])
            self.assertEqual(arguments["key"], "full_duplex_smoke_001")

    def test_sure_infer_sends_timeline_to_model_server_and_evaluates_ird(self) -> None:
        fixture_sample = json.loads(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8").strip())
        for schema_variant, properties, required in (
            (
                "timeline_jsonl_file",
                {"timeline_jsonl": {"type": "string"}},
                ["timeline_jsonl"],
            ),
            (
                "inline_timeline_fields",
                {
                    "key": {"type": "string"},
                    "duration": {"type": "number"},
                    "user_segments": {"type": "array"},
                },
                ["duration", "user_segments"],
            ),
        ):
            with self.subTest(schema=schema_variant), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                model_dir = root / "model"
                (model_dir / "artifacts").mkdir(parents=True)
                server_py = model_dir / "fake_server.py"
                server_py.write_text(FAKE_FULL_DUPLEX_MCP_SERVER, encoding="utf-8")
                capture_path = root / "captured_request.json"
                runtime_id = "sure-model-python-v1-test"

                (model_dir / "config.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "name": "demo__full_duplex",
                            "task": "FULL_DUPLEX",
                            "server": {
                                "protocol": "mcp",
                                "command": [sys.executable, str(server_py)],
                                "working_dir": ".",
                                "env": {"CAPTURE_ARGS_PATH": str(capture_path)},
                            },
                            "tools": [
                                {
                                    "name": "evaluate_duplex_timing",
                                    "input_schema": {
                                        "type": "object",
                                        "properties": properties,
                                        "required": required,
                                        "additionalProperties": False,
                                    },
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                (model_dir / "artifacts" / "runtime_inventory.json").write_text(
                    json.dumps(
                        {
                            "schema": "sure.onboard.runtime_inventory.v2",
                            "status": "ready",
                            "model": {"name": "demo__full_duplex"},
                            "policy": {
                                "eval_runtime": "python",
                                "host_python_fallback": False,
                                "image_override_allowed": False,
                            },
                            "model_runtime": {
                                "required": True,
                                "runtime_id": runtime_id,
                                "server_command": [sys.executable, str(server_py)],
                                "working_dir": str(model_dir),
                                "tool_names": ["evaluate_duplex_timing"],
                            },
                        }
                    ),
                    encoding="utf-8",
                )

                run_dir = root / "infer_run"
                argv = [
                    "generate_predictions_via_server.py",
                    "--model-dir",
                    str(model_dir),
                    "--dataset",
                    "full_duplex_smoke",
                    "--run-dir",
                    str(run_dir),
                ]
                with (
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.dict(
                        "os.environ",
                        {
                            "MODEL_PYTHON": sys.executable,
                            "SURE_EVAL_MODEL_RUNTIME_ID": runtime_id,
                            "SURE_EVAL_MODEL_WORKING_DIR": str(model_dir),
                        },
                    ),
                    mock.patch.object(generation.Config, "from_env"),
                    mock.patch.object(generation, "DatasetManager") as manager,
                    mock.patch("builtins.print"),
                ):
                    manager.return_value.expand_dataset_names.return_value = ["full_duplex_smoke"]
                    manager.return_value.normalize_dataset_name.return_value = "full_duplex_smoke"
                    manager.return_value.get_jsonl_path.return_value = FULL_DUPLEX_SMOKE_GT
                    generation.main()

                captured = json.loads(capture_path.read_text(encoding="utf-8"))
                received_args = captured["arguments"]
                self.assertNotIn("audio_path", received_args)
                if schema_variant == "timeline_jsonl_file":
                    self.assertIn("timeline_jsonl", received_args)
                    self.assertEqual(captured["timeline_jsonl_rows"], [fixture_sample])
                else:
                    self.assertEqual(received_args["user_segments"], fixture_sample["user_segments"])
                    self.assertEqual(received_args["duration"], fixture_sample["duration"])

                pred_txt = run_dir / "predictions" / "full_duplex_smoke.txt"
                validation = validate_prediction_file(
                    _EvaluationManager(FULL_DUPLEX_SMOKE_GT),
                    "full_duplex_smoke",
                    pred_txt,
                    True,
                )
                self.assertTrue(validation["is_valid"], validation)

                with (
                    mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
                    mock.patch.object(
                        evaluation,
                        "_evaluation_runtime_binding",
                        return_value={"runtime_id": "test-python", "python_executable": sys.executable},
                    ),
                    mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
                ):
                    eval_result = evaluation.evaluate_structured_prediction_file_external(
                        _EvaluationManager(FULL_DUPLEX_SMOKE_GT),
                        _SotaManager(),
                        "full_duplex_smoke",
                        pred_txt,
                        engine_source="submodule",
                        engine_root=ENGINE_ROOT,
                        external_runs_dir=root / "external",
                        device="cpu",
                        cache_dir=None,
                        timeout=60,
                        metric_override="ird",
                    )
                self.assertAlmostEqual(eval_result["score"], 250.0, places=6)


if __name__ == "__main__":
    unittest.main()
