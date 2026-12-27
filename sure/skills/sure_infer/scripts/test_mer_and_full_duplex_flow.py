#!/usr/bin/env python3
"""End-to-end tests for MER and FULL_DUPLEX in /sure_infer and /sure_eval."""

from __future__ import annotations

import json
import shutil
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
import prepare_sure_dataset  # noqa: E402
import resolve_eval_input  # noqa: E402
from sure_eval.datasets.source_resolver import SOURCE_ROOT_ENV  # noqa: E402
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


FAKE_STRUCTURED_MCP_SERVER = r"""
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
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": os.environ["TOOL_NAME"]}]}}
    elif method == "tools/call":
        arguments = (req.get("params") or {}).get("arguments") or {}
        record = {"arguments": arguments}
        if os.environ["TOOL_NAME"] == "predict_music_emotion":
            audio = Path(arguments["audio_path"])
            assert audio.is_file()
            response_payload = {
                "mer_smoke_001": {"valence": 0.78, "arousal": 0.72},
                "mer_smoke_002": {"valence": 0.28, "arousal": 0.31},
            }[audio.stem]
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


class StructuredSourceProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.source = root / "sources" / "music"
        self.raw = self.source / "raws" / "sample"
        self.raw.mkdir(parents=True)
        version = self.source / "sample_files" / "v1"
        version.mkdir(parents=True)
        self.samples = version / "sample.jsonl"
        self.manager = generation.DatasetManager(generation.Config(data={"datasets": str(root / "prepared")}))
        override = mock.patch.dict("os.environ", {SOURCE_ROOT_ENV: str(self.source.parent)})
        override.start()
        self.addCleanup(override.stop)

    def _prepare(self, *rows: dict) -> Path:
        self.samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return self.manager.download_and_convert(str(self.source))

    def test_versioned_dynamic_mer_preserves_alignment_and_resolves_audio(self) -> None:
        audio = self.raw / "clip.wav"
        shutil.copyfile(MER_SMOKE_GT.parent / "mer_smoke_001.wav", audio)
        frame = {
            "attribute": {"path": audio.name, "size": audio.stat().st_size},
            "music_id": "song",
            "valence": 0.2,
            "arousal": 0.6,
        }
        path = self._prepare(dict(frame, sample_id="a", frame_time=0), dict(frame, sample_id="b", frame_time=0.5))
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["key"], r["music_id"], r["frame_time"]) for r in rows], [("a", "song", 0), ("b", "song", 0.5)])
        self.assertEqual(rows[0]["path"], str(audio))
        self.assertEqual(rows[0]["metadata"]["version_id"], "v1")

    def test_invalid_source_never_leaves_a_partial_projection(self) -> None:
        audio = self.raw / "clip.wav"
        shutil.copyfile(MER_SMOKE_GT.parent / "mer_smoke_001.wav", audio)
        frame = dict(key="a", music_id="song", audio=audio.name, valence=0.2, arousal=0.6, frame_time=0)
        timeline = json.loads(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8"))
        for reason, rows in (
            ("audio_not_found", [dict(frame, audio="missing.wav")]),
            ("audio_not_found", [dict(frame, audio="missing/clip.wav")]),
            ("music_id", [{k: v for k, v in frame.items() if k != "music_id"}]),
            ("duplicate MER", [frame, dict(frame, key="b")]),
            ("duplicate sample key", [frame, dict(frame, frame_time=0.5)]),
            ("finite number", [dict(frame, arousal=True)]),
            ("out-of-range", [dict(timeline, duration=2)]),
            ("time_unit", [dict(timeline, time_unit="ms")]),
            ("user_segments", [dict(timeline, user_segments=[])]),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self._prepare(*rows)
            self.assertFalse(list(self.manager.jsonl_dir.glob("*.jsonl")))

    def test_dynamic_metric_before_and_after_preparation(self) -> None:
        shutil.copyfile(MER_SMOKE_GT.parent / "mer_smoke_001.wav", self.raw / "clip.wav")
        frame = dict(key="a", music_id="song", audio="raws/sample/clip.wav", valence=0.2, arousal=0.6, frame_time=0)
        self.samples.write_text(json.dumps(frame) + "\n", encoding="utf-8")

        def selection(name: str, *metrics: str) -> list[str]:
            detail, = resolve_eval_input._dataset_details(self.manager, [name], list(metrics), ENGINE_ROOT, model_task="MER")
            return detail["default_metrics"]

        self.assertEqual(selection(str(self.source)), ["dynamic_rmse"])
        path = self.manager.download_and_convert(str(self.source))
        self.assertEqual(selection(str(self.source)), ["dynamic_rmse"])
        self.assertEqual(selection(path.stem), ["dynamic_rmse"])
        self.assertEqual(selection(str(self.source), "dynamic_mae"), ["dynamic_mae"])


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

    def test_source_directory_to_model_server_and_real_engine(self) -> None:
        fixture_sample = json.loads(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8").strip())
        for schema_variant, properties, required in (
            ("audio", {"audio_path": {"type": "string"}}, ["audio_path"]),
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
                is_mer = schema_variant == "audio"
                task = "MER" if is_mer else "FULL_DUPLEX"
                tool = "predict_music_emotion" if is_mer else "evaluate_duplex_timing"
                fixture = MER_SMOKE_GT if is_mer else FULL_DUPLEX_SMOKE_GT
                source = root / "sources" / "example"
                source.mkdir(parents=True)
                shutil.copyfile(fixture, source / "sample.jsonl")
                if is_mer:
                    (source / "ds.jsonl").write_text(json.dumps({"supported_tasks": [task]}), encoding="utf-8")
                    for audio in fixture.parent.glob("*.wav"):
                        shutil.copyfile(audio, source / audio.name)
                config = root / "config.yaml"
                config.write_text(yaml.safe_dump({"data": {"datasets": str(root / "datasets")}}), encoding="utf-8")
                env = {SOURCE_ROOT_ENV: str(source.parent), "SURE_EVAL_CONFIG": str(config)}
                summary = root / "prepared.json"
                prepare_args = ["prepare_sure_dataset.py", "--dataset", str(source), "--output", str(summary)]
                with mock.patch.dict("os.environ", env), mock.patch.object(sys, "argv", prepare_args):
                    manager = generation.DatasetManager(generation.Config.from_env())
                    details = resolve_eval_input._dataset_details(manager, [str(source)], [], ENGINE_ROOT, model_task=task)
                    self.assertEqual((details[0]["task"], details[0]["language"]), (task, "any"))
                    self.assertEqual(prepare_sure_dataset.main(), 0)
                    prepared = json.loads(summary.read_text(encoding="utf-8"))["prepared"][0]
                    dataset = prepared["dataset"]
                    self.assertEqual(prepared["task"], task)
                    self.assertEqual(manager.download_and_convert(str(source), task=task), Path(prepared["jsonl_path"]))
                package = manager.sure_dir / source.name
                manifest = json.loads((package / "dataset_manifest.json").read_text(encoding="utf-8"))
                projection = manifest["projections"][manifest["default_projection"]]
                report = json.loads((package / projection["conversion_report"]).read_text(encoding="utf-8"))
                self.assertEqual(report["validation"]["require_audio_exists"], is_mer)
                self.assertEqual(report["num_output_records"], 2 if is_mer else 1)
                model_dir = root / "model"
                (model_dir / "artifacts").mkdir(parents=True)
                server_py = model_dir / "fake_server.py"
                server_py.write_text(FAKE_STRUCTURED_MCP_SERVER, encoding="utf-8")
                capture_path = root / "captured_request.json"
                runtime_id = "sure-model-python-v1-test"

                (model_dir / "config.yaml").write_text(
                    yaml.safe_dump(
                        {
                            "name": f"demo__{task.lower()}",
                            "task": task,
                            "server": {
                                "protocol": "mcp",
                                "command": [sys.executable, str(server_py)],
                                "working_dir": ".",
                                "env": {"CAPTURE_ARGS_PATH": str(capture_path), "TOOL_NAME": tool},
                            },
                            "tools": [
                                {
                                    "name": tool,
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
                            "model": {"name": f"demo__{task.lower()}"},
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
                                "tool_names": [tool],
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
                    dataset,
                    "--run-dir",
                    str(run_dir),
                ]
                with (
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.dict(
                        "os.environ",
                        {
                            **env,
                            "MODEL_PYTHON": sys.executable,
                            "SURE_EVAL_MODEL_RUNTIME_ID": runtime_id,
                            "SURE_EVAL_MODEL_WORKING_DIR": str(model_dir),
                        },
                    ),
                    mock.patch("builtins.print"),
                ):
                    generation.main()

                captured = json.loads(capture_path.read_text(encoding="utf-8"))
                received_args = captured["arguments"]
                if is_mer:
                    self.assertEqual(Path(received_args["audio_path"]).parent, source)
                elif schema_variant == "timeline_jsonl_file":
                    self.assertNotIn("audio_path", received_args)
                    self.assertIn("timeline_jsonl", received_args)
                    timeline, = captured["timeline_jsonl_rows"]
                    self.assertEqual(timeline.pop("metadata")["source_dataset_root"], str(source))
                    self.assertEqual(timeline, fixture_sample)
                else:
                    self.assertNotIn("audio_path", received_args)
                    self.assertEqual(received_args["user_segments"], fixture_sample["user_segments"])
                    self.assertEqual(received_args["duration"], fixture_sample["duration"])

                pred_txt = run_dir / "predictions" / f"{dataset}.txt"
                validation = validate_prediction_file(manager, dataset, pred_txt, True)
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
                        manager,
                        _SotaManager(),
                        dataset,
                        pred_txt,
                        engine_source="submodule",
                        engine_root=ENGINE_ROOT,
                        external_runs_dir=root / "external",
                        device="cpu",
                        cache_dir=None,
                        timeout=60,
                        metric_override="rmse" if is_mer else "ird",
                    )
                self.assertAlmostEqual(eval_result["score"], 0.0 if is_mer else 250.0, places=6)

    def test_mer_bridge_rejects_swapped_prediction_music_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred_txt = root / "mer_smoke.txt"
            pred_jsonl = root / "mer_smoke.jsonl"
            # Swap valence/arousal AND swap prediction.music_id between the two rows.
            # Without identity validation the engine re-pairs by music_id and scores RMSE 0.0.
            rows = [
                {
                    "key": "mer_smoke_001",
                    "dataset": "mer_smoke",
                    "task": "MER",
                    "language": "any",
                    "prediction": {"music_id": "mer_smoke_002", "valence": 0.28, "arousal": 0.31},
                    "normalized_prediction": '{"arousal":0.31,"music_id":"mer_smoke_002","valence":0.28}',
                },
                {
                    "key": "mer_smoke_002",
                    "dataset": "mer_smoke",
                    "task": "MER",
                    "language": "any",
                    "prediction": {"music_id": "mer_smoke_001", "valence": 0.78, "arousal": 0.72},
                    "normalized_prediction": '{"arousal":0.72,"music_id":"mer_smoke_001","valence":0.78}',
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

            validation = validate_prediction_file(_EvaluationManager(MER_SMOKE_GT), "mer_smoke", pred_txt, True)
            self.assertFalse(validation["is_valid"])
            self.assertEqual(validation["contract_violation_keys"], ["mer_smoke_001", "mer_smoke_002"])

            with (
                mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
                mock.patch.object(
                    evaluation,
                    "_evaluation_runtime_binding",
                    return_value={"runtime_id": "test-python", "python_executable": sys.executable},
                ),
                mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
            ):
                with self.assertRaisesRegex(ValueError, "music_id"):
                    evaluation.evaluate_structured_prediction_file_external(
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

    def test_mer_dynamic_bridge_rejects_mismatched_frame_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_jsonl = root / "mer_dynamic_ref.jsonl"
            ref_rows = [
                {"key": "song1_15.5", "task": "MER", "music_id": "song1", "frame_time": 15.5, "valence": 0.5, "arousal": 0.6},
                {"key": "song1_16.0", "task": "MER", "music_id": "song1", "frame_time": 16.0, "valence": 0.7, "arousal": 0.8},
            ]
            ref_jsonl.write_text("".join(json.dumps(r) + "\n" for r in ref_rows), encoding="utf-8")

            pred_txt = root / "mer_dynamic.txt"
            pred_jsonl = root / "mer_dynamic.jsonl"
            pred_rows = [
                {
                    "key": "song1_15.5",
                    "dataset": "mer_dynamic",
                    "task": "MER",
                    "prediction": {"music_id": "song1", "frame_time": 16.0, "valence": 0.7, "arousal": 0.8},
                    "normalized_prediction": '{"arousal":0.8,"frame_time":16.0,"music_id":"song1","valence":0.7}',
                },
                {
                    "key": "song1_16.0",
                    "dataset": "mer_dynamic",
                    "task": "MER",
                    "prediction": {"music_id": "song1", "frame_time": 15.5, "valence": 0.5, "arousal": 0.6},
                    "normalized_prediction": '{"arousal":0.6,"frame_time":15.5,"music_id":"song1","valence":0.5}',
                },
            ]
            pred_txt.write_text("".join(f"{r['key']}\t{r['normalized_prediction']}\n" for r in pred_rows), encoding="utf-8")
            pred_jsonl.write_text("".join(json.dumps(r) + "\n" for r in pred_rows), encoding="utf-8")

            validation = validate_prediction_file(_EvaluationManager(ref_jsonl), "mer_dynamic", pred_txt, True)
            self.assertFalse(validation["is_valid"])
            self.assertEqual(validation["contract_violation_keys"], ["song1_15.5", "song1_16.0"])

            with (
                mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
                mock.patch.object(
                    evaluation,
                    "_evaluation_runtime_binding",
                    return_value={"runtime_id": "test-python", "python_executable": sys.executable},
                ),
                mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
            ):
                with self.assertRaisesRegex(ValueError, "frame_time"):
                    evaluation.evaluate_structured_prediction_file_external(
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

    def test_full_duplex_bridge_rejects_mismatched_prediction_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred_txt = root / "full_duplex_smoke.txt"
            pred_jsonl = root / "full_duplex_smoke.jsonl"
            row = {
                "key": "full_duplex_smoke_001",
                "dataset": "full_duplex_smoke",
                "task": "FULL_DUPLEX",
                "prediction": {
                    "key": "wrong_conversation_key",
                    "system_segments": [{"id": "a1", "start": 2.75, "end": 6.25}],
                },
                "normalized_prediction": '{"key":"wrong_conversation_key","system_segments":[{"end":6.25,"id":"a1","start":2.75}]}',
            }
            pred_txt.write_text(f"{row['key']}\t{row['normalized_prediction']}\n", encoding="utf-8")
            pred_jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")

            validation = validate_prediction_file(_EvaluationManager(FULL_DUPLEX_SMOKE_GT), "full_duplex_smoke", pred_txt, True)
            self.assertFalse(validation["is_valid"])
            self.assertEqual(validation["contract_violation_keys"], ["full_duplex_smoke_001"])

            with (
                mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
                mock.patch.object(
                    evaluation,
                    "_evaluation_runtime_binding",
                    return_value={"runtime_id": "test-python", "python_executable": sys.executable},
                ),
                mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
            ):
                with self.assertRaisesRegex(ValueError, "prediction key"):
                    evaluation.evaluate_structured_prediction_file_external(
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

    def test_taskless_full_duplex_prediction_reuse_and_route_resolution(self) -> None:
        import argparse
        import import_prediction_source
        import preflight_evaluation_support
        import resolve_eval_input
        import resolve_evaluation_route_plan
        import run_eval
        from sure_eval.core.config import Config
        from sure_eval.datasets import DatasetManager

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            datasets_root = root / "datasets"
            jsonl_dir = datasets_root / "sure_benchmark" / "jsonl"
            jsonl_dir.mkdir(parents=True)
            ds_jsonl = jsonl_dir / "full_duplex_smoke.jsonl"
            ds_jsonl.write_text(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8"), encoding="utf-8")
            cfg_path = root / "config.yaml"
            cfg_path.write_text(yaml.safe_dump({"data": {"datasets": str(datasets_root)}}), encoding="utf-8")

            manager = DatasetManager(Config.from_yaml(str(cfg_path)))
            info = manager.get_info("full_duplex_smoke")
            self.assertIsNotNone(info)
            assert info is not None
            self.assertEqual(info["task"], "FULL_DUPLEX")
            self.assertEqual(info["language"], "any")

            details = resolve_eval_input._dataset_details(
                manager,
                ["full_duplex_smoke"],
                [],
                ENGINE_ROOT,
                model_task="FULL_DUPLEX",
            )
            self.assertEqual(len(details), 1)
            self.assertEqual(details[0]["task"], "FULL_DUPLEX")
            self.assertEqual(details[0]["language"], "any")
            self.assertEqual(details[0]["default_metrics"], ["ird"])

            resolved_input = {
                "datasets": details,
                "evaluation": {"engine": {"engine_root": str(ENGINE_ROOT)}},
            }
            preflight = preflight_evaluation_support.build_preflight(resolved_input)
            self.assertTrue(preflight["supported"], preflight)
            self.assertEqual(preflight["checks"][0]["task"], "FULL_DUPLEX")
            self.assertEqual(preflight["checks"][0]["metric"], "ird")

            input_path = root / "eval_input_resolved.json"
            input_path.write_text(json.dumps(resolved_input), encoding="utf-8")
            with mock.patch.object(
                resolve_evaluation_route_plan,
                "ensure_evaluation_runtime",
                return_value={"runtime_id": "test-python", "python_executable": sys.executable},
            ):
                route_plan = resolve_evaluation_route_plan.build_route_plan(
                    input_path,
                    evaluation_engine_root=str(ENGINE_ROOT),
                )
            self.assertTrue(route_plan["can_run_now"], route_plan)
            self.assertEqual(route_plan["datasets"][0]["task"], "FULL_DUPLEX")
            self.assertEqual(
                route_plan["datasets"][0]["selected_routes"][0]["pipeline_id"],
                "full_duplex.any.ird.duplex_timeline_v1.fdbench_timing_v1",
            )

            # Prediction reuse (both full copy and max_samples filtered import)
            src_pred_dir = root / "source_preds"
            src_pred_dir.mkdir()
            src_txt = src_pred_dir / "full_duplex_smoke.txt"
            src_jsonl = src_pred_dir / "full_duplex_smoke.jsonl"
            pred_row = {
                "key": "full_duplex_smoke_001",
                "dataset": "full_duplex_smoke",
                "prediction": {
                    "schema_version": 1,
                    "key": "full_duplex_smoke_001",
                    "time_unit": "seconds",
                    "time_origin": "conversation_start",
                    "system_segments": [
                        {"id": "a1", "start": 2.75, "end": 6.25},
                        {"id": "a2", "start": 8.4, "end": 9.0},
                    ],
                },
                "normalized_prediction": '{"key":"full_duplex_smoke_001","schema_version":1,"system_segments":[{"end":6.25,"id":"a1","start":2.75},{"end":9.0,"id":"a2","start":8.4}],"time_origin":"conversation_start","time_unit":"seconds"}',
            }
            src_txt.write_text(f"{pred_row['key']}\t{pred_row['normalized_prediction']}\n", encoding="utf-8")
            src_jsonl.write_text(json.dumps(pred_row) + "\n", encoding="utf-8")
            source_resolved = root / "prediction_source_resolved.json"
            source_resolved.write_text(
                json.dumps(
                    {
                        "model_name": "duplex_model",
                        "source_results_dir": str(root / "source_run"),
                        "predictions": [
                            {
                                "dataset": "full_duplex_smoke",
                                "txt": str(src_txt),
                                "jsonl": str(src_jsonl),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for max_samples in (0, 1):
                reval_dir = root / f"reval_{max_samples}"
                manifest = import_prediction_source.import_predictions(
                    argparse.Namespace(
                        source_resolved=str(source_resolved),
                        run_dir=str(reval_dir),
                        config=str(cfg_path),
                        copy_mode="copy",
                        max_samples=max_samples,
                        output=None,
                    )
                )
                imported = manifest["imported"]
                self.assertEqual(imported[0]["task"], "FULL_DUPLEX")
                self.assertEqual(imported[0]["language"], "any")
                default_metrics = run_eval._engine_default_metric_selection(imported, ENGINE_ROOT)
                self.assertEqual(default_metrics, {"full_duplex_smoke": ["ird"]})
                with (
                    mock.patch.object(evaluation, "_evaluation_python", return_value=sys.executable),
                    mock.patch.object(
                        evaluation,
                        "_evaluation_runtime_binding",
                        return_value={"runtime_id": "test-python", "python_executable": sys.executable},
                    ),
                    mock.patch.object(evaluation, "evaluation_child_environment", return_value={"PATH": ""}),
                ):
                    pipeline_ids, by_ds = run_eval._pipeline_ids_for_metrics(
                        ["ird"],
                        engine_root=ENGINE_ROOT,
                        imported=imported,
                        metrics_by_dataset=default_metrics,
                    )
                self.assertEqual(pipeline_ids, ["full_duplex.any.ird.duplex_timeline_v1.fdbench_timing_v1"])
                self.assertEqual(
                    by_ds["full_duplex_smoke"],
                    ["full_duplex.any.ird.duplex_timeline_v1.fdbench_timing_v1"],
                )

    def test_taskless_full_duplex_parallel_predictions_multiprocess_and_resume(self) -> None:
        import os
        import infer_entrypoint
        import parallel_predictions as parallel

        fixture_sample = json.loads(FULL_DUPLEX_SMOKE_GT.read_text(encoding="utf-8").splitlines()[0])
        second_sample = {**fixture_sample, "key": "full_duplex_smoke_002"}
        self.assertNotIn("task", fixture_sample)

        multi_key_server = r"""
import json
import sys
from pathlib import Path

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
        if "audio_path" in arguments:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"message": "unexpected audio_path"}}
        else:
            rows = [
                json.loads(line)
                for line in Path(arguments["timeline_jsonl"]).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            sample_key = rows[0]["key"]
            payload = {
                "schema_version": 1,
                "key": sample_key,
                "time_unit": "seconds",
                "time_origin": "conversation_start",
                "system_segments": [
                    {"id": "a1", "start": 2.75, "end": 6.25},
                    {"id": "a2", "start": 8.4, "end": 9.0},
                ],
            }
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
            }
    else:
        resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model_dir = root / "full_duplex_model"
            (model_dir / "artifacts").mkdir(parents=True)
            server_script = model_dir / "server.py"
            server_script.write_text(multi_key_server, encoding="utf-8")
            config = {
                "model": {"name": "full_duplex_model", "task": "FULL_DUPLEX"},
                "server": {
                    "command": [sys.executable, str(server_script)],
                    "protocol": "mcp",
                    "timeout": 30,
                    "startup_timeout_sec": 30,
                    "env": {"DEVICE": "cpu"},
                },
                "tools": [
                    {
                        "name": "evaluate_duplex_timing",
                        "input_schema": {
                            "type": "object",
                            "properties": {"timeline_jsonl": {"type": "string"}},
                            "required": ["timeline_jsonl"],
                        },
                    }
                ],
            }
            (model_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            runtime_id = "test-fd-parallel"
            inventory = {
                "schema": "sure.onboard.runtime_inventory.v2",
                "status": "ready",
                "model": {"name": "full_duplex_model"},
                "policy": {
                    "eval_runtime": "python",
                    "host_python_fallback": False,
                    "image_override_allowed": False,
                },
                "model_runtime": {
                    "required": True,
                    "runtime_id": runtime_id,
                    "lock_sha256": "a" * 64,
                    "server_command": [sys.executable, str(server_script)],
                    "tool_names": ["evaluate_duplex_timing"],
                },
            }
            (model_dir / "artifacts" / "runtime_inventory.json").write_text(
                json.dumps(inventory), encoding="utf-8"
            )

            datasets_root = root / "data"
            jsonl_dir = datasets_root / "sure_benchmark" / "jsonl"
            jsonl_dir.mkdir(parents=True)
            ds_jsonl = jsonl_dir / "full_duplex_smoke.jsonl"
            ds_jsonl.write_text(
                json.dumps(fixture_sample) + "\n" + json.dumps(second_sample) + "\n",
                encoding="utf-8",
            )
            cfg_path = root / "harness.yaml"
            cfg_path.write_text(yaml.safe_dump({"data": {"datasets": str(datasets_root)}}), encoding="utf-8")

            run_dir = root / "product"
            run_dir.mkdir()
            env = {
                **os.environ,
                "MODEL_PYTHON": sys.executable,
                "SURE_EVAL_MODEL_RUNTIME_ID": runtime_id,
                "SURE_EVAL_MODEL_WORKING_DIR": str(model_dir),
                "SURE_EVAL_CONFIG": str(cfg_path),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            ctx = infer_entrypoint.Ctx(
                repo_root=SCRIPT_DIR.parent,
                harness_root=HARNESS_ROOT,
                model_name="full_duplex_model",
                model_dir=model_dir,
                run_dir=run_dir,
                run_id="fd-parallel-test",
                protocol_id="standard_system",
                requested_datasets=["full_duplex_smoke"],
                max_samples=0,
                no_resume=True,
                device="cuda",
                metrics="",
                smoke_samples=None,
                require_nonempty_predictions=False,
                child_env=env,
                tool_name="evaluate_duplex_timing",
                datasets_root=datasets_root,
                datasets=["full_duplex_smoke"],
                num_workers=2,
                gpu_devices=["0", "1"],
            )
            with mock.patch.dict(os.environ, env):
                report = parallel.run_dataset(ctx, "full_duplex_smoke")
                self.assertEqual(report["status"], "completed", report)
                self.assertEqual(report["generated"], 2)
                self.assertEqual(report["effective_workers"], 2)

                published_rows = [
                    json.loads(line)
                    for line in (run_dir / "predictions" / "full_duplex_smoke.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual([r["key"] for r in published_rows], ["full_duplex_smoke_001", "full_duplex_smoke_002"])
                self.assertEqual([r["task"] for r in published_rows], ["FULL_DUPLEX", "FULL_DUPLEX"])
                manifest = json.loads((run_dir / "predictions" / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["datasets"][0]["task"], "FULL_DUPLEX")
                self.assertEqual(manifest["datasets"][0]["language"], "any")

                # Resuming reuses both taskless FULL_DUPLEX rows without launching new workers.
                ctx.no_resume = False
                resumed = parallel.run_dataset(ctx, "full_duplex_smoke")
                self.assertEqual(resumed["status"], "completed", resumed)
                self.assertEqual(resumed["reused"], 2)
                self.assertEqual(resumed["effective_workers"], 0)

    def test_mer_metric_formatting_and_direction_avoid_percentage(self) -> None:
        for metric in ("rmse", "mae", "dynamic_rmse", "dynamic_mae"):
            with self.subTest(metric=metric):
                report = evaluation._standard_report_row_v1(
                    row={"dataset": "mer_smoke", "task": "MER", "metric": metric, "result": {"score": 0.455}},
                    validation={},
                    run_id="run1",
                    protocol_id="strict_core",
                    model_dir=None,
                    tool_name="mer_model",
                )
                self.assertEqual(report["metric"]["unit"], "score")
                self.assertEqual(report["metric"]["display"], "0.455000")
                self.assertNotIn("%", report["metric"]["display"])
                self.assertFalse(report["metric"]["higher_is_better"])

        for metric in ("pcc", "r2", "ccc", "dynamic_pcc", "dynamic_r2", "dynamic_ccc"):
            with self.subTest(metric=metric):
                report = evaluation._standard_report_row_v1(
                    row={"dataset": "mer_smoke", "task": "MER", "metric": metric, "result": {"score": 0.81}},
                    validation={},
                    run_id="run1",
                    protocol_id="strict_core",
                    model_dir=None,
                    tool_name="mer_model",
                )
                self.assertEqual(report["metric"]["unit"], "score")
                self.assertEqual(report["metric"]["display"], "0.810000")
                self.assertTrue(report["metric"]["higher_is_better"])

        # Regression guard: ASR code-switch Mixed Error Rate ("mer") stays a percentage.
        asr_mer = evaluation._standard_report_row_v1(
            row={"dataset": "asr_cs", "task": "ASR", "metric": "mer", "result": {"score": 0.1234}},
            validation={},
            run_id="run1",
            protocol_id="strict_core",
            model_dir=None,
            tool_name="asr_model",
        )
        self.assertEqual(asr_mer["metric"]["unit"], "fraction")
        self.assertEqual(asr_mer["metric"]["display"], "12.34%")
        self.assertFalse(asr_mer["metric"]["higher_is_better"])

    def test_full_duplex_metric_semantics_and_no_events_handling(self) -> None:
        import generate_report_snapshot as snapshot

        # Optimization direction and ms unit for all 4 FULL_DUPLEX timing metrics.
        expected_directions = {
            "ird": False,
            "fsed": False,
            "ert": None,
            "eit": None,
        }
        for metric, expected_direction in expected_directions.items():
            with self.subTest(metric=metric):
                report = evaluation._standard_report_row_v1(
                    row={
                        "dataset": "full_duplex_smoke",
                        "task": "FULL_DUPLEX",
                        "metric": metric,
                        "result": {"score": 250.0, "score_is_measured": True, "sample_count": 1, "measurement_status": "ok"},
                    },
                    validation={},
                    run_id="run1",
                    protocol_id="strict_core",
                    model_dir=None,
                    tool_name="duplex_model",
                )
                self.assertEqual(report["metric"]["unit"], "ms")
                self.assertEqual(report["metric"]["display"], "250.000000 ms")
                self.assertIs(report["metric"]["higher_is_better"], expected_direction)
                self.assertEqual(report["status"], "success")

        # End-to-end real engine check with silent prediction (system_segments=[]) -> no_events!
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pred_txt = root / "full_duplex_smoke.txt"
            pred_jsonl = root / "full_duplex_smoke.jsonl"
            silent_row = {
                "key": "full_duplex_smoke_001",
                "dataset": "full_duplex_smoke",
                "task": "FULL_DUPLEX",
                "prediction": {
                    "schema_version": 1,
                    "key": "full_duplex_smoke_001",
                    "time_unit": "seconds",
                    "time_origin": "conversation_start",
                    "system_segments": [],
                },
                "normalized_prediction": '{"key":"full_duplex_smoke_001","schema_version":1,"system_segments":[],"time_origin":"conversation_start","time_unit":"seconds"}',
            }
            pred_txt.write_text(f"{silent_row['key']}\t{silent_row['normalized_prediction']}\n", encoding="utf-8")
            pred_jsonl.write_text(json.dumps(silent_row) + "\n", encoding="utf-8")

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

            self.assertIsNone(eval_result["score"])
            self.assertIsNone(eval_result["rps"])
            self.assertEqual(eval_result["status"], "no_events")
            self.assertFalse(eval_result["measurement"]["score_is_measured"])
            self.assertEqual(eval_result["measurement"]["sample_count"], 0)
            self.assertEqual(eval_result["measurement"]["measurement_status"], "no_events")
            self.assertEqual(eval_result["measurement"]["compatibility_score"], 0.0)

            payload_row = evaluation._dataset_metric_row(eval_result)
            self.assertIsNone(payload_row["result"]["score"])
            self.assertFalse(payload_row["result"]["score_is_measured"])
            self.assertEqual(payload_row["status"], "no_events")

            # Merge-payload round-trip handles unmeasured no_events rows cleanly.
            roundtrip = evaluation._legacy_result_from_payload_row(payload_row, root / "evaluation_payload.json")
            self.assertIsNone(roundtrip["score"])
            self.assertEqual(roundtrip["status"], "no_events")

            report_row = evaluation._standard_report_row_v1(
                row=payload_row,
                validation={"is_valid": True},
                run_id="run1",
                protocol_id="strict_core",
                model_dir=None,
                tool_name="duplex_model",
            )
            self.assertIsNone(report_row["metric"]["score"])
            self.assertEqual(report_row["metric"]["unit"], "ms")
            self.assertEqual(report_row["metric"]["display"], "N/A (no_events)")
            self.assertFalse(report_row["metric"]["higher_is_better"])
            self.assertFalse(report_row["metric"]["score_is_measured"])
            self.assertEqual(report_row["metric"]["sample_count"], 0)
            self.assertEqual(report_row["metric"]["measurement_status"], "no_events")
            self.assertEqual(report_row["metric"]["compatibility_score"], 0.0)
            self.assertEqual(report_row["status"], "no_events")

            summary_md = snapshot._build_result_summary([report_row])
            self.assertIn("N/A (no_events)", summary_md)
            self.assertIn("no_events", summary_md)


if __name__ == "__main__":
    unittest.main()
