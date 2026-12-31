#!/usr/bin/env python3
"""Score an agent bundle with the pinned sure-evaluation engine.

Thin wrapper over the /sure_eval backend (``run_eval.py`` helpers +
``evaluate_predictions.py`` with the external backend in the locked Evaluation
Runtime): validates the bundle predictions, resolves each requested metric to
the engine's default pipeline for the dataset's task and language, runs the
scorer, appends the batch below ``<product_dir>/evaluation_runs/`` and writes
``eval_run_report.json`` (schema sure.agent_eval.eval_run_report.v1) into the
run artifacts. Evaluation-only: this script never starts a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
HARNESS_ROOT = Path(__file__).resolve().parents[4]
SURE_INFER_SCRIPTS = SCRIPT_DIR.parents[1] / "sure_infer" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SURE_INFER_SCRIPTS))
sys.path.insert(0, str(HARNESS_ROOT))

import run_eval  # noqa: E402
from asr_ser_validation import is_transcript_asr_result  # noqa: E402

EVAL_REPORT_SCHEMA = "sure.agent_eval.eval_run_report.v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _count_nonempty_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def _failed_report(
    args: argparse.Namespace,
    *,
    spec: dict[str, Any] | None,
    error_code: str,
    batch_id: str | None = None,
    product_dir: str = "",
    evaluation_runs_dir: str = "",
) -> dict[str, Any]:
    agent = {"name": "", "spec_sha256": "0" * 64}
    if spec:
        agent = {
            "name": str(spec["agent"]["name"]),
            "spec_sha256": str(spec["agent"]["spec_sha256"]),
        }
    report = {
        "schema": EVAL_REPORT_SCHEMA,
        "run_id": str(args.run_id),
        "status": "failed",
        "error_code": error_code,
        "agent": agent,
        "evaluation_only": True,
        "batch_id": batch_id or f"agent_eval_{secrets.token_hex(12)}",
        "product_dir": product_dir,
        "evaluation_runs_dir": evaluation_runs_dir,
        "datasets": [],
        "engine": None,
        "created_at": _utc_now(),
    }
    _write_json(Path(args.run_dir) / "artifacts" / "eval_run_report.json", report)
    return report


def _relocate_manifest_path(value: Any, *, scratch: Path, batch_dir: Path) -> Any:
    if not isinstance(value, str) or not value:
        return value
    source = Path(value)
    if not source.is_absolute():
        return value.replace(os.sep, "/")
    try:
        relative = source.resolve().relative_to(scratch.resolve())
    except ValueError:
        return value
    destination = batch_dir / relative
    if source.is_file() and not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return relative.as_posix()


def _relocate_prediction_manifests(*, scratch: Path, batch_dir: Path) -> None:
    pred_dir = batch_dir / "predictions"
    manifest_path = pred_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        manifest["run_dir"] = "."
        manifest["predictions_dir"] = "predictions"
        for entry in manifest.get("datasets") or []:
            if not isinstance(entry, dict):
                continue
            for key in ("txt", "jsonl"):
                if entry.get(key):
                    entry[key] = _relocate_manifest_path(entry[key], scratch=scratch, batch_dir=batch_dir)
            for path_key, sha_key in (("txt", "txt_sha256"), ("jsonl", "jsonl_sha256")):
                if not entry.get(path_key):
                    continue
                target = batch_dir / str(entry[path_key])
                expected = entry.get(sha_key)
                if not target.is_file():
                    raise ValueError(f"relocated prediction manifest target is missing: {target}")
                if expected:
                    digest = hashlib.sha256(target.read_bytes()).hexdigest()
                    if digest != expected:
                        raise ValueError(f"relocated prediction manifest digest mismatch: {target}")
        _write_json(manifest_path, manifest)
    conversion_path = pred_dir / "conversion_manifest.json"
    if conversion_path.is_file():
        conversion = _read_json(conversion_path)
        conversion["run_dir"] = "."
        conversion["predictions_dir"] = "predictions"
        for entry in conversion.get("datasets") or []:
            if not isinstance(entry, dict):
                continue
            source_artifacts = entry.get("source_artifacts")
            if isinstance(source_artifacts, dict):
                for key, value in list(source_artifacts.items()):
                    source_artifacts[key] = _relocate_manifest_path(
                        value, scratch=scratch, batch_dir=batch_dir
                    )
            steps = entry.get("steps")
            if isinstance(steps, list):
                for step in steps:
                    if isinstance(step, dict):
                        for key in ("input", "output"):
                            if step.get(key):
                                step[key] = _relocate_manifest_path(
                                    step[key], scratch=scratch, batch_dir=batch_dir
                                )
        _write_json(conversion_path, conversion)


def _strip_invalid_context_paths(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_invalid_context_paths(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _strip_invalid_context_paths(item)
            for key, item in value.items()
            if key != "external_output_dir"
        }
    return value


def _verify_agent_batch_layout(batch_dir: Path, scratch: Path) -> None:
    for path in batch_dir.rglob("*"):
        if ".asr_transactions" in path.parts:
            raise ValueError(f"agent batch contains a transient transaction path: {path}")
        if path.is_symlink():
            raise ValueError(f"agent batch must not contain symlinks: {path}")
    scratch_text = str(scratch.resolve())
    for path in batch_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".json", ".jsonl"}:
            try:
                if path.suffix.lower() == ".jsonl":
                    values = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                else:
                    values = [json.loads(path.read_text(encoding="utf-8"))]
            except json.JSONDecodeError:
                continue
            if scratch_text in json.dumps(values, ensure_ascii=False):
                raise ValueError(f"agent batch metadata still references scratch: {path}")
        elif path.name == "report_snapshot.md":
            text = path.read_text(encoding="utf-8")
            if scratch_text in text or "scratch/evaluate" in text:
                raise ValueError(f"agent batch snapshot still references scratch: {path}")


def _persist_payload_artifacts(
    *, scratch: Path, batch_dir: Path, payload: dict[str, Any]
) -> None:
    """Copy stable scoring artifacts into the batch and localize references."""

    def localize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: localize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [localize(item) for item in value]
        if isinstance(value, str):
            candidate = Path(value)
            if candidate.is_absolute():
                try:
                    relative = candidate.resolve().relative_to(scratch.resolve())
                except ValueError:
                    return value
                return relative.as_posix()
            return value.replace(os.sep, "/")
        return value

    for row in payload.get("results") or []:
        if not isinstance(row, dict):
            continue
        artifacts = row.get("artifacts")
        if not isinstance(artifacts, dict):
            continue
        for key, value in list(artifacts.items()):
            if not isinstance(value, str) or not value:
                continue
            source = Path(value)
            if not source.is_absolute():
                source = scratch / source
            if not source.exists():
                if key in {"report", "pipeline_description", "sample_report"}:
                    raise FileNotFoundError(f"referenced evaluation artifact is missing: {key}={source}")
                continue
            try:
                relative = source.resolve().relative_to(scratch.resolve())
            except ValueError:
                continue
            destination = batch_dir / relative
            if source.is_dir():
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.copytree(source, destination)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            artifacts[key] = relative.as_posix()
    payload["results"] = localize(payload.get("results") or [])


def run_agent_eval(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = Path(args.run_dir).expanduser().resolve()
    artifacts = run_dir / "artifacts"
    spec_path = artifacts / "agent_spec_resolved.json"
    execution_path = artifacts / "execution_result.json"
    if not spec_path.is_file():
        return _failed_report(args, spec=None, error_code="AGENT_SPEC_NOT_RESOLVED")
    spec = _read_json(spec_path)
    agent = spec["agent"]
    if not execution_path.is_file():
        return _failed_report(args, spec=spec, error_code="AGENT_EXECUTION_MISSING")
    execution = _read_json(execution_path)
    product_dir = Path(str(execution.get("product_dir") or spec["runtime"]["product_dir"]))
    if execution.get("job_status") != "succeeded":
        return _failed_report(
            args,
            spec=spec,
            error_code="AGENT_EXECUTION_FAILED",
            product_dir=str(product_dir),
        )

    datasets = [str(item["dataset"]) for item in spec["datasets"]]
    device = str(args.device or spec["runtime"].get("device") or "cpu")
    batch_id = f"agent_eval_{secrets.token_hex(12)}"
    batch_dir = product_dir / "evaluation_runs" / batch_id
    scratch = run_dir / "scratch" / "evaluate"
    scratch.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    try:
        source_payload = {
            "source_kind": "local_infer_run",
            "source_results_dir": str(product_dir),
            "model_dir": spec["stages"][0]["model_dir"],
        }
        config_path = run_eval._harness_config(
            scratch,
            None,
            source=source_payload,
            approved_models_root=Path(spec["stages"][0]["model_dir"]).parent,
            approved_results_root=None,
        )
        validate_cmd = [
            sys.executable,
            str(SURE_INFER_SCRIPTS / "validate_prediction_files.py"),
            "--dataset",
            *datasets,
            "--pred-dir",
            str(product_dir / "predictions"),
            "--require-nonempty",
            "--config",
            str(config_path),
            "--output",
            str(scratch / "validation_payload.json"),
        ]
        run_eval._run(validate_cmd)

        # evaluate_predictions.py records run-relative artifact paths, so the
        # predictions it scores must live under its --run-dir; stage a copy in
        # scratch instead of pointing it at the product tree.
        scratch_pred = scratch / "predictions"
        if scratch_pred.exists():
            shutil.rmtree(scratch_pred)
        shutil.copytree(product_dir / "predictions", scratch_pred)

        imported = [
            {"dataset": str(item["dataset"]), "task": str(item["task"]), "language": str(item["language"])}
            for item in spec["datasets"]
        ]
        engine_root = run_eval.EVALUATION_ENGINE_ROOT
        pipeline_ids, _ = run_eval._pipeline_ids_for_metrics(
            list(spec["metrics"]), engine_root=engine_root, imported=imported
        )

        eval_cmd = [
            sys.executable,
            str(SURE_INFER_SCRIPTS / "evaluate_predictions.py"),
            "--dataset",
            *datasets,
            "--pred-dir",
            str(scratch_pred),
            "--tool-name",
            str(agent["name"]),
            "--protocol-id",
            "standard_system",
            "--run-dir",
            str(scratch),
            "--validation-payload",
            str(scratch / "validation_payload.json"),
            "--config",
            str(config_path),
            "--evaluation-backend",
            "external",
            "--output",
            str(scratch / "evaluation_payload.json"),
            "--external-runs-dir",
            str(scratch / "external_runs"),
            "--evaluation-device",
            device,
            "--no-copy-source-report",
            "--evaluation-engine-root",
            str(engine_root),
        ]
        for pipeline_id in pipeline_ids:
            eval_cmd.extend(["--pipeline-id", pipeline_id])
        eval_env = os.environ.copy()
        eval_env.update(
            {
                "SURE_EVAL_EXECUTION_PATH": "agent_chain",
                "SURE_EVAL_EXECUTION_REQUESTED": "local",
                "SURE_EVAL_EXECUTION_SURFACE_TYPE": "sure_agent_eval",
                "SURE_EVAL_EXECUTION_GENERATION_METHOD": "agent_runner_chain",
                "SURE_EVAL_PREDICTION_GENERATED_BY": "scripts/agent_runner.py",
            }
        )
        run_eval._run(eval_cmd, env=eval_env)

        payload = _read_json(scratch / "evaluation_payload.json")
        engine = None
        try:
            info = run_eval._engine_info(str(engine_root))
            engine = {"engine_root": info["engine_root"], "commit": info["commit"]}
        except Exception:
            engine = None

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in payload.get("results") or []:
            if not isinstance(row, dict):
                continue
            dataset = str(row.get("dataset") or "")
            result = row.get("result") if isinstance(row.get("result"), dict) else {}
            score = result.get("score")
            metric_row: dict[str, Any] = {
                "metric": str(row.get("metric") or ""),
                "pipeline_id": str(row.get("pipeline_id") or ""),
                "score": score if isinstance(score, (int, float)) else None,
            }
            derived = row.get("derived_metrics")
            if (
                isinstance(derived, dict)
                and isinstance(derived.get("ser"), dict)
                and is_transcript_asr_result(row)
            ):
                metric_row["derived_metrics"] = derived
            grouped.setdefault(dataset, []).append(metric_row)
        by_dataset = {str(item["dataset"]): item for item in spec["datasets"]}
        report_datasets = []
        for dataset in datasets:
            meta = by_dataset[dataset]
            report_datasets.append(
                {
                    "dataset": dataset,
                    "task": str(meta["task"]),
                    "language": str(meta["language"]),
                    "num_samples": _count_nonempty_lines(product_dir / "predictions" / f"{dataset}.txt"),
                    "metrics": grouped.get(dataset, []),
                }
            )
        # Persist the scoring evidence next to the engine's per-dataset outputs.
        _persist_payload_artifacts(scratch=scratch, batch_dir=batch_dir, payload=payload)
        if (scratch / "report.jsonl").is_file():
            shutil.copy2(scratch / "report.jsonl", batch_dir / "report.jsonl")
        if (scratch / "protocol.yaml").is_file():
            shutil.copy2(scratch / "protocol.yaml", batch_dir / "protocol.yaml")
        if (scratch / "predictions").is_dir():
            destination_predictions = batch_dir / "predictions"
            if destination_predictions.exists():
                shutil.rmtree(destination_predictions)
            shutil.copytree(scratch / "predictions", destination_predictions)
        shutil.copy2(scratch / "validation_payload.json", batch_dir / "validation_payload.json")
        _relocate_prediction_manifests(scratch=scratch, batch_dir=batch_dir)
        localized_payload = _strip_invalid_context_paths(run_eval._strip_transient_metadata(payload))
        _write_json(batch_dir / "evaluation_payload.json", localized_payload)
        if (
            (batch_dir / "report.jsonl").is_file()
            and (batch_dir / "protocol.yaml").is_file()
        ):
            snapshot_text = run_eval.build_snapshot(batch_dir)
            (batch_dir / "report_snapshot.md").write_text(snapshot_text, encoding="utf-8")
        elif (scratch / "report_snapshot.md").is_file():
            shutil.copy2(scratch / "report_snapshot.md", batch_dir / "report_snapshot.md")
        _verify_agent_batch_layout(batch_dir, scratch)

        report = {
            "schema": EVAL_REPORT_SCHEMA,
            "run_id": str(args.run_id),
            "status": "success",
            "error_code": None,
            "agent": {"name": str(agent["name"]), "spec_sha256": str(agent["spec_sha256"])},
            "evaluation_only": True,
            "batch_id": batch_id,
            "product_dir": str(product_dir),
            "evaluation_runs_dir": str(batch_dir),
            "datasets": report_datasets,
            "engine": engine,
            "created_at": _utc_now(),
        }
        _write_json(artifacts / "eval_run_report.json", report)
        return report
    except Exception as exc:  # noqa: BLE001 - every failure becomes a terminal failed report
        print(str(exc), file=sys.stderr)
        return _failed_report(
            args,
            spec=spec,
            error_code="EVALUATION_FAILED",
            batch_id=batch_id,
            product_dir=str(product_dir),
            evaluation_runs_dir=str(batch_dir),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Score an agent bundle with the pinned evaluation engine")
    parser.add_argument("--run-dir", required=True, help="Sure invocation run directory")
    parser.add_argument("--run-id", help="Run id recorded in the report (default: run directory name)")
    parser.add_argument("--device", help="Override the resolved plan's runtime.device (default: cpu)")
    args = parser.parse_args()
    args.run_id = args.run_id or Path(args.run_dir).expanduser().resolve().name
    report = run_agent_eval(args)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
