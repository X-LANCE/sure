#!/usr/bin/env python3
"""Gate script for the evaluate unit: validate eval_run_report.json.

Read-only. Called by the Sure hook with:
    python3 scripts/check_agent_eval_report.py --run-dir <runDir> --produces <abs>

The gate proves the report's agent identity against the resolved spec, that a
successful report scores every selected dataset with at least one numeric
metric, and that the batch directory it names exists inside the bundle's
evaluation_runs/ and carries the scoring evidence the report's numbers come
from. A failed report is a valid outcome when it carries an error_code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SURE_INFER_SCRIPTS = Path(__file__).resolve().parents[2] / "sure_infer" / "scripts"
sys.path.insert(0, str(SURE_INFER_SCRIPTS))
from asr_ser_validation import (  # noqa: E402
    is_transcript_asr_result,
    validate_sample_report_file,
    validate_ser_object,
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def gate_errors(run_dir: Path, report_path: Path) -> list[str]:
    report = _read_json(report_path)
    if report is None:
        return [f"eval_run_report.json not found or invalid: {report_path}"]
    if report.get("schema") != "sure.agent_eval.eval_run_report.v1":
        return [f"eval_run_report.json schema must be sure.agent_eval.eval_run_report.v1, got {report.get('schema')!r}"]
    artifacts = run_dir / "artifacts"
    spec = _read_json(artifacts / "agent_spec_resolved.json")
    if spec is None:
        return ["agent_spec_resolved.json not found or invalid; run scripts/resolve_agent.py first"]

    errors: list[str] = []
    if report.get("evaluation_only") is not True:
        errors.append("evaluation_only must be true: the evaluate unit scores existing predictions")
    agent = report.get("agent") if isinstance(report.get("agent"), dict) else {}
    if str(agent.get("name") or "") != str(spec["agent"]["name"]):
        errors.append(f"report agent {agent.get('name')!r} does not match the resolved spec {spec['agent']['name']!r}")
    if str(agent.get("spec_sha256") or "") != str(spec["agent"]["spec_sha256"]):
        errors.append("report agent.spec_sha256 does not match the resolved spec")

    status = report.get("status")
    if status not in ("success", "failed"):
        errors.append(f"status must be success|failed, got {status!r}")
        return errors
    if status == "failed":
        if not str(report.get("error_code") or "").strip():
            errors.append("a failed eval_run_report must declare error_code")
        return errors

    batch_id = str(report.get("batch_id") or "")
    batch_dir = Path(str(report.get("evaluation_runs_dir") or ""))
    product_dir = Path(str(report.get("product_dir") or ""))
    if not batch_id:
        errors.append("a successful eval_run_report must record batch_id")
    if str(product_dir) != str(spec["runtime"]["product_dir"]):
        errors.append(f"product_dir {product_dir} differs from the resolved plan {spec['runtime']['product_dir']}")
    if batch_dir != product_dir / "evaluation_runs" / batch_id:
        errors.append(
            f"evaluation_runs_dir must be <product_dir>/evaluation_runs/{batch_id}, got {batch_dir}"
        )
    if not batch_dir.is_dir():
        errors.append(f"batch directory does not exist: {batch_dir}")

    validation = _read_json(batch_dir / "validation_payload.json")
    if validation is None:
        errors.append(f"validation_payload.json not found or invalid: {batch_dir / 'validation_payload.json'}")
    elif validation.get("is_valid") is not True:
        errors.append("validation_payload.is_valid must be true")
    evaluation = _read_json(batch_dir / "evaluation_payload.json")
    if evaluation is None:
        errors.append(f"evaluation_payload.json not found or invalid: {batch_dir / 'evaluation_payload.json'}")
    for required_name in ("report.jsonl", "report_snapshot.md"):
        required_path = batch_dir / required_name
        if not required_path.is_file() or required_path.stat().st_size == 0:
            errors.append(f"persisted batch is missing {required_name}: {required_path}")
    report_snapshot_text = ""
    if (batch_dir / "report_snapshot.md").is_file():
        report_snapshot_text = (batch_dir / "report_snapshot.md").read_text(encoding="utf-8")
        if "scratch/evaluate" in report_snapshot_text:
            errors.append("report_snapshot.md still references scratch/evaluate")
    payload_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in (evaluation or {}).get("results") or []:
        if not isinstance(row, dict):
            continue
        key = (str(row.get("dataset") or ""), str(row.get("metric") or ""), str(row.get("pipeline_id") or ""))
        if key in payload_by_key:
            errors.append(f"evaluation_payload.json has duplicate result key {key[0]}/{key[1]}/{key[2]}")
            continue
        payload_by_key[key] = row
    payload_scores = {
        key: (row.get("result") or {}).get("score")
        for key, row in payload_by_key.items()
        if isinstance(row.get("result"), dict)
    }

    rows = report.get("datasets")
    if not isinstance(rows, list):
        return errors + ["a successful eval_run_report must list its datasets"]
    by_dataset = {str(row.get("dataset") or ""): row for row in rows if isinstance(row, dict)}
    for item in spec["datasets"]:
        dataset = str(item["dataset"])
        row = by_dataset.get(dataset)
        if row is None:
            errors.append(f"{dataset}: missing from the eval report")
            continue
        metrics = row.get("metrics")
        if not isinstance(metrics, list) or not metrics:
            errors.append(f"{dataset}: a successful eval report must carry at least one metric score")
            continue
        # A metric whose score is neither a number nor null is reported, not filtered
        # away: silently dropping it would let a malformed row ride along unnoticed.
        for metric in metrics:
            score = metric.get("score") if isinstance(metric, dict) else None
            if not isinstance(metric, dict) or (score is not None and not isinstance(score, (int, float))):
                errors.append(f"{dataset}: metric row {metric!r} does not carry a numeric or null score")
        scored = [
            metric
            for metric in metrics
            if isinstance(metric, dict) and isinstance(metric.get("score"), (int, float))
        ]
        if not scored:
            errors.append(f"{dataset}: no numeric metric score recorded")
        if evaluation is None:
            continue
        for metric in scored:
            name = str(metric.get("metric") or "")
            key = (dataset, name, str(metric.get("pipeline_id") or ""))
            if key not in payload_scores:
                errors.append(f"{dataset}: metric {name!r} via {key[2]!r} is not scored by the evaluation payload")
                continue
            if payload_scores[key] != metric["score"]:
                errors.append(
                    f"{dataset}: metric {name!r} score {metric['score']!r} differs from the evaluation payload "
                    f"{payload_scores[key]!r}"
                )
            errors.extend(
                _validate_metric_artifacts(
                    dataset=dataset, key=key, metric=metric, payload_row=payload_by_key[key], batch_dir=batch_dir
                )
            )
    errors.extend(_validate_agent_report_rows(batch_dir, payload_by_key, len(report_snapshot_text) > 0))
    if report_snapshot_text:
        errors.extend(_validate_asr_snapshot_table(report_snapshot_text, payload_by_key))
        errors.extend(_validate_snapshot_other_tables(report_snapshot_text, payload_by_key, batch_dir))
    return errors


def _markdown_section_rows(text: str, heading: str) -> list[list[str]]:
    lines = text.splitlines()
    try:
        start = lines.index(heading)
    except ValueError:
        return []
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells if cell) or cells[:1] in (["Dataset"], ["dataset"]):
            continue
        rows.append(cells)
    return rows


def _validate_asr_snapshot_table(
    text: str, payload_by_key: dict[tuple[str, str, str], dict[str, Any]]
) -> list[str]:
    errors: list[str] = []
    expected_keys = {
        key for key, row in payload_by_key.items() if is_transcript_asr_result(row)
    }
    has_section = "## ASR Derived Metrics" in text.splitlines()
    rows = _markdown_section_rows(text, "## ASR Derived Metrics")
    if not expected_keys:
        if not has_section:
            return errors
        canonical_placeholder = all(
            len(cells) == 8 and all(cell == "N/A" for cell in cells) for cells in rows
        )
        if rows and not canonical_placeholder:
            errors.append("report_snapshot.md ASR table has data rows without transcript ASR results")
        return errors
    if not has_section:
        return ["report_snapshot.md is missing the ASR Derived Metrics section"]
    if not rows:
        return ["report_snapshot.md ASR Derived Metrics table is missing"]
    rows_seen: dict[tuple[str, str, str], int] = {}
    for cells in rows:
        if len(cells) < 8:
            errors.append("report_snapshot.md ASR Derived Metrics row has too few columns")
            continue
        if all(cell == "N/A" for cell in cells):
            errors.append("report_snapshot.md ASR table has an N/A placeholder despite transcript ASR results")
            continue
        key = (cells[0], cells[1], cells[2])
        rows_seen[key] = rows_seen.get(key, 0) + 1
        payload_row = payload_by_key.get(key)
        if payload_row is None:
            errors.append(f"report_snapshot.md ASR table has unknown result {key[0]}/{key[1]}/{key[2]}")
            continue
        derived = payload_row.get("derived_metrics") if isinstance(payload_row.get("derived_metrics"), dict) else {}
        ser = derived.get("ser")
        if isinstance(ser, dict):
            expected_display = f"{float(ser.get('score')) * 100:.2f}%"
            expected = {
                3: expected_display,
                4: str(ser.get("sentence_errors")),
                5: str(ser.get("num_sentences")),
                6: str(payload_row.get("num_samples")),
                7: str(ser.get("source")),
            }
            for index, value in expected.items():
                if cells[index] != value:
                    errors.append(
                        f"report_snapshot.md ASR table value for {key[0]}/{key[1]}/{key[2]} "
                        f"column {index} is {cells[index]!r}, expected {value!r}"
                    )
        else:
            errors.append(f"report_snapshot.md ASR table row for {key[0]}/{key[1]}/{key[2]} lacks SER")
    for key in sorted(expected_keys):
        count = rows_seen.get(key, 0)
        if count == 0:
            errors.append(f"report_snapshot.md ASR table is missing {key[0]}/{key[1]}/{key[2]}")
        elif count > 1:
            errors.append(f"report_snapshot.md ASR table has duplicate row for {key[0]}/{key[1]}/{key[2]}")
    return errors


def _report_rows_by_key(batch_dir: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    path = batch_dir / "report.jsonl"
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        dataset = row.get("dataset") if isinstance(row.get("dataset"), dict) else {}
        metric = row.get("metric") if isinstance(row.get("metric"), dict) else {}
        pipeline = row.get("pipeline") if isinstance(row.get("pipeline"), dict) else {}
        key = (
            str(dataset.get("name") or ""),
            str(metric.get("name") or ""),
            str(pipeline.get("pipeline_id") or ""),
        )
        out.setdefault(key, row)
    return out


def _validate_snapshot_other_tables(
    text: str, payload_by_key: dict[tuple[str, str, str], dict[str, Any]], batch_dir: Path
) -> list[str]:
    errors: list[str] = []
    report_rows = _report_rows_by_key(batch_dir)
    summary_rows = _markdown_section_rows(text, "## Result Summary")
    detail_rows = _markdown_section_rows(text, "## Metric Details")
    per_dataset_rows = _markdown_section_rows(text, "## Per-Dataset Test Results")
    summary_by_key: dict[tuple[str, str], list[str]] = {}
    for cells in summary_rows:
        if len(cells) < 7:
            continue
        summary_by_key[(cells[0], cells[4])] = cells
    detail_by_key: dict[tuple[str, str], list[str]] = {}
    for cells in detail_rows:
        if len(cells) < 5:
            continue
        detail_by_key[(cells[0], cells[1])] = cells
    per_dataset_by_key: dict[tuple[str, str], list[str]] = {}
    for cells in per_dataset_rows:
        if len(cells) < 4:
            continue
        per_dataset_by_key[(cells[0], cells[1])] = cells
    for key, payload_row in payload_by_key.items():
        dataset, metric, _pipeline_id = key
        report_row = report_rows.get(key)
        if report_row is None:
            continue
        metric_doc = report_row.get("metric") if isinstance(report_row.get("metric"), dict) else {}
        expected_display = str(metric_doc.get("display")) if metric_doc.get("display") is not None else None
        expected_raw = str(metric_doc.get("score")) if metric_doc.get("score") is not None else None
        summary_cells = summary_by_key.get((dataset, metric))
        if summary_cells is not None and expected_display is not None:
            if summary_cells[5] != expected_display:
                errors.append(
                    f"report_snapshot.md Result Summary score for {dataset}/{metric} is "
                    f"{summary_cells[5]!r}, expected {expected_display!r}"
                )
        detail_cells = detail_by_key.get((dataset, metric))
        if detail_cells is not None:
            if expected_display is not None and detail_cells[3] != expected_display:
                errors.append(
                    f"report_snapshot.md Metric Details display score for {dataset}/{metric} is "
                    f"{detail_cells[3]!r}, expected {expected_display!r}"
                )
            if expected_raw is not None and detail_cells[4] != expected_raw:
                errors.append(
                    f"report_snapshot.md Metric Details raw score for {dataset}/{metric} is "
                    f"{detail_cells[4]!r}, expected {expected_raw!r}"
                )
        per_cells = per_dataset_by_key.get((dataset, metric))
        if per_cells is not None:
            if expected_display is not None and per_cells[2] != expected_display:
                errors.append(
                    f"report_snapshot.md Per-Dataset display score for {dataset}/{metric} is "
                    f"{per_cells[2]!r}, expected {expected_display!r}"
                )
            if expected_raw is not None and per_cells[3] != expected_raw:
                errors.append(
                    f"report_snapshot.md Per-Dataset raw score for {dataset}/{metric} is "
                    f"{per_cells[3]!r}, expected {expected_raw!r}"
                )
    return errors

def _validate_agent_report_rows(
    batch_dir: Path,
    payload_by_key: dict[tuple[str, str, str], dict[str, Any]],
    has_snapshot: bool,
) -> list[str]:
    errors: list[str] = []
    report_path = batch_dir / "report.jsonl"
    if not report_path.is_file():
        return errors
    rows_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for line_number, line in enumerate(report_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            errors.append(f"report.jsonl has a blank line at {line_number}")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"report.jsonl line {line_number} is invalid JSON: {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"report.jsonl line {line_number} must be an object")
            continue
        key = (
            str((row.get("dataset") or {}).get("name") or "") if isinstance(row.get("dataset"), dict) else "",
            str((row.get("metric") or {}).get("name") or "") if isinstance(row.get("metric"), dict) else "",
            str((row.get("pipeline") or {}).get("pipeline_id") or "") if isinstance(row.get("pipeline"), dict) else "",
        )
        if key in rows_by_key:
            errors.append(f"report.jsonl has duplicate result key {key[0]}/{key[1]}/{key[2]}")
            continue
        rows_by_key[key] = row
    if set(rows_by_key) != set(payload_by_key):
        errors.append("report.jsonl rows do not cover the evaluation payload results exactly")
    for key, payload_row in payload_by_key.items():
        if not is_transcript_asr_result(payload_row):
            continue
        row = rows_by_key.get(key)
        payload_ser = ((payload_row.get("derived_metrics") or {}).get("ser")
                       if isinstance(payload_row.get("derived_metrics"), dict) else None)
        if row is None:
            errors.append(f"report.jsonl is missing row for {key[0]}/{key[1]}/{key[2]}")
            continue
        row_ser = ((row.get("derived_metrics") or {}).get("ser")
                   if isinstance(row.get("derived_metrics"), dict) else None)
        if payload_ser is not None:
            if row_ser is None:
                errors.append(f"report.jsonl row is missing SER for {key[0]}/{key[1]}/{key[2]}")
            else:
                errors.extend(validate_ser_object(row_ser, label=f"report.jsonl SER {key[0]}/{key[1]}/{key[2]}"))
                if row_ser != payload_ser:
                    errors.append(f"report.jsonl SER differs from evaluation payload for {key[0]}/{key[1]}/{key[2]}")
        elif row_ser is not None:
            errors.append(f"report.jsonl row carries SER absent from payload for {key[0]}/{key[1]}/{key[2]}")
    if has_snapshot and any(is_transcript_asr_result(row) for row in payload_by_key.values()):
        if "ASR Derived Metrics" not in (batch_dir / "report_snapshot.md").read_text(encoding="utf-8"):
            errors.append("report_snapshot.md is missing the ASR Derived Metrics table")
    return errors


def _validate_metric_artifacts(
    *,
    dataset: str,
    key: tuple[str, str, str],
    metric: dict[str, Any],
    payload_row: dict[str, Any],
    batch_dir: Path,
) -> list[str]:
    errors: list[str] = []
    label = f"{dataset}/{key[1]}/{key[2]}"
    payload_derived = payload_row.get("derived_metrics") if isinstance(payload_row.get("derived_metrics"), dict) else {}
    payload_ser = payload_derived.get("ser")
    metric_derived = metric.get("derived_metrics") if isinstance(metric.get("derived_metrics"), dict) else {}
    metric_ser = metric_derived.get("ser")
    artifacts = payload_row.get("artifacts") if isinstance(payload_row.get("artifacts"), dict) else {}
    if metric_ser is not None:
        errors.extend(validate_ser_object(metric_ser, label=f"{label} report SER"))
    if payload_ser is not None:
        errors.extend(validate_ser_object(payload_ser, label=f"{label} payload SER"))
        if metric_ser is None:
            errors.append(f"{label}: report is missing derived_metrics.ser")
        elif metric_ser != payload_ser:
            errors.append(f"{label}: report SER differs from the evaluation payload")
        if is_transcript_asr_result(payload_row):
            for artifact_key in ("report", "pipeline_description", "sample_report"):
                value = artifacts.get(artifact_key)
                if not value:
                    errors.append(f"{label}: evaluation payload is missing artifacts.{artifact_key}")
                    continue
                candidate = Path(str(value))
                resolved = candidate if candidate.is_absolute() else batch_dir / candidate
                try:
                    resolved.resolve().relative_to(batch_dir.resolve())
                except ValueError:
                    errors.append(f"{label}: {artifact_key} escapes the batch directory: {value}")
                    continue
                if not resolved.is_file():
                    errors.append(f"{label}: {artifact_key} is not persisted in the batch: {value}")
            sample_value = artifacts.get("sample_report")
            if sample_value:
                candidate = Path(str(sample_value))
                sample_path = candidate if candidate.is_absolute() else batch_dir / candidate
                errors.extend(
                    validate_sample_report_file(
                        sample_path,
                        payload_ser,
                        label=f"{label} sample_report",
                        expected_count=(payload_row.get("sample_scores") or {}).get("count")
                        if isinstance(payload_row.get("sample_scores"), dict)
                        else None,
                        root=batch_dir,
                    )
                )
                meta = payload_row.get("sample_report_meta") if isinstance(payload_row.get("sample_report_meta"), dict) else {}
                expected_sha = meta.get("sample_report_sha256")
                if expected_sha and sample_path.is_file():
                    if hashlib.sha256(sample_path.read_bytes()).hexdigest() != expected_sha:
                        errors.append(f"{label}: sample_report digest differs from sample_report_sha256")
            report_value = artifacts.get("report")
            if report_value:
                candidate = Path(str(report_value))
                report_path = candidate if candidate.is_absolute() else batch_dir / candidate
                if report_path.is_file():
                    try:
                        report_doc = json.loads(report_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError as exc:
                        errors.append(f"{label}: metric report is invalid JSON: {exc}")
                    else:
                        report_ser = None
                        details = report_doc.get("details") if isinstance(report_doc, dict) else None
                        if isinstance(details, dict) and isinstance(details.get("derived_metrics"), dict):
                            report_ser = details["derived_metrics"].get("ser")
                        if report_ser is None and isinstance(report_doc, dict) and isinstance(report_doc.get("derived_metrics"), dict):
                            report_ser = report_doc["derived_metrics"].get("ser")
                        if payload_ser is not None:
                            if report_ser is None:
                                errors.append(f"{label}: persisted metric report is missing SER")
                            else:
                                errors.extend(validate_ser_object(report_ser, label=f"{label} persisted report SER"))
                                if report_ser != payload_ser:
                                    errors.append(f"{label}: persisted metric report SER differs from payload")
                else:
                    errors.append(f"{label}: metric report is not persisted in the batch: {report_value}")
    elif metric_ser is not None:
        errors.append(f"{label}: report carries SER but the evaluation payload does not")
    elif is_transcript_asr_result(payload_row):
        errors.append(f"{label}: transcript ASR result has no SER in the evaluation payload")
    if metric_ser is not None and payload_ser is None:
        errors.extend(validate_ser_object(metric_ser, label=f"{label} report SER"))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate eval_run_report.json for /sure_agent_eval")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--produces", required=True, help="absolute path to eval_run_report.json")
    args = parser.parse_args()
    errors = gate_errors(Path(args.run_dir), Path(args.produces))
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
