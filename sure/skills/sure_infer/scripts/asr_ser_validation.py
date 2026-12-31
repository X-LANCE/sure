"""Shared validation for ASR SER, sample reports, and publish snapshots.

The same rules are used by the inference/reval report gates and the agent
evaluation gate so a tampered or missing SER cannot pass one path while failing
another.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

TRANSCRIPT_METRICS = {"wer", "cer", "mer", "tts_wer", "tts_cer", "wer_canonical", "cer_canonical"}
SER_REQUIRED_FIELDS = (
    "score",
    "sentence_errors",
    "num_sentences",
    "unit",
    "higher_is_better",
    "source",
    "definition",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate_ser_object(ser: Any, *, label: str = "SER") -> list[str]:
    """Validate the derived_metrics.ser object shape and arithmetic."""
    if not isinstance(ser, dict):
        return [f"{label} must be an object"]
    errors: list[str] = []
    for name in SER_REQUIRED_FIELDS:
        if name not in ser:
            errors.append(f"{label} is missing {name}")
    e = ser.get("sentence_errors")
    n = ser.get("num_sentences")
    e_is_int = _is_int(e)
    n_is_int = _is_int(n)
    if not _is_int(e):
        errors.append(f"{label}.sentence_errors must be an integer")
    if not _is_int(n):
        errors.append(f"{label}.num_sentences must be an integer")
    unit = ser.get("unit")
    if not isinstance(unit, str):
        errors.append(f"{label}.unit must be a string")
    if not isinstance(ser.get("higher_is_better"), bool):
        errors.append(f"{label}.higher_is_better must be a boolean")
    if not isinstance(ser.get("source"), str):
        errors.append(f"{label}.source must be a string")
    if not isinstance(ser.get("definition"), str):
        errors.append(f"{label}.definition must be a string")
    if e_is_int and n_is_int:
        e_int = int(e)  # type: ignore[arg-type]
        n_int = int(n)  # type: ignore[arg-type]
        if e_int < 0 or n_int < 0 or e_int > n_int:
            errors.append(f"{label} counts are out of range: {e_int}/{n_int}")
        elif n_int == 0:
            if ser.get("score") is not None:
                errors.append(f"{label}.score must be null when num_sentences is 0")
        else:
            expected = e_int / n_int
            actual = ser.get("score")
            if not _is_number(actual) or abs(float(actual) - expected) > 1e-9:
                errors.append(
                    f"{label}.score {actual!r} does not match sentence_errors/num_sentences ({expected})"
                )
    else:
        # Still reject obviously wrong score types.
        if ser.get("score") is not None and not _is_number(ser.get("score")):
            errors.append(f"{label}.score must be a number or null")
    return errors


def load_sample_rows(path: Path, *, label: str = "sample report") -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows, [f"{label} is missing: {path}"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            errors.append(f"{label} has a blank line at {line_number}")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{label} line {line_number} is invalid JSON: {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"{label} line {line_number} must be an object")
            continue
        rows.append(row)
    return rows, errors


def validate_sample_rows(
    rows: list[dict[str, Any]],
    ser: dict[str, Any] | None,
    *,
    label: str = "sample report",
    expected_count: int | None = None,
) -> list[str]:
    errors: list[str] = []
    if expected_count is not None and len(rows) != expected_count:
        errors.append(f"{label} row count {len(rows)} differs from expected {expected_count}")
    sentence_errors = 0
    for index, row in enumerate(rows, 1):
        details = row.get("details")
        if not isinstance(details, dict):
            errors.append(f"{label} row {index} is missing details")
            continue
        counts: dict[str, int] = {}
        for name in ("all", "cor", "sub", "del", "ins"):
            value = details.get(name)
            if not _is_int(value) or value < 0:
                errors.append(f"{label} row {index} has invalid {name}")
                continue
            counts[name] = value
        if len(counts) == 5 and counts["all"] != counts["cor"] + counts["sub"] + counts["del"]:
            errors.append(f"{label} row {index} violates all=cor+sub+del")
        errs = counts.get("sub", 0) + counts.get("del", 0) + counts.get("ins", 0)
        sent_err = row.get("sentence_error")
        if not isinstance(sent_err, bool) or sent_err != (errs > 0):
            errors.append(f"{label} row {index} has inconsistent sentence_error")
        elif sent_err:
            sentence_errors += 1
    if isinstance(ser, dict):
        n = ser.get("num_sentences")
        e = ser.get("sentence_errors")
        if _is_int(n) and len(rows) != n:
            errors.append(f"{label} row count {len(rows)} does not match SER num_sentences {n}")
        if _is_int(e) and sentence_errors != e:
            errors.append(
                f"{label} sentence_error count {sentence_errors} does not match SER sentence_errors {e}"
            )
    return errors


def validate_sample_report_file(
    path: Path,
    ser: dict[str, Any] | None,
    *,
    label: str = "sample report",
    expected_count: int | None = None,
    root: Path | None = None,
) -> list[str]:
    if root is not None:
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError:
            return [f"{label} path escapes its root: {path}"]
    rows, errors = load_sample_rows(path, label=label)
    errors.extend(validate_sample_rows(rows, ser, label=label, expected_count=expected_count))
    return errors


def validate_publish_snapshot(publish: dict[str, Any], *, label: str = "asr_publish") -> list[str]:
    """Validate the engine publish snapshot metadata and its file digests."""
    errors: list[str] = []
    if not isinstance(publish, dict) or not publish:
        return [f"{label} is missing"]
    transaction_id = str(publish.get("transaction_id") or "")
    snapshot_raw = publish.get("snapshot_dir")
    if not transaction_id:
        errors.append(f"{label} is missing transaction_id")
    if not snapshot_raw:
        errors.append(f"{label} is missing snapshot_dir")
        return errors
    snapshot = Path(str(snapshot_raw))
    if not snapshot.is_dir():
        return [f"{label} snapshot directory is missing: {snapshot}"]
    manifest_path = Path(str(publish.get("manifest_path") or snapshot / "asr_outputs.json"))
    if not manifest_path.is_file():
        return [f"{label} snapshot manifest is missing: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{label} snapshot manifest is invalid JSON: {exc}"]
    if str(manifest.get("status") or "") != "completed":
        errors.append(f"{label} snapshot manifest is not completed: {manifest.get('status')!r}")
    if str(manifest.get("transaction_id") or "") != transaction_id:
        errors.append(f"{label} snapshot manifest transaction_id does not match")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    if not files:
        errors.append(f"{label} snapshot manifest lists no files")
    for name, expected in files.items():
        if not isinstance(expected, dict):
            errors.append(f"{label} snapshot file entry is invalid: {name}")
            continue
        candidate = snapshot / str(name)
        try:
            candidate.resolve().relative_to(snapshot.resolve())
        except ValueError:
            errors.append(f"{label} snapshot file escapes its directory: {name}")
            continue
        if not candidate.is_file():
            errors.append(f"{label} snapshot file is missing: {name}")
            continue
        if candidate.stat().st_size != expected.get("size_bytes"):
            errors.append(f"{label} snapshot file size mismatch: {name}")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected.get("sha256"):
            errors.append(f"{label} snapshot file digest mismatch: {name}")
    return errors


def is_transcript_asr_result(row: dict[str, Any]) -> bool:
    task = str(row.get("task") or "").upper()
    metric = str(row.get("metric") or "").lower()
    return task == "ASR" and metric in TRANSCRIPT_METRICS
