#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import asr_ser_validation as validation  # noqa: E402
import check_run_report  # noqa: E402
import run_eval  # noqa: E402


SER = {
    "score": 0.6,
    "sentence_errors": 3,
    "num_sentences": 5,
    "unit": "fraction",
    "higher_is_better": False,
    "source": "engine_report",
    "definition": "utterances with sub+del+ins>0 divided by scored reference utterances",
}


def _sample_rows(errors: int, total: int) -> list[dict]:
    rows = []
    for index in range(total):
        is_error = index < errors
        rows.append(
            {
                "key": f"s{index}",
                "sentence_error": is_error,
                "details": {
                    "all": 1,
                    "cor": 0 if is_error else 1,
                    "sub": 1 if is_error else 0,
                    "del": 0,
                    "ins": 0,
                },
            }
        )
    return rows


class SerValidationTests(unittest.TestCase):
    def test_valid_ser(self) -> None:
        self.assertEqual(validation.validate_ser_object(SER), [])

    def test_rejects_bad_values(self) -> None:
        for bad in (
            {**SER, "score": 0.4},
            {**SER, "score": "0.6"},
            {**SER, "sentence_errors": True},
            {**SER, "sentence_errors": 6},
            {**SER, "unit": None},
        ):
            self.assertTrue(validation.validate_ser_object(bad))

    def test_zero_sentences_requires_null_score(self) -> None:
        zero = {**SER, "sentence_errors": 0, "num_sentences": 0, "score": None}
        self.assertEqual(validation.validate_ser_object(zero), [])
        self.assertTrue(validation.validate_ser_object({**zero, "score": 0.0}))

    def test_sample_rows_recompute_matches_ser(self) -> None:
        rows = _sample_rows(3, 5)
        self.assertEqual(validation.validate_sample_rows(rows, SER), [])
        tampered = rows[:]
        tampered[0] = {**tampered[0], "sentence_error": False}
        self.assertTrue(validation.validate_sample_rows(tampered, SER))


class TransientCopyTests(unittest.TestCase):
    def test_copy_tree_skips_transactions_and_scrubs_refs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scratch = root / "scratch"
            (scratch / ".asr_transactions" / "tx").mkdir(parents=True)
            (scratch / ".asr_transactions" / "tx" / "report.json").write_text("{}", encoding="utf-8")
            payload = {
                "asr_publish": {
                    "transaction_id": "tx",
                    "snapshot_dir": str(scratch / ".asr_transactions" / "tx"),
                    "files": {"report.json": {"size_bytes": 2, "sha256": "aa"}},
                },
                "sample_scores": {"transaction_id": "tx", "snapshot_dir": str(scratch / ".asr_transactions" / "tx")},
            }
            (scratch / "evaluation_payload.json").write_text(json.dumps(payload), encoding="utf-8")
            (scratch / "sample_reports").mkdir()
            sample_bytes = (
                json.dumps(
                    {
                        "key": "a",
                        "reference": "read .asr_transactions/log",
                        "prediction": "read .asr_transactions/log",
                        "hypothesis": "read .asr_transactions/log",
                    }
                )
                + "\n"
            ).encode("utf-8")
            (scratch / "sample_reports" / "wer.jsonl").write_bytes(sample_bytes)
            destination = root / "batch"
            run_eval._copy_tree(
                scratch, destination, path_replacements=(str(scratch), "evaluation_runs/batch")
            )
            self.assertFalse((destination / ".asr_transactions").exists())
            copied = json.loads((destination / "evaluation_payload.json").read_text(encoding="utf-8"))
            serialized = json.dumps(copied)
            self.assertNotIn(".asr_transactions", serialized)
            self.assertEqual(copied["asr_publish"]["transaction_id"], "tx")
            self.assertEqual(
                (destination / "sample_reports" / "wer.jsonl").read_bytes(), sample_bytes
            )


class CheckRunReportSerTests(unittest.TestCase):
    def _build(self, root: Path, ser: dict | None, *, write_sample: bool = True) -> None:
        (root / "predictions").mkdir(parents=True, exist_ok=True)
        (root / "metrics").mkdir(exist_ok=True)
        (root / "sample_reports").mkdir(exist_ok=True)
        (root / "report_snapshot.md").write_text("", encoding="utf-8")
        (root / "protocol.yaml").write_text("{}\n", encoding="utf-8")
        for name in ("a.txt", "a.jsonl"):
            (root / "predictions" / name).write_text("", encoding="utf-8")
        sample_path = root / "sample_reports" / "a.jsonl"
        if write_sample:
            sample_path.write_text(
                "\n".join(json.dumps(row) for row in _sample_rows(3, 5)) + "\n", encoding="utf-8"
            )
        row = {
            "schema": "sure.eval.payload.dataset_metric.v2",
            "dataset": "d",
            "task": "ASR",
            "metric": "wer",
            "pipeline_id": "p",
            "evaluation_backend": "external",
            "result": {"score": 0.5},
            "artifacts": {"sample_report": "sample_reports/a.jsonl"},
            "sample_scores": {"status": "written", "count": 5},
        }
        if ser is not None:
            row["derived_metrics"] = {"ser": ser}
        payload = {"schema": "sure.eval.payload.v2", "results": [row]}
        (root / "evaluation_payload.json").write_text(json.dumps(payload), encoding="utf-8")
        report_row = {
            "schema": "sure.eval.report.dataset_metric.v1",
            "run": {},
            "model": {},
            "dataset": {"name": "d"},
            "prediction": {},
            "metric": {"name": "wer", "higher_is_better": False},
            "pipeline": {"pipeline_id": "p"},
            "artifacts": {"sample_report": "sample_reports/a.jsonl"},
            "status": "success",
        }
        if ser is not None:
            report_row["derived_metrics"] = {"ser": ser}
        (root / "report.jsonl").write_text(json.dumps(report_row) + "\n", encoding="utf-8")

    def test_valid_current_asr_row_passes_ser_checks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build(root, SER)
            self.assertEqual(check_run_report._validate_payload_asr_ser(root, {"results": [json.loads((root / "evaluation_payload.json").read_text())["results"][0]]}, []), [])

    def test_missing_or_tampered_ser_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build(root, None)
            row = json.loads((root / "evaluation_payload.json").read_text())["results"][0]
            self.assertTrue(check_run_report._validate_payload_asr_ser(root, [row], []))
            self._build(root, {**SER, "score": 0.4})
            row = json.loads((root / "evaluation_payload.json").read_text())["results"][0]
            self.assertTrue(check_run_report._validate_payload_asr_ser(root, [row], []))

    def test_sample_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._build(root, SER)
            (root / "sample_reports" / "a.jsonl").write_text(
                "\n".join(json.dumps(row) for row in _sample_rows(2, 5)) + "\n", encoding="utf-8"
            )
            row = json.loads((root / "evaluation_payload.json").read_text())["results"][0]
            self.assertTrue(check_run_report._validate_payload_asr_ser(root, [row], []))


if __name__ == "__main__":
    unittest.main()


class MainReportSummaryTests(unittest.TestCase):
    def test_scratch_report_without_summary_falls_back_to_manifest(self) -> None:
        sys.path.insert(0, str(SCRIPTS.parents[1] / "sure_eval" / "scripts"))
        import check_eval_run_report as eval_gate

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            payload_row = {
                "dataset": "d",
                "task": "ASR",
                "metric": "wer",
                "pipeline_id": "p",
                "result": {"score": 0.5},
                "derived_metrics": {"ser": SER},
            }
            summary = {
                "comparisons": [
                    {
                        "dataset": "d",
                        "metric": "wer",
                        "pipelines": [
                            {"pipeline_id": "p", "score": 0.5, "derived_metrics": {"ser": SER}}
                        ],
                    }
                ]
            }
            manifest = run / "model_eval_manifest.json"
            manifest.write_text(json.dumps({"summary": summary}), encoding="utf-8")
            main = run / "main_agent_run_report.json"
            main.write_text(json.dumps({"model_eval_manifest": str(manifest)}), encoding="utf-8")
            errors = eval_gate._validate_main_agent_report_summary(
                {"model_eval_manifest": str(manifest)},
                main_report_path=main,
                run_dir=run,
                payload_by_key={("d", "wer", "p"): payload_row},
                run_report={"summary": summary},
            )
            self.assertEqual(errors, [])
            # Empty summary or missing coverage still fails.
            manifest.write_text(json.dumps({"summary": {}}), encoding="utf-8")
            self.assertTrue(
                eval_gate._validate_main_agent_report_summary(
                    {"model_eval_manifest": str(manifest)},
                    main_report_path=main,
                    run_dir=run,
                    payload_by_key={("d", "wer", "p"): payload_row},
                    run_report={"summary": summary},
                )
            )
