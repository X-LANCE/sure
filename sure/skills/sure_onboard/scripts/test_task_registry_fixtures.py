#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parent
PREPARE = SCRIPTS_DIR / "prepare_fixture.py"
CHECK = SCRIPTS_DIR / "check_fixture.py"
sys.path.insert(0, str(SCRIPTS_DIR))

from materialize_onboard_inputs import task_playbooks_for
from sure.runtime.evaluation.task_registry import speech_understanding_tasks


class TaskRegistryFixtureTests(unittest.TestCase):
    def test_lid_uses_its_task_specific_playbook(self) -> None:
        self.assertEqual(task_playbooks_for("lid"), ["references/task_playbooks/LID.md"])

    def test_se_uses_its_task_specific_playbook(self) -> None:
        self.assertEqual(task_playbooks_for("se"), ["references/task_playbooks/SE.md"])

    def test_every_task_with_a_playbook_resolves_to_it(self) -> None:
        # RIR, TTA and DOA shipped a playbook but no branch, so the generated
        # context_selection named no task guidance for them; `gr` was missing from the
        # speech-understanding set for the same reason.
        expected = {
            "rir": "RIR.md",
            "tta": "TTA.md",
            "doa": "DOA.md",
            "full_duplex": "FULL_DUPLEX.md",
            "mer": "MER.md",
            "gr": "SPEECH_UNDERSTANDING.md",
        }
        for task, playbook in expected.items():
            with self.subTest(task=task):
                self.assertEqual(task_playbooks_for(task), [f"references/task_playbooks/{playbook}"])

    def test_speech_understanding_loads_every_available_atomic_playbook(self) -> None:
        self.assertEqual(
            task_playbooks_for("speech_understanding"),
            [
                "references/task_playbooks/SPEECH_UNDERSTANDING.md",
                "references/task_playbooks/ASR.md",
                "references/task_playbooks/LID.md",
                "references/task_playbooks/KWS.md",
                "references/task_playbooks/TTS.md",
                "references/task_playbooks/VC.md",
            ],
        )

    def test_speech_understanding_stages_complete_engine_suite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            artifacts = run_dir / "artifacts"
            model_dir = root / "model"
            artifacts.mkdir(parents=True)
            model_dir.mkdir()
            resolved = {
                "model_id": "test/speech-understanding",
                "model_name": "test__speech-understanding",
                "model_dir": str(model_dir),
                "task_type": "speech_understanding",
            }
            (artifacts / "model_input_resolved.json").write_text(
                json.dumps(resolved),
                encoding="utf-8",
            )
            manifest_path = artifacts / "fixture_manifest.json"

            prepared = subprocess.run(
                [
                    sys.executable,
                    str(PREPARE),
                    "--run-dir",
                    str(run_dir),
                    "--produces",
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prepared.returncode, 0, msg=prepared.stderr)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["suite_members"]), len(speech_understanding_tasks()))
            self.assertEqual(
                {entry["task_type"] for entry in manifest["subtask_fixtures"]},
                set(manifest["suite_members"]),
            )
            for entry in manifest["subtask_fixtures"]:
                self.assertTrue(Path(entry["gt_jsonl"]).is_file())
                self.assertGreaterEqual(entry["sample_count"], 1)
                self.assertLessEqual(entry["sample_count"], 5)

            checked = subprocess.run(
                [
                    sys.executable,
                    str(CHECK),
                    "--run-dir",
                    str(run_dir),
                    "--produces",
                    str(manifest_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(checked.returncode, 0, msg=checked.stderr)

    def test_custom_fixture_resolution_is_preserved_with_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            artifacts = run_dir / "artifacts"
            model_dir = root / "model"
            source_dir = root / "custom-fixture"
            artifacts.mkdir(parents=True)
            model_dir.mkdir()
            source_dir.mkdir()
            (source_dir / "sample.wav").write_bytes(b"RIFF-custom")
            (source_dir / "gt.jsonl").write_text(
                json.dumps({"audio": "sample.wav", "text": "custom"}) + "\n",
                encoding="utf-8",
            )
            resolved = {
                "model_id": "test/custom",
                "model_name": "test__custom",
                "model_dir": str(model_dir),
                "task_type": "asr",
                "normalized_model_input": {
                    "fixture": {
                        "fixture_status": "needs_input",
                        "fixture_source": "unresolved",
                    }
                },
            }
            (artifacts / "model_input_resolved.json").write_text(json.dumps(resolved), encoding="utf-8")
            manifest_path = artifacts / "fixture_manifest.json"
            prepared = subprocess.run(
                [
                    sys.executable,
                    str(PREPARE),
                    "--run-dir", str(run_dir),
                    "--produces", str(manifest_path),
                    "--source-dir", str(source_dir),
                    "--fixture-source", "model_specific",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(prepared.returncode, 0, msg=prepared.stderr)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["fixture_source"], "model_specific")
            self.assertFalse(manifest["official"])
            self.assertEqual(manifest["provenance"]["source_sha256"], manifest["fixture_sha256"])
            checked = subprocess.run(
                [sys.executable, str(CHECK), "--run-dir", str(run_dir), "--produces", str(manifest_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(checked.returncode, 0, msg=checked.stderr)

    def test_restaging_for_another_task_leaves_only_the_declared_fixture(self) -> None:
        # validate.py takes the first gt.jsonl under <model>/fixture, so a set left
        # behind by an earlier task would be validated instead of the declared one.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            model_dir.mkdir()
            manifest: dict = {}
            for task in ("asr", "lid"):
                run_dir = root / f"run-{task}"
                artifacts = run_dir / "artifacts"
                artifacts.mkdir(parents=True)
                (artifacts / "model_input_resolved.json").write_text(
                    json.dumps({
                        "model_id": "test/retask",
                        "model_name": "test__retask",
                        "model_dir": str(model_dir),
                        "task_type": task,
                    }),
                    encoding="utf-8",
                )
                manifest_path = artifacts / "fixture_manifest.json"
                prepared = subprocess.run(
                    [sys.executable, str(PREPARE), "--run-dir", str(run_dir), "--produces", str(manifest_path)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(prepared.returncode, 0, msg=prepared.stderr)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            staged = sorted(path.resolve() for path in (model_dir / "fixture").glob("**/gt.jsonl"))
            self.assertEqual(staged, [Path(manifest["gt_jsonl"]).resolve()])


    def _prepare_from(self, root: Path, model_dir: Path, source_dir: Path) -> subprocess.CompletedProcess:
        run_dir = root / "run"
        artifacts = run_dir / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "model_input_resolved.json").write_text(
            json.dumps({
                "model_id": "test/restage",
                "model_name": "test__restage",
                "model_dir": str(model_dir),
                "task_type": "asr",
            }),
            encoding="utf-8",
        )
        return subprocess.run(
            [
                sys.executable,
                str(PREPARE),
                "--run-dir", str(run_dir),
                "--produces", str(artifacts / "fixture_manifest.json"),
                "--source-dir", str(source_dir),
                "--fixture-source", "model_specific",
            ],
            capture_output=True,
            text=True,
        )

    def test_restaging_from_the_staged_fixture_keeps_it(self) -> None:
        # A repair re-run can point --source-dir at the copy staged last time.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            staged = model_dir / "fixture" / "asr" / "mini"
            staged.mkdir(parents=True)
            (staged / "sample.wav").write_bytes(b"RIFF-staged")
            (staged / "gt.jsonl").write_text(
                json.dumps({"audio": "sample.wav", "text": "staged"}) + "\n",
                encoding="utf-8",
            )
            prepared = self._prepare_from(root, model_dir, staged)
            self.assertEqual(prepared.returncode, 0, msg=prepared.stderr)
            self.assertTrue((staged / "gt.jsonl").is_file())
            self.assertTrue((staged / "sample.wav").is_file())

    def test_a_source_inside_the_staged_fixture_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            source = model_dir / "fixture" / "asr" / "mini" / "mini"
            source.mkdir(parents=True)
            (source / "sample.wav").write_bytes(b"RIFF-nested")
            (source / "gt.jsonl").write_text(
                json.dumps({"audio": "sample.wav", "text": "nested"}) + "\n",
                encoding="utf-8",
            )
            prepared = self._prepare_from(root, model_dir, source)
            self.assertNotEqual(prepared.returncode, 0)
            self.assertIn("inside", prepared.stderr)
            self.assertTrue((source / "gt.jsonl").is_file())

    def test_a_source_containing_the_staged_fixture_is_refused(self) -> None:
        # --source-dir pointed at the model directory itself: staging would copy
        # the model into its own fixture/ tree after clearing fixture/.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            model_dir.mkdir()
            (model_dir / "sample.wav").write_bytes(b"RIFF-model")
            (model_dir / "gt.jsonl").write_text(
                json.dumps({"audio": "sample.wav", "text": "model"}) + "\n",
                encoding="utf-8",
            )
            earlier = model_dir / "fixture" / "asr" / "mini"
            earlier.mkdir(parents=True)
            (earlier / "gt.jsonl").write_text("{}\n", encoding="utf-8")
            prepared = self._prepare_from(root, model_dir, model_dir)
            self.assertNotEqual(prepared.returncode, 0)
            self.assertIn("contains", prepared.stderr)
            self.assertTrue((earlier / "gt.jsonl").is_file())
            self.assertFalse((model_dir / "fixture" / "asr" / "model").exists())


if __name__ == "__main__":
    unittest.main()
