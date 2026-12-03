#!/usr/bin/env python3
"""Minimal-validation driver for ear1-moss-structured-v2 (SURE SA-ASR).

Stages: import, load, infer, contract. The sealed Model Python is selected by
the gate (cwd .venv rewrite); the checkpoint is addressed through MODEL_PATH.
"""
import argparse
import json
import os
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("MODEL_PATH", ".runtime/moss-transcribe-diarize-10304d92")
FIXTURE = MODEL_DIR.parents[4] / "fixtures" / "tasks" / "sa_asr" / "librispeech_2spk_smoke" / "librispeech_2spk_001.wav"
SAMPLE_OUT = os.environ.get("SAMPLE_OUTPUT_PATH")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("import", "load", "infer", "contract", "all")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--stage", choices=stages, help="validation stage (default: all)")
    selection.add_argument("positional_stage", nargs="?", choices=stages, help=argparse.SUPPRESS)
    args = parser.parse_args()
    stage = args.stage or args.positional_stage or "all"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["MODEL_PATH"] = WEIGHTS
    if stage == "import":
        import torch
        import transformers
        import soundfile
        import soxr
        import moss_transcribe_diarize
        print("imports ok")
        return 0
    import server
    if stage == "load":
        server.load()
        print("load ok")
        return 0
    if stage in ("infer", "contract", "all"):
        state = server.load()
        result = server.decode(state, str(FIXTURE))
        if SAMPLE_OUT:
            output = Path(SAMPLE_OUT)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, ensure_ascii=False) + "\n")
        if stage == "infer":
            print("infer ok")
            return 0
        # contract: top-level nonempty "segments", JSON-serializable
        if not isinstance(result, dict):
            raise SystemExit("contract failed: output is not a JSON object")
        for field in ("segments",):
            if field not in result:
                raise SystemExit(f"contract failed: missing field {field}")
        if not result["segments"]:
            raise SystemExit("contract failed: segments is empty")
        json.dumps(result)
        print("contract ok")
        return 0
    raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    raise SystemExit(main())
