# MOSS-Transcribe-Diarize structured decoding for SURE

This JSONL server takes one mono recording per request for speaker-attributed ASR. Pass its filename in the `audio_path` field. The server returns a JSON object with a `segments` array containing speaker, timing and transcription fields. It keeps the model loaded between requests.

## Setup

Run the following from this directory on a CUDA host with BF16 support. The validated environment used Python 3.12.15, CUDA 11.8 wheels and SDPA.

```sh
uv venv --python 3.12.15 .venv
uv pip install --python .venv/bin/python --require-hashes --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match -r requirements.lock
uv pip install --python .venv/bin/python --no-deps 'https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/archive/79c675f0670cc2f824bcbcdd98263704f40f1f7e.zip'
```

Place the OpenMOSS-Team/MOSS-Transcribe-Diarize checkpoint in `.runtime/moss-transcribe-diarize-10304d92`. The offline Transformers loader uses the model code bundled with the checkpoint.

## Validation

```sh
.venv/bin/python validate.py --stage import
.venv/bin/python validate.py --stage contract
```

The contract check runs inference on the two-speaker LibriSpeech smoke fixture included with SURE and requires a nonempty segment list. Set `SAMPLE_OUTPUT_PATH` to persist its output. The server protocol and timeout are in `config.yaml`.
