"""EAR-1 MOSS structured-v2 JSONL inference server (SURE SA-ASR)."""
import json
import os
import sys
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    path = os.environ['MODEL_PATH']
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    return processor, model

def decode(state, path):
    import soundfile as sf
    import soxr
    import torch
    from moss_transcribe_diarize.inference_utils import build_transcription_messages
    from moss_decode import decode_checked
    processor, model = state
    audio, rate = sf.read(path, dtype='float32')
    duration = len(audio) / rate
    target = processor.feature_extractor.sampling_rate
    if rate != target:
        audio = soxr.resample(audio, rate, target)
    prompt = processor.apply_chat_template(build_transcription_messages(path), tokenize=False, add_generation_prompt=True)
    batch = processor(text=[prompt], audio=[audio], max_length=131072, return_tensors='pt').to('cuda')
    conf = deepcopy(model.generation_config)
    conf.do_sample = False
    conf.return_dict_in_generate = False
    conf.output_scores = False
    conf.use_cache = True
    conf.max_new_tokens = min(32768, min(131072, model.config.text_config.max_position_embeddings) - batch['input_ids'].shape[-1])
    with TemporaryDirectory() as d, torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        check, _, _ = decode_checked(model, processor.tokenizer, batch, conf, duration, 'structured-v2', Path(d)/'raw.txt')
    if not check.clean:
        raise ValueError(f'{check.status}: {check.reason}')
    return {'segments': check.rows}

if __name__ == '__main__':
    state = None
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            if state is None:
                state = load()
            result = decode(state, json.loads(line)['audio_path'])
        print(json.dumps(result, ensure_ascii=False), flush=True)
