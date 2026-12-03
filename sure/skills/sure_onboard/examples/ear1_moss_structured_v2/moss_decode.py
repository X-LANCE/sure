"""Output checks and opt-in repetition constraints for EAR-1 MOSS inference."""
from dataclasses import asdict, dataclass
import re

import math


TIME = r"[0-9]+(?:\.[0-9]+)?"
SPAN = re.compile(rf"\[({TIME})\]\[(S[0-9]+)\]([^\[\]]*)\[({TIME})\]")
EXTRA_OPEN = re.compile(rf"\[{{2,}}(?=(?:S[0-9]+|{TIME})\])")
NUMERIC_TAG = re.compile(rf"(\[{TIME}\])\[([0-9]{{2}})\](?=[^\[\]0-9])")


def segment_issues(segments: list[dict], duration: float) -> list[dict]:
    issues = []
    for index, segment in enumerate(segments):
        start, end = segment["start"], segment["end"]
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            issues.append({"segment": index, "issue": "invalid_interval"})
        elif end > duration + 0.25:
            issues.append({"segment": index, "issue": "outside_audio_duration"})
    return issues


@dataclass
class DecodeCheck:
    status: str
    text: str
    rows: list
    reason: str = ""

    @property
    def clean(self):
        return self.status != "failed"


def classify(raw, duration, ended):
    from moss_transcribe_diarize import parse_transcript

    def inspect(text):
        rows = [asdict(row) for row in parse_transcript(text)]
        if not ended:
            return rows, "missing_eos"
        if not rows:
            return rows, "no_complete_segments"
        matches = list(SPAN.finditer(text))
        if len(matches) != len(rows) or SPAN.sub("", text).strip():
            return rows, "incomplete_format"
        for m, row in zip(matches, rows):
            if (float(m[1]), m[2], m[3].strip(), float(m[4])) != (
                row["start"], row["speaker"], row["text"].strip(), row["end"]
            ) or not row["text"].strip():
                return rows, "incomplete_format"
        if segment_issues(rows, duration):
            return rows, "invalid_segment_timestamps"
        return rows, ""

    rows, reason = inspect(raw)
    if not reason:
        return DecodeCheck("raw_pass", raw, rows)
    if ended and reason != "invalid_segment_timestamps":
        fixed = NUMERIC_TAG.sub(r"\1[S\2]", EXTRA_OPEN.sub("[", raw))
        if fixed != raw:
            recovered, error = inspect(fixed)
            if not error:
                return DecodeCheck("format_repaired", fixed, recovered)
    return DecodeCheck("failed", raw, rows, reason)


def constrain_repetition(config, tokenizer, policy):
    if policy == "off":
        return
    if policy != "ni8":
        raise ValueError(f"Unknown MOSS repetition guard: {policy}")
    unit = tokenizer.encode("你", add_special_tokens=False)
    if len(unit) != 1 or tokenizer.decode(unit * 8) != "你" * 8:
        raise ValueError("Tokenizer does not support the validated ni8 constraint")
    blocked = list(config.bad_words_ids or [])
    if unit * 8 not in blocked:
        blocked.append(unit * 8)
    config.bad_words_ids = blocked


def decode_checked(model, tokenizer, inputs, generation, duration, policy, raw_file):
    """Save each decoder output before parsing. Retry only an unsuccessful ni8 loop."""
    from copy import deepcopy

    prompt_len = inputs["input_ids"].shape[-1]
    eos = generation.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if policy not in ("off", "ni8", "retry-ni8", "structured-v1", "structured-v2"):
        raise ValueError(f"Unknown MOSS repetition policy: {policy}")
    attempts = []
    for guard in (("off", "ni8") if policy == "retry-ni8" else (policy,)):
        config = deepcopy(generation)
        options = {}
        grammar = None
        if guard in ("structured-v1", "structured-v2"):
            from moss_segment_grammar import SegmentGrammar
            grammar = SegmentGrammar(tokenizer, eos, phrase_guard=guard == "structured-v2")
            options["logits_processor"] = [grammar]
        else:
            constrain_repetition(config, tokenizer, guard)
        output = model.generate(
            **{key: inputs[key] for key in ("input_ids", "attention_mask", "input_features",
                                             "audio_feature_lengths", "audio_chunk_mapping")},
            generation_config=config, **options,
        )[0, prompt_len:]
        n = int(output.numel())
        ended = bool(n and int(output[-1]) in eos_ids)
        raw = tokenizer.decode(output, skip_special_tokens=True).strip()
        path = raw_file if not attempts else raw_file.with_suffix(".retry.txt")
        path.write_text(raw + "\n", encoding="utf-8")
        check = classify(raw, duration, ended)
        if grammar is not None and grammar.loop_detected:
            check = DecodeCheck("failed", raw, check.rows, "repeated_interval_loop")
        attempts.append(dict(status=check.status, reason=check.reason, ended_with_eos=ended,
                             generated_tokens=n, guard=guard, raw_file=path.name))
        if grammar is not None:
            attempts[-1]["constrained_steps"] = grammar.blocked_steps
            if guard == "structured-v2":
                attempts[-1]["loop_candidates_blocked"] = grammar.loop_blocks
        if len(attempts) == 1 or check.clean:
            selected, selected_index = check, len(attempts) - 1
        if check.clean or ended or n < config.max_new_tokens or "你" * 8 not in raw:
            break
    return selected, selected_index, attempts
