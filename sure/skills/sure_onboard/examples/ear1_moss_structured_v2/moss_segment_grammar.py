from collections import deque
from functools import lru_cache
import re
from transformers import LogitsProcessor
import torch

@lru_cache(maxsize=65536)
def advance(state, piece):
    if not piece:
        return -1
    for ch in piece:
        digit = '0' <= ch <= '9'
        if state in (0, 14):
            state = 1 if ch == '[' else -1
        elif state in (1, 10):
            state = state + 1 if digit else -1
        elif state in (2, 11):
            state = state if digit else state + 1 if ch == '.' else (5 if state == 2 else 14) if ch == ']' else -1
        elif state in (3, 12):
            state = state + 1 if digit else -1
        elif state in (4, 13):
            state = state if digit else (5 if state == 4 else 14) if ch == ']' else -1
        elif state == 5:
            state = 6 if ch == '[' else -1
        elif state == 6:
            state = 7 if ch == 'S' else -1
        elif state == 7:
            state = 8 if digit else -1
        elif state == 8:
            state = 8 if digit else 9 if ch == ']' else -1
        elif state == 9:
            state = -1 if ch in '[]' else 9 if ch.isspace() else 15
        elif state == 15:
            state = 10 if ch == '[' else -1 if ch == ']' else 15
        if state == -1:
            return -1
    return state

# Match local runs within a field. Brackets separate text, speaker and time fields.
SHORT_LOOP = re.compile(r"([0-9])\1{7}|([^\[\]\r\n]{2,16}?)\2{4}")

class SegmentGrammar(LogitsProcessor):
    """Mask tokens that cannot extend the transcript grammar. Single greedy stream."""
    def __init__(self, tokenizer, eos, phrase_guard=False):
        self.phrase_guard = phrase_guard
        self.tail_limit = 80 if phrase_guard else 7
        self.loop_blocks = 0
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer)
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        self.special = set(tokenizer.all_special_ids) | self.eos
        self.state = 0
        self.last_length = None
        self.pieces = {}
        self.recent_ids = deque(maxlen=256 if phrase_guard else 40)
        self.text_tail = ""
        self.time_digits = ""
        self.start = None
        self.intervals = deque(maxlen=12)
        self.loop_detected = False
        self.blocked_steps = 0

    def transition(self, state, idx):
        if idx in self.special:
            return 14 if idx in self.eos and state == 14 else -1
        if idx >= self.vocab_size:
            return -1
        if idx not in self.pieces:
            self.pieces[idx] = self.tokenizer.decode([idx], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return advance(state, self.pieces[idx])


    def repeats_character(self, idx):
        if idx in self.eos:
            return False
        piece = self.pieces[idx]
        if "�" in piece:
            # Byte-level tokens may complete a character begun in a previous token.
            tail = self.tokenizer.decode([*self.recent_ids, idx], clean_up_tokenization_spaces=False)
            if self.phrase_guard:
                tail = tail[-(self.tail_limit + len(piece) + 4):]
        else:
            tail = self.text_tail + piece
        if self.phrase_guard and SHORT_LOOP.search(tail):
            self.loop_blocks += 1
            return True
        return HAN_RUN.search(tail) is not None

    def accept(self, idx):
        piece = self.pieces[idx]
        self.recent_ids.append(idx)
        if "�" in piece:
            self.text_tail = self.tokenizer.decode(list(self.recent_ids), clean_up_tokenization_spaces=False)[-self.tail_limit:]
        else:
            self.text_tail = (self.text_tail + piece)[-self.tail_limit:]
        for char in piece:
            old = self.state
            self.state = advance(old, char)
            if old in (0, 14, 15) and char == "[":
                self.time_digits = ""
            elif old in (1, 2, 3, 4, 10, 11, 12, 13):
                if char != "]":
                    self.time_digits += char
                elif self.state == 5:
                    self.start = float(self.time_digits)
                elif self.state == 14:
                    interval = (self.start, float(self.time_digits))
                    self.intervals.append(interval)
                    if self.intervals.count(interval) >= 8:
                        self.loop_detected = True

    def allowed(self, idx):
        return self.transition(self.state, idx) >= 0 and not self.repeats_character(idx)

    def __call__(self, ids, scores):
        if ids.size(0) != 1:
            raise ValueError("Segment grammar requires one greedy stream")
        if self.last_length is not None:
            if ids.size(1) != self.last_length + 1:
                raise ValueError("Non-sequential segment grammar input")
            self.accept(int(ids[0, -1]))
        self.last_length = ids.size(1)
        if self.loop_detected:
            out = torch.full_like(scores, -float("inf"))
            out[0, min(self.eos)] = 0
            return out
        if self.allowed(int(scores[0].argmax())):
            return scores
        self.blocked_steps += 1
        for width in (64, scores.size(-1)):
            values, indices = scores[0].topk(min(width, scores.size(-1)))
            for idx, value in zip(indices.tolist(), values.tolist()):
                if value == -float("inf"):
                    break
                if self.allowed(idx):
                    out = torch.full_like(scores, -float("inf"))
                    out[0, idx] = value
                    return out
        raise ValueError("No legal transcript continuation")

# Block the eighth consecutive identical Han character, including byte-split tokens.
HAN_RUN = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af])\1{7}")
