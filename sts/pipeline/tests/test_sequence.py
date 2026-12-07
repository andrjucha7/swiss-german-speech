"""Prompt prefix and full training sequence, on synthetic latents (local).

The token-for-token / latent-for-latent comparison with Haru's own prompt.py
(C2) needs the real tokenizer and codec: see test_prefix_haru.py (pod only).
"""
import numpy as np

from haruseq.sequence import build_prefix, build_sequence, card_ids

PAD, EOP, D = 248076, 248071, 4


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        return FakeEncoding([ord(c) for c in text])


def test_card_is_a_chatml_system_turn_without_special_tokens():
    tok = FakeTokenizer()
    ids = card_ids(tok, "Du bist speaker_a.")
    assert tok.calls == [("<|im_start|>system\nDu bist speaker_a.<|im_end|>\n", False)]
    assert ids == [ord(c) for c in tok.calls[0][0]]
    assert card_ids(tok, "") == []


def test_prefix_is_card_then_reference_ending_in_eop():
    ref = np.arange(3 * D, dtype=np.float32).reshape(3, D)
    p = build_prefix([5, 6], ref, PAD, EOP)
    assert p.tokens.tolist() == [5, 6, PAD, PAD, EOP]
    assert (p.model_latents[:2] == 0).all() and (p.model_latents[2:] == ref).all()
    assert (p.user_latents == 0).all()
    assert p.model_mask.tolist() == [False, False, True, True, True]
    assert not p.user_mask.any()


def test_empty_prefix_is_one_pad_like_haru():
    p = build_prefix([], np.zeros((0, D), np.float32), PAD, EOP)
    assert p.tokens.tolist() == [PAD] and p.user_mask.tolist() == [True]


def test_sequence_appends_the_conversation_with_both_channels_on():
    p = build_prefix([5], np.ones((2, D), np.float32), PAD, EOP)
    text = np.array([PAD, EOP, 9], np.int64)
    m = np.full((3, D), 2.0, np.float32)
    u = np.full((3, D), 3.0, np.float32)
    s = build_sequence(p, text, m, u)
    assert s.start == 3 and len(s) == 6
    assert s.tokens.tolist() == [5, PAD, EOP, PAD, EOP, 9]
    assert (s.model_latents[3:] == 2).all() and (s.user_latents[3:] == 3).all()
    assert s.model_mask.tolist() == [False, True, True, True, True, True]
    assert s.user_mask.tolist() == [False, False, False, True, True, True]
