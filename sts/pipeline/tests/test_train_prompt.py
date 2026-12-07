"""S4 run 2: the training prompt (card + voice reference) is saved next to the
adapter, comes back bit for bit, and its fingerprint shows any change."""
import numpy as np

from haruseq.sequence import build_prefix
from harutrain.prompt import describe, load_prompt, prompt_sha, save_prompt

PAD, EOP = 60, 61


def _prefix(seed=0, n_card=7, n_ref=5):
    rng = np.random.default_rng(seed)
    return build_prefix(list(rng.integers(0, 50, n_card)), rng.standard_normal((n_ref, 8)), PAD, EOP)


def test_roundtrip_is_exact_and_private(tmp_path):
    p = _prefix()
    path = save_prompt(p, tmp_path / "best")
    assert path.name == "prompt.npz" and oct(path.stat().st_mode & 0o777) == "0o600"
    assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    got = load_prompt(tmp_path / "best")
    for f in ("tokens", "model_latents", "user_latents", "model_mask", "user_mask"):
        a, b = getattr(got, f), getattr(p, f)
        assert a.dtype == b.dtype and np.array_equal(a, b), f
    assert got.start == p.start == len(p)


def test_describe_counts_card_and_reference():
    assert describe(_prefix(n_card=7, n_ref=5)) == {"positions": 12, "card_tokens": 7, "ref_frames": 5}


def test_fingerprint_is_stable_and_sees_a_change():
    p, q = _prefix(), _prefix()
    assert prompt_sha(p) == prompt_sha(q) and len(prompt_sha(p)) == 16
    q.model_latents[3, 0] = np.nextafter(q.model_latents[3, 0], np.float32(9))
    assert prompt_sha(p) != prompt_sha(q)
    r = _prefix()
    r.tokens[0] += 1
    assert prompt_sha(p) != prompt_sha(r)
