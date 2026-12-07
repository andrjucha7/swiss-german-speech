"""C2: our prefix equals Haru's prompt.py, token for token and latent for latent.

Needs the real tokenizer and codec, so it runs on the pod only:
    HARU_MODEL_DIR=/workspace/models/Haru-4B python -m pytest pipeline/tests/test_prefix_haru.py
Locally (no torch, no haru, no weights) it is skipped. Synthetic audio only.
"""
import os

import numpy as np
import pytest

from haruseq.sequence import build_prefix, card_ids

MODEL_DIR = os.environ.get("HARU_MODEL_DIR")
pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="pod only: set HARU_MODEL_DIR")


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("torch")
    pytest.importorskip("haru")
    from haru import load_model
    return load_model(MODEL_DIR)


def synthetic_reference(seconds=10.3, sr=24000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    sig = sum(np.sin(2 * np.pi * 130 * k * t) / k for k in range(1, 6)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    return (0.2 * sig / np.abs(sig).max() + 0.003 * rng.standard_normal(len(t))).astype(np.float32)


@pytest.mark.parametrize("card_text", ["Du bist speaker_a. Du sprichst Hochdeutsch.", ""])
def test_prefix_matches_haru_prompt(model, card_text):
    import torch
    from haru.prompt import build_prompt

    ref = torch.from_numpy(synthetic_reference())
    want = build_prompt(model.config, model.codec, model.tokenizer, card_text, ref,
                        speak_first=False, generator=torch.Generator(model.codec.device).manual_seed(7))

    g = torch.Generator(model.codec.device).manual_seed(7)
    ref_lat = model.codec.sample(model.codec.encode(ref), g)[0].float().cpu().numpy()
    got = build_prefix(card_ids(model.tokenizer, card_text), ref_lat,
                       model.config.pad_token_id, model.config.eop_token_id)

    assert got.tokens.tolist() == want.tokens.cpu().tolist()
    assert np.array_equal(got.model_latents, want.model_latents.cpu().numpy())
    assert np.array_equal(got.user_latents, want.user_latents.cpu().numpy())
    assert got.model_mask.tolist() == want.model_mask.cpu().tolist()
    assert got.user_mask.tolist() == want.user_mask.cpu().tolist()
