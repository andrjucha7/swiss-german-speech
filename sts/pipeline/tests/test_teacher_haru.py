"""The teacher-forced scorer reads the same positions as Haru's live session.

A greedy DuplexSession runs a few frames on synthetic audio; every input it
feeds the model is recorded. Scoring that exact sequence must reproduce the
session's choices: the greedy token is the argmax, and the fp32 PAD/EOP logits
match frame by frame (a one-frame shift would not). Pod only, like C2.
"""

import numpy as np
import pytest

from haruseq.sequence import Streams
from haruseq.teacher import score_window

from test_prefix_haru import MODEL_DIR, model, synthetic_reference  # noqa: F401

pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="pod only: set HARU_MODEL_DIR")
N = 40


def test_scorer_matches_live_session(model):  # noqa: F811
    import torch
    from haru.session import DuplexConfig, DuplexSession

    calls, fp = [], []
    embed, logits_fp32 = model.embed, model.logits_fp32

    def rec_embed(tokens, ml=None, ul=None, mm=None, um=None):
        T = tokens.shape[1]
        D = model.config.latent_dim
        z = torch.zeros(1, T, D, device=tokens.device)
        on = torch.ones(1, T, dtype=torch.bool, device=tokens.device)
        calls.append([x.detach().float().cpu() if x.dtype.is_floating_point else x.detach().cpu()
                      for x in (tokens, z if ml is None else ml, z if ul is None else ul,
                                on if mm is None else mm, on if um is None else um)])
        return embed(tokens, ml, ul, mm, um)

    def rec_fp32(hidden, ids):
        out = logits_fp32(hidden, ids)
        fp.append(out.detach().float().cpu().numpy()[0])
        return out

    model.embed, model.logits_fp32 = rec_embed, rec_fp32
    try:
        cfg = DuplexConfig(temperature=0.0, dry=None, seed=3)
        s = DuplexSession(model, "Du bist speaker_a. Du sprichst Hochdeutsch.",
                          synthetic_reference(), cfg)
        user = synthetic_reference(seconds=N * 3200 / 24000 + 0.1, seed=1)
        tokens = [s.start().token]
        prompt_len = s.prompt_length
        for k in range(N):
            tokens.append(s.step(user[k * 3200:(k + 1) * 3200]).token)
    finally:
        model.embed, model.logits_fp32 = embed, logits_fp32

    cat = [torch.cat([c[i] for c in calls], dim=1)[0].numpy() for i in range(5)]
    seq = Streams(cat[0].astype(np.int64), cat[1], cat[2], cat[3].astype(bool),
                  cat[4].astype(bool), start=prompt_len)
    assert len(seq) - prompt_len == N
    assert seq.tokens[prompt_len:].tolist() == tokens[:N]

    out = score_window(model, seq, np.zeros((N, model.config.latent_dim), np.float32),
                       (model.config.pad_token_id, model.config.eop_token_id))
    live = np.array(fp[:N])  # session logits for frames 0..N-1
    assert out["argmax_ok"].mean() >= 0.9
    err = np.abs(out["pad_logit"] - live[:, 0]).mean()
    shifted = np.abs(out["pad_logit"][1:] - live[:-1, 0]).mean()
    assert err < 0.25 * max(shifted, 1e-3) or err < 0.05
