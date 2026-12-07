"""Teacher-forced loss numbers (C5) and the winner rule (C6, C7). Numbers only."""
from __future__ import annotations

import numpy as np

from .grid import EOP_KIND, PAD_KIND, WORD_KIND


def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def eop_within(kind, pred, k: int) -> float:
    """Share of EOP-target frames with a predicted EOP within +-k frames.

    A prediction counts only on a non-word target frame: on a word frame
    eop > pad means "speak", not "end of pause". So a late EOP that falls on
    the first word frame cannot be seen here.
    """
    kind = np.asarray(kind)
    pred = np.asarray(pred, bool) & (kind != WORD_KIND)
    t = np.flatnonzero(kind == EOP_KIND)
    if not len(t):
        return float("nan")
    c = np.concatenate([[0], np.cumsum(pred)])
    lo, hi = np.clip(t - k, 0, len(pred)), np.clip(t + k + 1, 0, len(pred))
    return float(np.mean(c[hi] - c[lo] > 0))


def frame_metrics(logp_target, kind, pad_logit, eop_logit, argmax_ok, audio_mse) -> dict:
    """Per-frame arrays over the scored frames -> one dict of numbers.

    logp_target: log-probability of the target text token; kind: PAD/EOP/WORD
    of the target; pad_logit/eop_logit: the two fp32 logits (speak-or-silent
    decision); argmax_ok: full-vocabulary argmax equals the target; audio_mse:
    flow-matching loss of the next model latent.
    """
    lp, kind = np.asarray(logp_target, float), np.asarray(kind)
    pad, eop = np.asarray(pad_logit, float), np.asarray(eop_logit, float)
    ok = np.asarray(argmax_ok, bool)
    w, p, e = kind == WORD_KIND, kind == PAD_KIND, kind == EOP_KIND
    return {
        "text_ce_all": -_mean(lp),
        "text_ce_word": -_mean(lp[w]),
        "pad_acc": _mean(pad[p] > eop[p]),
        "eop_acc": _mean(eop[e] > pad[e]),
        "eop_acc_pm1": eop_within(kind, eop > pad, 1),
        "eop_acc_pm2": eop_within(kind, eop > pad, 2),
        "pad_top1": _mean(ok[p]),
        "eop_top1": _mean(ok[e]),
        "word_top1": _mean(ok[w]),
        "audio_loss": _mean(np.asarray(audio_mse, float)),
        "frames": int(len(lp)),
        "word_frames": int(w.sum()),
        "eop_frames": int(e.sum()),
    }


def aggregate_seeds(per_seed: list[dict]) -> dict:
    """Metrics of several noise seeds -> means; audio loss also per seed and its std."""
    out = {}
    for k, v in per_seed[0].items():
        out[k] = v if isinstance(v, int) else float(np.mean([m[k] for m in per_seed]))
    out["audio_loss_seeds"] = [float(m["audio_loss"]) for m in per_seed]
    out["audio_loss_std"] = float(np.std(out["audio_loss_seeds"], ddof=1)) if len(per_seed) > 1 else 0.0
    return out


def pick_winner(results: dict, controls, fallback: str) -> dict:
    """Option D (founder 2026-11-30). results[variant][direction] -> metrics with
    ``audio_loss_seeds`` (same seeds for every variant, so differences are paired).

    C6: every control has a higher mean audio loss than every real variant, per
    direction. C7: lowest audio loss averaged over directions wins if it beats the
    runner-up in every seed of every direction; otherwise ``fallback``.
    """
    real = [v for v in results if v not in controls]
    dirs = sorted(results[real[0]])
    n_seeds = {len(results[v][d]["audio_loss_seeds"]) for v in results for d in dirs}
    assert len(n_seeds) == 1, "paired seeds: every variant needs the same seeds"
    m = {v: {d: float(np.mean(results[v][d]["audio_loss_seeds"])) for d in dirs} for v in results}
    controls_ok = all(m[c][d] > m[v][d] for c in controls for v in real for d in dirs)
    mean = {v: float(np.mean([m[v][d] for d in dirs])) for v in results}
    ranked = sorted(real, key=lambda v: mean[v])
    best = ranked[0]
    paired = {v: {d: [float(x - y) for x, y in zip(results[v][d]["audio_loss_seeds"],
                                                    results[best][d]["audio_loss_seeds"])]
                  for d in dirs} for v in results}
    out = {"controls_ok": controls_ok, "mean_audio_loss": mean, "ranked": ranked,
           "best": best, "runner_up": ranked[1] if len(ranked) > 1 else None,
           "paired": paired, "winner": None, "rule": None}
    if not controls_ok:
        return out
    clear = out["runner_up"] is None or all(x > 0 for d in dirs for x in paired[out["runner_up"]][d])
    out["winner"], out["rule"] = (best, "audio loss") if clear else (fallback, "tie, Haru convention")
    return out
