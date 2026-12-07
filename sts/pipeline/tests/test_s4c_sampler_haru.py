"""S4c P1 on the real Haru-4B (pod only): inside ``DuplexSession`` the forced sampler
setting is what the head runs (guidance 1.0 with 1 step; guidance 1.5 with 4 steps),
and the live setting stays the session's own. Run with ``HARU_MODEL_DIR`` set
(``start_s4c.sh tests``)."""
import pytest

from test_prefix_haru import MODEL_DIR, model, synthetic_reference  # noqa: F401

pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="pod only: set HARU_MODEL_DIR")
N = 6


@pytest.mark.parametrize("name", ["live", "g10", "s4"])
def test_session_samples_at_the_forced_setting(model, name):  # noqa: F811
    import torch
    from haru.session import DuplexConfig, DuplexSession

    from harutrain.loss import live_sample
    from harutrain.sampler import SAMPLERS, force_sampler

    head = model.head
    want_g, want_s = SAMPLERS[name]
    seen = []
    sample = head.sample

    def rec(hidden, noise, guidance=None, steps=None):  # noqa: F811 (names as the session passes them)
        out = sample(hidden, noise, guidance, steps)
        seen.append((hidden.detach().clone(), noise.detach().clone(), guidance, steps, out.detach().clone()))
        return out

    head.sample = rec
    restore = force_sampler(head, want_g, want_s) if name != "live" else None
    try:
        s = DuplexSession(model, "Du bist speaker_a.", synthetic_reference(), DuplexConfig(seed=5))
        s.start()
        user = synthetic_reference(seconds=N * 3200 / 24000 + 0.1, seed=1)
        for k in range(N):
            s.step(user[k * 3200:(k + 1) * 3200])
    finally:
        if restore:
            restore()
        del head.sample
    assert "sample" not in vars(head) and len(seen) == N + 1
    with torch.no_grad():
        for hidden, noise, g, st, out in seen:
            if name != "live":
                assert (g, st) == (want_g, want_s)
            assert torch.equal(live_sample(head, hidden, noise, want_g, want_s), out)
