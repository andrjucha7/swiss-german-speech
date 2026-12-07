"""S4b C2 on the real Haru-4B (pod only): the training term's one-step output equals
what ``DuplexSession`` samples, for the same noise and hidden state.

A short session runs on synthetic audio with the default ``DuplexConfig``; every
call of ``head.sample`` is recorded (hidden state, noise, guidance, output).
``harutrain.loss.live_sample`` on the recorded inputs must give the same latent,
bit for bit, and the live setting must be t=0, h=1, guidance 1.5, interval
embed 7.0. Run on the pod with ``HARU_MODEL_DIR`` set (``start_s4b.sh tests``).
"""
import pytest

from test_prefix_haru import MODEL_DIR, model, synthetic_reference  # noqa: F401

pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="pod only: set HARU_MODEL_DIR")
N = 12


def test_live_term_equals_the_duplex_session_sampler(model):  # noqa: F811
    import torch
    from haru.session import DuplexConfig, DuplexSession

    from harutrain.loss import LIVE_GUIDANCE, live_sample

    head = model.head
    assert DuplexConfig().guidance_scale == LIVE_GUIDANCE == 1.5
    assert head.config.num_steps == 1 and head.config.interval_embed == 7.0

    seen = []
    sample = head.sample

    def rec(hidden, noise, guidance=None, steps=None):
        out = sample(hidden, noise, guidance, steps)
        seen.append((hidden.detach().clone(), noise.detach().clone(), guidance, out.detach().clone()))
        return out

    head.sample = rec
    try:
        s = DuplexSession(model, "Du bist speaker_a.", synthetic_reference(), DuplexConfig(seed=5))
        s.start()
        user = synthetic_reference(seconds=N * 3200 / 24000 + 0.1, seed=1)
        for k in range(N):
            s.step(user[k * 3200:(k + 1) * 3200])
    finally:
        head.sample = sample
    assert len(seen) == N + 1
    with torch.no_grad():
        for hidden, noise, guidance, out in seen:
            assert guidance == 1.5
            assert torch.equal(live_sample(head, hidden, noise, LIVE_GUIDANCE), out)


def test_live_term_carries_gradients_into_the_hidden_state(model):  # noqa: F811
    import torch

    from harutrain.loss import live_sample

    model.requires_grad_(False)  # as harutrain.lora.attach leaves the head
    g = torch.Generator(device=model.device).manual_seed(0)
    hidden = torch.randn(3, model.head.config.hidden_size, device=model.device, generator=g)
    hidden = hidden.to(model.dtype).requires_grad_(True)
    noise = torch.randn(3, model.config.latent_dim, device=model.device, generator=g).to(model.dtype)
    live_sample(model.head, hidden, noise).float().pow(2).sum().backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.head.parameters())
