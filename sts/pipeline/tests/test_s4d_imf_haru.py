"""S4d C1 on the real Haru-4B head (pod only, ``start_s4d.sh tests``): the per-sample head
call is ``MeanFlowHead.velocity`` bit for bit; the loss path's one jump is what
``DuplexSession`` samples; with r = t the iMF term is the S4 h=0 loss; the JVP is finite
and matches a finite difference; gradients reach the hidden state, not the head."""
import pytest

from test_prefix_haru import MODEL_DIR, model, synthetic_reference  # noqa: F401

pytestmark = pytest.mark.skipif(not MODEL_DIR, reason="pod only: set HARU_MODEL_DIR")
B = 16


def _inputs(model, seed=0):  # noqa: F811
    import torch

    g = torch.Generator(device=model.device).manual_seed(seed)
    hidden = torch.randn(B, model.head.config.hidden_size, device=model.device, generator=g).to(model.dtype)
    x1 = torch.randn(B, model.head.config.latent_dim, device=model.device, generator=g)
    noise = torch.randn(B, model.head.config.latent_dim, device=model.device, generator=g)
    return hidden, x1, noise


@pytest.mark.parametrize("t,h", [(0.0, 1.0), (0.3, 0.0), (0.7, 0.2)])
def test_per_sample_velocity_is_the_real_heads(model, t, h):  # noqa: F811
    import torch

    from harutrain.imf import head_velocity

    head = model.head
    hidden, _, z = _inputs(model)
    with torch.no_grad():
        cond = head.cond_proj(hidden)
        g = torch.full((B,), 1.5, device=model.device)
        want = head.velocity(z.to(model.dtype), cond, t, h, g)
        got = head_velocity(head, z.to(model.dtype), cond, torch.full((B,), t, device=model.device),
                            torch.full((B,), h, device=model.device), g)
    assert torch.equal(got, want)


def test_one_jump_is_what_the_duplex_session_samples(model):  # noqa: F811
    import torch
    from haru.session import DuplexConfig, DuplexSession

    from harutrain.imf import one_jump

    head = model.head
    seen, sample = [], head.sample

    def rec(hidden, noise, guidance=None, steps=None):
        out = sample(hidden, noise, guidance, steps)
        seen.append((hidden.detach().clone(), noise.detach().clone(), guidance, out.detach().clone()))
        return out

    head.sample = rec
    try:
        s = DuplexSession(model, "Du bist speaker_a.", synthetic_reference(), DuplexConfig(seed=5))
        s.start()
        user = synthetic_reference(seconds=6 * 3200 / 24000 + 0.1, seed=1)
        for k in range(6):
            s.step(user[k * 3200:(k + 1) * 3200])
    finally:
        head.sample = sample
    assert len(seen) == 7
    with torch.no_grad():
        for hidden, noise, guidance, out in seen:
            g = torch.full((noise.shape[0],), float(guidance), device=noise.device)
            assert torch.equal(one_jump(head, head.cond_proj(hidden.to(noise.dtype)), noise, g), out)


def test_r_equals_t_is_the_s4_loss_on_the_real_head(model):  # noqa: F811
    import torch

    from harutrain.imf import imf_frames

    head = model.head
    hidden, x1, x0 = _inputs(model, 1)
    g = torch.ones(B, device=model.device)
    with torch.no_grad():
        cond = head.cond_proj(hidden)
        for tt in (0.1, 0.5, 0.9):
            z = (1 - tt) * x0 + tt * x1
            fm = ((head.velocity(z.to(model.dtype), cond, tt, 0.0, g).float() - (x1 - x0)) ** 2).mean(-1)
            t = torch.full((B,), 1.0 - tt, device=model.device)
            got = imf_frames(head, cond, x1, x0, t, t.clone(), g)["raw"]
            assert torch.allclose(got, fm, rtol=2e-2, atol=1e-3)  # bf16: z is rounded differently


def test_jvp_finite_and_matches_finite_differences(model):  # noqa: F811
    import torch

    from harutrain.imf import compound_v, paper_u

    head = model.head
    hidden, x1, noise = _inputs(model, 2)
    g = torch.ones(B, device=model.device)
    t = torch.linspace(0.4, 0.9, B, device=model.device)
    r = t - 0.3
    with torch.no_grad():
        cond = head.cond_proj(hidden)
        z = ((1 - t[:, None]) * x1 + t[:, None] * noise).to(model.dtype)
        V, du = compound_v(head, cond, z, t, r, g)
        u = paper_u(head, cond, g)
        v = u(z, t, t)
        eps = 2e-2
        fd = (u((z + eps * v).to(model.dtype), t + eps, r).float()
              - u((z - eps * v).to(model.dtype), t - eps, r).float()) / (2 * eps)
    assert torch.isfinite(V).all() and torch.isfinite(du).all()
    cos = torch.nn.functional.cosine_similarity(du.float().flatten(), fd.flatten(), dim=0)
    assert cos > 0.9, float(cos)


def test_imf_gradients_reach_the_hidden_state_not_the_head(model):  # noqa: F811
    import torch

    from harutrain.imf import imf_frames, sample_times

    model.requires_grad_(False)  # as harutrain.lora.attach leaves the head
    hidden, x1, noise = _inputs(model, 3)
    hidden = hidden.requires_grad_(True)
    t, r = sample_times(B, torch.Generator(device=model.device).manual_seed(0), model.device)
    out = imf_frames(model.head, model.head.cond_proj(hidden), x1, noise, t, r, torch.ones(B, device=model.device))
    out["adaptive"].mean().backward()
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.head.parameters())
