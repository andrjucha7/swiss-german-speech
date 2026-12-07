"""S4d C1: the iMF boundary-v audio loss through the frozen head is Haru's (tiny model,
synthetic tensors; the real head is checked on the pod by ``test_s4d_imf_haru.py``).

- the per-sample head call equals ``MeanFlowHead.velocity`` (time, ``h``, interval embed);
- with r = t the iMF term is the S4 ``h=0`` flow-matching loss, value and gradient;
- the JVP matches a finite-difference check;
- the loss path's one jump (paper t = 1, r = 0) is the live sampler's output;
- the time sampler: logit-normal(-0.4, 1), t >= r, half the samples r = t;
- through ``stage_a_loss``: loss = text + audio (1:1), gradients reach only LoRA.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from harutrain.imf import IMF, compound_v, head_velocity, imf_frames, one_jump, sample_times  # noqa: E402
from harutrain.loss import stage_a_loss  # noqa: E402
from haruseq.teacher import T_GRID  # noqa: E402
from tiny_haru import HIDDEN, LATENT, TinyHaruMF, synthetic_dialogue, tiny_meanflow_head  # noqa: E402

B = 7


def _inputs(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(B, HIDDEN, generator=g, dtype=dtype)
    x1 = torch.randn(B, LATENT, generator=g, dtype=dtype)
    noise = torch.randn(B, LATENT, generator=g, dtype=dtype)
    return hidden, x1, noise


def test_settings_are_haru_selfs():
    assert IMF == {"p_mean": -0.4, "p_std": 1.0, "fm_proportion": 0.5, "norm_power": 1.0, "norm_eps": 0.01,
                   "guidance": 1.0}


@pytest.mark.parametrize("t,h", [(0.0, 1.0), (0.3, 0.0), (0.25, 0.5), (0.9, 0.1)])
def test_per_sample_velocity_is_the_heads(t, h):
    head = tiny_meanflow_head()
    hidden, _, z = _inputs()
    cond = head.cond_proj(hidden)
    g = torch.full((B,), 1.5)
    want = head.velocity(z, cond, t, h, g)
    got = head_velocity(head, z, cond, torch.full((B,), t), torch.full((B,), h), g)
    assert torch.equal(got, want)


def test_per_sample_velocity_mixes_times_per_row():
    head = tiny_meanflow_head()
    hidden, _, z = _inputs()
    cond = head.cond_proj(hidden)
    g = torch.ones(B)
    t = torch.linspace(0.05, 0.95, B)
    h = torch.linspace(0.0, 0.05, B)
    got = head_velocity(head, z, cond, t, h, g)
    for i in range(B):
        row = head.velocity(z[i:i + 1], cond[i:i + 1], float(t[i]), float(h[i]), g[i:i + 1])
        assert torch.allclose(got[i:i + 1], row, atol=1e-6)


@pytest.mark.parametrize("tt", T_GRID)
def test_r_equals_t_is_the_s4_h0_loss(tt):
    """S4 (``loss.stage_a_loss`` fm): z = (1 - tt) x0 + tt x1, target x1 - x0, h = 0, guidance 1.
    iMF in paper time: data at 0, noise at 1, so paper t = 1 - tt."""
    head = tiny_meanflow_head()
    hidden, x1, x0 = _inputs()
    hidden.requires_grad_(True)
    g = torch.ones(B)

    cond = head.cond_proj(hidden)
    z = (1 - tt) * x0 + tt * x1
    fm = ((head.velocity(z, cond, tt, 0.0, g) - (x1 - x0)) ** 2).mean(-1)
    (gf,) = torch.autograd.grad(fm.sum(), hidden)

    t = torch.full((B,), 1.0 - tt)
    out = imf_frames(head, head.cond_proj(hidden), x1, x0, t, t.clone(), g)
    assert torch.allclose(out["raw"], fm, atol=1e-6)
    (gi,) = torch.autograd.grad(out["raw"].sum(), hidden)
    assert torch.allclose(gi, gf, atol=1e-6)


def test_jvp_matches_finite_differences():
    """d/dt u_paper(z_t, t, r) along the predicted velocity: tangent (v, 1, 0). The head casts
    to float32 inside (rms_norm, scalar features), so the step is 1e-3, not 1e-6."""
    head = tiny_meanflow_head().double()
    hidden, x1, noise = _inputs(dtype=torch.float64)
    cond = head.cond_proj(hidden)
    g = torch.ones(B, dtype=torch.float64)
    t = torch.linspace(0.3, 0.9, B, dtype=torch.float64)
    r = t - torch.linspace(0.05, 0.25, B, dtype=torch.float64)
    z = (1 - t[:, None]) * x1 + t[:, None] * noise

    def u(value, end, start):
        return -head_velocity(head, value, cond, 1 - end, end - start, g)

    v = u(z, t, t).detach()
    _, du_dt = compound_v(head, cond, z, t, r, g)
    eps = 1e-3
    fd = (u(z + eps * v, t + eps, r) - u(z - eps * v, t - eps, r)) / (2 * eps)
    assert torch.allclose(du_dt, fd, rtol=1e-3, atol=1e-3)
    wrong = (u(z + eps * v, t - eps, r) - u(z - eps * v, t + eps, r)) / (2 * eps)  # time reversed
    assert not torch.allclose(du_dt, wrong, rtol=1e-3, atol=1e-3)
    assert du_dt.abs().max() > 1e-3  # not trivially zero


def test_compound_v_detaches_the_jvp():
    """V = u(z, t, r) + (t - r) sg(du/dt): the gradient is the one of u alone."""
    head = tiny_meanflow_head()
    hidden, x1, noise = _inputs()
    hidden.requires_grad_(True)
    g = torch.ones(B)
    t = torch.full((B,), 0.8)
    r = torch.full((B,), 0.2)
    z = (1 - t[:, None]) * x1 + t[:, None] * noise
    cond = head.cond_proj(hidden)
    V, du_dt = compound_v(head, cond, z, t, r, g)
    (gv,) = torch.autograd.grad(V.sum(), hidden)
    u = -head_velocity(head, z, head.cond_proj(hidden), 1 - t, t - r, g)
    (gu,) = torch.autograd.grad(u.sum(), hidden)
    assert torch.allclose(gv, gu, atol=1e-6)
    assert torch.allclose(V, u + 0.6 * du_dt, atol=1e-6)


@pytest.mark.parametrize("guidance", [1.0, 1.5])
def test_one_jump_of_the_loss_path_is_the_live_sampler(guidance):
    head = tiny_meanflow_head()
    hidden, _, noise = _inputs()
    want = head.sample(hidden, noise, guidance, 1)
    got = one_jump(head, head.cond_proj(hidden), noise, torch.full((B,), guidance))
    assert torch.equal(got, want)


def test_times_logit_normal_t_above_r_half_anchors():
    g = torch.Generator().manual_seed(0)
    n = 200_000
    t, r = sample_times(n, g)
    assert torch.all(t >= r) and torch.all((t > 0) & (t < 1)) and torch.all(r > 0)
    anchor = t == r
    assert abs(anchor.float().mean().item() - 0.5) < 0.01
    # the max of two logit-normal(-0.4, 1) draws; its logit mean is -0.4 + 1/sqrt(pi)
    logit = torch.log(t / (1 - t))
    assert abs(logit.mean().item() - (-0.4 + 1 / np.sqrt(np.pi))) < 0.02
    # Haru's clock: start 1 - t, interval t - r, never past the data end
    assert torch.all(1 - t + (t - r) <= 1 + 1e-6)


def test_adaptive_weight_power_1_eps_001():
    head = tiny_meanflow_head()
    hidden, x1, noise = _inputs()
    g = torch.ones(B)
    t, r = torch.full((B,), 0.7), torch.full((B,), 0.4)
    out = imf_frames(head, head.cond_proj(hidden), x1, noise, t, r, g)
    per = out["sq_sum"].detach()
    assert torch.allclose(out["adaptive"], out["sq_sum"] / (per + 0.01))
    assert torch.allclose(out["raw"], out["sq_sum"] / LATENT)


def _lora_model():
    pytest.importorskip("peft")
    from harutrain.lora import attach

    model = TinyHaruMF()
    attach(model, r=4, alpha=8)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.add_(0.01)
    return model


def test_stage_a_imf_weights_text_and_audio_one_to_one():
    model = _lora_model()
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False, audio_loss="imf")
    assert torch.allclose(out["loss"], out["text"] + out["audio"])
    assert torch.allclose(out["audio"], out["audio_frames"].mean())     # value: the raw MSE
    assert out["audio_frames"].shape[0] == len(seq) - seq.start
    assert "fm" in out and not out["fm"].requires_grad                   # h=0 loss logged, not trained


def test_stage_a_imf_gradients_reach_only_lora():
    model = _lora_model()
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False, audio_loss="imf")
    out["audio"].backward()
    got = {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert got and all("lora_" in n for n in got)
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)


def test_stage_a_imf_gradient_is_the_adaptive_one():
    """value = raw MSE, gradient = d(mean adaptive)/d(theta) (haru_self)."""
    model = _lora_model()
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False, audio_loss="imf")
    params = [p for p in model.parameters() if p.requires_grad]
    ga = torch.autograd.grad(out["audio"], params, retain_graph=True)
    gb = torch.autograd.grad(out["imf_adaptive"], params)
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(ga, gb))


def test_stage_a_fm_default_unchanged_by_the_imf_option():
    """The S4 loss (default) gives the same numbers whether or not iMF is also computed."""
    model = TinyHaruMF()
    seq, mean = synthetic_dialogue()
    a = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(3), checkpoint=False, live=True)
    b = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(3), checkpoint=False, live=True, imf=True)
    for k in ("loss", "text", "audio", "live"):
        assert torch.equal(a[k], b[k])
    assert "imf" in b and "imf" not in a and torch.equal(b["loss"], b["text"] + b["audio"])


def test_checkpointed_imf_matches():
    seq, mean = synthetic_dialogue()
    res = []
    for ckpt in (False, True):
        model = _lora_model()
        out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(1), checkpoint=ckpt, chunk=5,
                           audio_loss="imf")
        out["loss"].backward()
        g = next(p.grad for n, p in model.named_parameters() if "lora_A" in n and p.grad is not None)
        res.append((out["loss"].item(), g.clone()))
    assert res[0][0] == pytest.approx(res[1][0], rel=1e-6)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-6)
