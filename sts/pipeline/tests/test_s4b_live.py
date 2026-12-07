"""S4b C2 and C3 on the tiny model: the live-setting audio term.

The new term is the live sampler's one-step error: ``head.sample`` (t = 0,
h = 1 / num_steps = 1, guidance 1.5, interval embed from the head config) on
the hidden state that predicts the frame, against the frame's scaled latent
mean. For the same noise and hidden state its output equals the sampler's.
Gradients go through the frozen head into the LoRA only. With the term off the
loss is S4's, bit for bit.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from haruseq.teacher import T_GRID  # noqa: E402
from harutrain.batch import loss_targets  # noqa: E402
from harutrain.lora import attach, checksums  # noqa: E402
from harutrain.loss import LIVE_GUIDANCE, live_error, live_sample, stage_a_loss  # noqa: E402
from tiny_haru import HIDDEN, LATENT, TinyHaru, synthetic_dialogue  # noqa: E402


def test_live_setting_is_the_duplex_session_default():
    assert LIVE_GUIDANCE == 1.5
    head = TinyHaru().head
    assert (head.config.num_steps, head.config.interval_embed) == (1, 7.0)


@pytest.mark.parametrize("steps", [1, 2])
def test_live_sample_equals_the_sampler_for_the_same_noise_and_hidden_state(steps):
    head = TinyHaru().head
    head.config.num_steps = steps
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(7, HIDDEN, generator=g)
    noise = torch.randn(7, LATENT, generator=g)
    want = head.sample(hidden, noise, LIVE_GUIDANCE)
    got = live_sample(head, hidden, noise, LIVE_GUIDANCE)
    assert torch.equal(got, want)
    assert not torch.equal(got, head.sample(hidden, noise, 1.0))  # guidance matters


def test_live_error_is_the_squared_error_of_the_sampler_output():
    model = TinyHaru()
    g = torch.Generator().manual_seed(1)
    hidden, noise = torch.randn(5, HIDDEN, generator=g), torch.randn(5, LATENT, generator=g)
    mean = torch.randn(5, LATENT, generator=g)
    x1 = model.scale_latents(mean)
    want = ((model.head.sample(hidden, noise, 1.5).float() - x1) ** 2).mean(-1)
    assert torch.allclose(live_error(model, hidden, x1, noise), want, atol=0, rtol=0)


def test_loss_live_term_uses_the_predictor_hidden_states_and_noise_after_the_h0_draws():
    model = TinyHaru()
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(4), checkpoint=False, live=True)
    # rebuild: the same hidden states and the noise drawn after the h=0 noises
    def t(x, dt=None):
        return torch.as_tensor(np.asarray(x), dtype=dt)[None]
    emb = model.embed(t(seq.tokens, torch.long), t(seq.model_latents, torch.float32),
                      t(seq.user_latents, torch.float32), t(seq.model_mask), t(seq.user_mask))
    pred, _ = loss_targets(seq)
    h = model.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[0][pred]
    g = torch.Generator().manual_seed(4)
    x1 = model.scale_latents(torch.as_tensor(mean)).float()
    for _ in T_GRID:
        torch.randn(x1.shape, generator=g)
    noise = torch.randn(x1.shape, generator=g).to(model.dtype)
    want = ((model.head.sample(h, noise, 1.5).float() - x1) ** 2).mean(-1)
    assert torch.allclose(out["live_frames"], want, atol=1e-6)
    assert out["live"].item() == pytest.approx(want.mean().item(), rel=1e-6)


def test_term_off_is_the_s4_loss_bit_for_bit():
    seq, mean = synthetic_dialogue()
    s4 = stage_a_loss(TinyHaru(), seq, mean, torch.Generator().manual_seed(2), checkpoint=False)
    off = stage_a_loss(TinyHaru(), seq, mean, torch.Generator().manual_seed(2), checkpoint=False,
                       live=True, live_weight=0.0)
    for k in ("loss", "text", "audio", "text_frames", "audio_frames"):
        assert torch.equal(s4[k], off[k]), k
    assert "live" not in s4 and "live" in off


def test_term_on_adds_the_live_error_to_the_loss():
    seq, mean = synthetic_dialogue()
    on = stage_a_loss(TinyHaru(), seq, mean, torch.Generator().manual_seed(2), checkpoint=False, live_weight=1.0)
    assert torch.allclose(on["loss"], on["text"] + on["audio"] + on["live"])
    assert on["live"] > 0


@pytest.mark.parametrize("ckpt", [False, True])
def test_gradients_of_the_live_term_reach_only_lora(ckpt):
    model = TinyHaru()
    before = checksums(model)
    attach(model, r=4, alpha=8)
    for n, p in model.named_parameters():  # B = 0 would block grads to A on the first step
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.1)
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=ckpt, live=True)
    out["live"].backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    assert all(g is None for n, g in grads.items() if "lora_" not in n)
    assert all(g is not None and g.abs().sum() > 0 for n, g in grads.items() if "lora_" in n)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    opt.step()
    assert checksums(model) == before


def test_live_term_reaches_only_conversation_predictors():
    model = TinyHaru()
    seq, mean = synthetic_dialogue()
    seen = {}

    def keep(_mod, _args, out):
        out.last_hidden_state.retain_grad()
        seen["h"] = out.last_hidden_state

    model.lm.register_forward_hook(keep)
    stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False, live=True)["live"].backward()
    g = seen["h"].grad[0].abs().sum(-1)
    s, n = seq.start, len(seq)
    assert torch.all(g[: s - 1] == 0) and g[n - 1] == 0 and torch.all(g[s - 1:n - 1] > 0)


def test_fresh_lora_gives_the_untrained_live_error_exactly():
    seq, mean = synthetic_dialogue()
    base = stage_a_loss(TinyHaru(), seq, mean, torch.Generator().manual_seed(0), checkpoint=False, live=True)
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    fresh = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False, live=True)
    for k in ("text_frames", "audio_frames", "live_frames"):
        assert torch.equal(base[k], fresh[k]), k


def test_checkpointed_live_term_matches():
    seq, mean = synthetic_dialogue()
    res = []
    for ckpt in (False, True):
        model = TinyHaru()
        out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(3), checkpoint=ckpt, chunk=5,
                           live_weight=1.0)
        out["loss"].backward()
        res.append((out["live"].item(), model.lm.layers[0].mlp.up_proj.weight.grad.clone()))
    assert res[0][0] == pytest.approx(res[1][0], rel=1e-6)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-6)
