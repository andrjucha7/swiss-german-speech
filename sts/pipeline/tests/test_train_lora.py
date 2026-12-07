"""C1 (structure) and C2: LoRA on the backbone projections only; all else frozen
and bit-identical after training; a fresh adapter changes nothing. Tiny model."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from harutrain.lora import (attach, checksums, load_adapter, save_adapter,  # noqa: E402
                            target_modules, trainable)
from harutrain.loss import stage_a_loss  # noqa: E402
from tiny_haru import TinyHaru, synthetic_dialogue  # noqa: E402


def test_targets_are_attention_mlp_and_deltanet_projections():
    names = target_modules(TinyHaru().lm)
    leaves = {n.rsplit(".", 1)[1] for n in names}
    assert leaves == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                      "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"}
    assert all(n.startswith("layers.") for n in names)
    assert not any("conv1d" in n or "embed" in n for n in names)


def test_only_lora_is_trainable():
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    tr = trainable(model)
    assert tr and all("lora_" in n for n, _ in tr)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == sum(k for _, k in tr)
    for part in (model.head, model.model_audio_proj, model.user_audio_proj, model.codec, model.lm.embed_tokens):
        assert not any(p.requires_grad for p in part.parameters())


def _loss(model, seed=0):
    seq, mean = synthetic_dialogue()
    return stage_a_loss(model, seq, mean, torch.Generator().manual_seed(seed), checkpoint=False)


def test_fresh_adapter_gives_the_base_losses_exactly():
    base = _loss(TinyHaru())
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    fresh = _loss(model)
    assert torch.equal(base["text_frames"], fresh["text_frames"])
    assert torch.equal(base["audio_frames"], fresh["audio_frames"])


def _train(model, steps=5):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for i in range(steps):
        opt.zero_grad()
        _loss(model, i)["loss"].backward()
        opt.step()


def test_frozen_parts_are_bit_identical_after_training():
    model = TinyHaru()
    before = checksums(model)
    attach(model, r=4, alpha=8)
    assert checksums(model) == before  # names of wrapped weights are normalised
    l0 = _loss(model)["loss"].item()
    _train(model)
    assert _loss(model)["loss"].item() < l0
    assert checksums(model) == before
    assert any(k.startswith("head.") for k in before) and any(k.startswith("codec.") for k in before)
    assert "lm.embed_tokens.weight" in before and "latent_scale" in before


def test_checksums_see_a_one_bit_change():
    model = TinyHaru()
    before = checksums(model)
    with torch.no_grad():
        w = model.head.out.weight.view(-1)
        w[0] = torch.nextafter(w[0], w[0] + 1)
    after = checksums(model)
    assert [k for k in before if before[k] != after[k]] == ["head.out.weight"]


def test_save_load_roundtrip_and_merge(tmp_path):
    model = TinyHaru()
    attach(model, r=4, alpha=8)
    _train(model)
    trained = _loss(model)
    save_adapter(model, tmp_path / "adapter")
    assert oct((tmp_path / "adapter" / "adapter.safetensors").stat().st_mode & 0o777) == "0o600"

    fresh = TinyHaru()
    load_adapter(fresh, tmp_path / "adapter", merge=False)
    assert torch.equal(_loss(fresh)["text_frames"], trained["text_frames"])

    merged = TinyHaru()
    load_adapter(merged, tmp_path / "adapter", merge=True)
    np.testing.assert_allclose(_loss(merged)["text_frames"].detach().numpy(),
                               trained["text_frames"].detach().numpy(), rtol=1e-4, atol=1e-5)


def test_lora_state_restores_an_earlier_checkpoint():
    from harutrain.lora import lora_state, set_lora_state

    model = TinyHaru()
    before = checksums(model)
    attach(model, r=4, alpha=8)
    _train(model, 3)
    state = lora_state(model)
    assert state and all("lora_" in k and v.device.type == "cpu" for k, v in state.items())
    at_best = _loss(model)["text_frames"].detach().clone()
    _train(model, 3)
    assert not torch.equal(_loss(model)["text_frames"], at_best)
    set_lora_state(model, state)
    assert torch.equal(_loss(model)["text_frames"], at_best)
    assert checksums(model) == before
    with pytest.raises(KeyError):
        set_lora_state(model, {k: v for k, v in list(state.items())[1:]})
