"""C3: the Stage A loss sits on the right positions (synthetic dialogue, tiny model).

Position ``start - 1 + t`` predicts conversation frame ``t``. A loss term is
"on" a position when its gradient reaches that position's hidden state; card,
voice reference and the last position must get none. The user channel is an
input only: the audio target is the model speaker's latent mean.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from harutrain.batch import loss_targets  # noqa: E402
from harutrain.loss import stage_a_loss  # noqa: E402
from tiny_haru import TinyHaru, synthetic_dialogue  # noqa: E402


def test_targets_are_conversation_frames_only():
    seq, _ = synthetic_dialogue(n_card=5, n_ref=4, n_conv=12)
    pred, text = loss_targets(seq)
    assert seq.start == 9
    assert pred.tolist() == list(range(8, 20))          # last reference position .. second to last
    assert text.tolist() == seq.tokens[9:].tolist()    # targets: the conversation text only
    assert not np.isin(pred, np.arange(0, 8)).any()


def _hidden_grads(term):
    model = TinyHaru()
    seq, mean = synthetic_dialogue()
    seen = {}

    def keep(_mod, _args, out):
        out.last_hidden_state.retain_grad()
        seen["h"] = out.last_hidden_state

    model.lm.register_forward_hook(keep)
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False)
    out[term].backward()
    g = seen["h"].grad[0].abs().sum(-1)
    return seq, g


@pytest.mark.parametrize("term", ["text", "audio", "loss"])
def test_loss_reaches_only_conversation_predictors(term):
    seq, g = _hidden_grads(term)
    s, n = seq.start, len(seq)
    assert torch.all(g[: s - 1] == 0), "card / reference positions carry loss"
    assert g[n - 1] == 0, "the last position predicts nothing"
    assert torch.all(g[s - 1: n - 1] > 0)


def test_both_terms_weight_one_and_pad_not_downweighted():
    model = TinyHaru()
    seq, mean = synthetic_dialogue()
    out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False)
    assert torch.allclose(out["loss"], out["text"] + out["audio"])
    assert torch.allclose(out["text"], out["text_frames"].mean())  # plain mean: PAD frames count fully
    assert out["text_frames"].shape[0] == len(seq) - seq.start
    assert out["audio_frames"].shape[0] == len(seq) - seq.start


def test_audio_target_is_the_model_mean_not_the_user_channel():
    model = TinyHaru()
    seq, mean = synthetic_dialogue()
    a = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(0), checkpoint=False)["audio"]
    b = stage_a_loss(model, seq, mean + 1.0, torch.Generator().manual_seed(0), checkpoint=False)["audio"]
    assert not torch.allclose(a, b)


def test_checkpointed_loss_and_grads_match():
    seq, mean = synthetic_dialogue()
    res = []
    for ckpt in (False, True):
        model = TinyHaru()
        out = stage_a_loss(model, seq, mean, torch.Generator().manual_seed(3), checkpoint=ckpt, chunk=5)
        out["loss"].backward()
        res.append((out["loss"].item(), model.lm.layers[0].mlp.up_proj.weight.grad.clone()))
    assert res[0][0] == pytest.approx(res[1][0], rel=1e-6)
    assert torch.allclose(res[0][1], res[1][1], atol=1e-6)

