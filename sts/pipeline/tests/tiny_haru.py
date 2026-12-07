"""A tiny stand-in for ``haru.models.HaruModel`` (commit 7fe6b76) for local tests.

Same API surface the S4 trainer uses: a real (tiny) ``Qwen3_5TextModel`` with
linear- and full-attention layers, two audio projectors, a head with
``cond_proj`` and ``velocity(z, cond, t, h, guidance)``, a codec, the latent
buffers, ``embed``, ``logits`` and ``scale_latents``. Random weights only.
"""
import torch
from torch import nn

VOCAB, HIDDEN, LATENT = 64, 32, 8
PAD, EOP = 60, 61


class _Cfg:
    pad_token_id, eop_token_id, latent_dim = PAD, EOP, LATENT


class _Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(LATENT, HIDDEN), nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


class _HeadCfg:
    num_steps, guidance_scale, interval_embed = 1, 1.5, 7.0  # haru HeadConfig defaults used live


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _HeadCfg()
        self.cond_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.latent_proj = nn.Linear(LATENT, HIDDEN, bias=False)
        self.t_embed = nn.Linear(1, HIDDEN)
        self.out = nn.Linear(HIDDEN, LATENT)

    def velocity(self, z, cond, t, h, guidance):
        tt = torch.full((z.shape[0], 1), float(t) + float(h), dtype=z.dtype, device=z.device)
        w = (1.0 - 1.0 / guidance.float()).to(z.dtype)[:, None]
        return self.out(torch.tanh(self.latent_proj(z) + cond + self.t_embed(tt) + w))

    @torch.no_grad()
    def sample(self, hidden, noise, guidance=None, steps=None):
        """Verbatim from haru.models.meanflow_head.MeanFlowHead.sample at commit 7fe6b76."""
        steps = steps or self.config.num_steps
        if guidance is None:
            guidance = self.config.guidance_scale
        if not torch.is_tensor(guidance):
            guidance = torch.full((noise.shape[0],), float(guidance), device=noise.device)
        cond = self.cond_proj(hidden.to(noise.dtype))
        z, h = noise, 1.0 / steps
        for i in range(steps):
            z = z + h * self.velocity(z, cond, i * h, h, guidance)
        return z


class TinyHaru(nn.Module):
    def __init__(self, seed=0):
        from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

        super().__init__()
        torch.manual_seed(seed)
        self.config = _Cfg()
        self.lm = Qwen3_5TextModel(Qwen3_5TextConfig(
            vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=48, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_value_heads=2,
            linear_num_key_heads=1, linear_key_head_dim=16, linear_value_head_dim=16))
        self.model_audio_proj, self.user_audio_proj = _Proj(), _Proj()
        self.head = _Head()
        self.codec = nn.Linear(4, LATENT)
        self.register_buffer("latent_scale", torch.tensor(1.5))
        self.register_buffer("latent_bias", torch.tensor(0.1))

    @property
    def device(self):
        return self.latent_scale.device

    @property
    def dtype(self):
        return self.model_audio_proj.fc1.weight.dtype

    def scale_latents(self, raw):
        return (raw.float() + self.latent_bias.float()) * self.latent_scale.float()

    def embed(self, tokens, model_latents=None, user_latents=None, model_mask=None, user_mask=None):
        x = self.lm.embed_tokens(tokens)
        for proj, lat, mask in ((self.model_audio_proj, model_latents, model_mask),
                                (self.user_audio_proj, user_latents, user_mask)):
            y = proj(self.scale_latents(lat).to(x.dtype))
            x = x + y * mask[..., None].to(y.dtype)
        return x

    def logits(self, hidden):
        return (hidden @ self.lm.embed_tokens.weight.T).float()


def synthetic_dialogue(n_card=5, n_ref=4, n_conv=12, seed=0):
    """(Streams, target_mean) with card, reference and conversation parts."""
    import numpy as np

    from haruseq.sequence import build_prefix, build_sequence

    rng = np.random.default_rng(seed)
    prefix = build_prefix(list(rng.integers(0, 50, n_card)), rng.standard_normal((n_ref, LATENT)), PAD, EOP)
    text = rng.choice([PAD, PAD, EOP, 7, 8, 9], n_conv)
    mean = rng.standard_normal((n_conv, LATENT)).astype(np.float32)
    seq = build_sequence(prefix, text, mean + 0.1 * rng.standard_normal(mean.shape),
                         rng.standard_normal((n_conv, LATENT)))
    return seq, mean


# ---- a tiny copy of Haru's real MeanFlowHead (S4d: the iMF loss needs its embeddings) ----

class _MFHeadCfg:
    hidden_size, latent_dim, ffn_ratio, num_layers, norm_eps = HIDDEN, LATENT, 2.0, 2, 1e-6
    num_steps, guidance_scale, interval_embed = 1, 1.5, 7.0  # haru HeadConfig defaults used live


def _mf_head_cls():
    """``haru.models.meanflow_head.MeanFlowHead`` at commit 7fe6b76, verbatim but for the
    imports (``HeadConfig`` -> ``_MFHeadCfg``). Built lazily so this file imports without
    the real module."""
    import math

    import torch.nn.functional as F

    _FREQUENCY_DIM = 256

    def _rms_norm(x, eps):
        return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)

    class ScalarEmbed(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.fc1 = nn.Linear(_FREQUENCY_DIM, hidden, bias=False)
            self.fc2 = nn.Linear(hidden, hidden, bias=False)
            half = _FREQUENCY_DIM // 2
            freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
            self.register_buffer("freqs", freqs, persistent=False)

        def forward(self, value):
            args = value.float()[:, None] * self.freqs.float()
            features = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(value.dtype)
            return self.fc2(F.silu(self.fc1(features)))

    class FeedForward(nn.Module):
        def __init__(self, hidden, ffn):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, ffn, bias=False)
            self.up_proj = nn.Linear(hidden, ffn, bias=False)
            self.down_proj = nn.Linear(ffn, hidden, bias=False)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class HeadLayer(nn.Module):
        def __init__(self, hidden, ffn, eps):
            super().__init__()
            self.norm = nn.Module()
            self.norm.weight = nn.Parameter(torch.ones(hidden))
            self.ada = nn.Linear(hidden, 3 * hidden, bias=False)
            self.ffn = FeedForward(hidden, ffn)
            self.eps = eps

        def forward(self, x, c):
            shift, scale, gate = self.ada(c).chunk(3, dim=-1)
            h = _rms_norm(x, self.eps) * self.norm.weight
            return x + gate * self.ffn(h * (1 + scale) + shift)

    class FinalLayer(nn.Module):
        def __init__(self, hidden, out, eps):
            super().__init__()
            self.ada = nn.Linear(hidden, 2 * hidden, bias=False)
            self.proj = nn.Linear(hidden, out, bias=False)
            self.eps = eps

        def forward(self, x, c):
            shift, scale = self.ada(c).chunk(2, dim=-1)
            return self.proj(_rms_norm(x, self.eps) * (1 + scale) + shift)

    class MeanFlowHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            hidden = config.hidden_size
            self.latent_proj = nn.Linear(config.latent_dim, hidden, bias=False)
            self.cond_proj = nn.Linear(hidden, hidden, bias=False)
            self.t_embed = ScalarEmbed(hidden)
            self.dt_embed = ScalarEmbed(hidden)
            self.h_embed = ScalarEmbed(hidden)
            self.omega_embed = ScalarEmbed(hidden)
            ffn = int(hidden * config.ffn_ratio)
            self.layers = nn.ModuleList(HeadLayer(hidden, ffn, config.norm_eps) for _ in range(config.num_layers))
            self.final = FinalLayer(hidden, config.latent_dim, config.norm_eps)

        def velocity(self, z, cond, t, h, guidance):
            batch, dtype = z.shape[0], z.dtype

            def scalar(value):
                return torch.full((batch,), value, device=z.device, dtype=dtype)

            c = cond + self.t_embed(scalar(t))
            c = c + self.dt_embed(scalar(self.config.interval_embed))
            c = c + self.h_embed(scalar(h))
            c = c + self.omega_embed((1.0 - 1.0 / guidance.float()).to(dtype))
            c = F.silu(c)
            x = self.latent_proj(z)
            for layer in self.layers:
                x = layer(x, c)
            return self.final(x, c)

        @torch.no_grad()
        def sample(self, hidden, noise, guidance=None, steps=None):
            steps = steps or self.config.num_steps
            if guidance is None:
                guidance = self.config.guidance_scale
            if not torch.is_tensor(guidance):
                guidance = torch.full((noise.shape[0],), float(guidance), device=noise.device)
            cond = self.cond_proj(hidden.to(noise.dtype))
            z, h = noise, 1.0 / steps
            for i in range(steps):
                z = z + h * self.velocity(z, cond, i * h, h, guidance)
            return z

    return MeanFlowHead


def tiny_meanflow_head(seed=0):
    torch.manual_seed(seed)
    head = _mf_head_cls()(_MFHeadCfg())
    with torch.no_grad():  # the real head's zero-init is replaced so every path carries signal
        for p in head.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return head


class TinyHaruMF(TinyHaru):
    """TinyHaru with the tiny copy of the real MeanFlowHead."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.head = tiny_meanflow_head(seed)
