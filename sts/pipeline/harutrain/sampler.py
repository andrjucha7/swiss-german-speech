"""S4c P1: sampler settings for the MeanFlow head (no training).

The live session samples each latent with one head step at guidance 1.5
(``haru.session.DuplexConfig``, head ``num_steps`` 1). The research
(``haru-finetune-recipes.md`` Q2) suggests testing guidance 1.0 and several head
steps. ``force_sampler`` wraps ``head.sample`` so that every call uses one
setting, whatever ``DuplexSession`` or the server passes; it returns a function
that puts the original back. ``S4C_SAMPLER`` sets it on the talk page.
"""
from __future__ import annotations

SAMPLERS = {"live": (1.5, 1), "g10": (1.0, 1), "s4": (1.5, 4)}  # name -> (guidance, head steps)


def parse_sampler(name: str) -> tuple[float, int]:
    if name not in SAMPLERS:
        raise SystemExit(f"unknown sampler {name!r}: one of {sorted(SAMPLERS)}")
    return SAMPLERS[name]


def force_sampler(head, guidance: float, steps: int):
    own = "sample" in vars(head)  # already wrapped on this instance
    orig = head.sample

    def sample(hidden, noise, guidance_=None, steps_=None, **_):
        return orig(hidden, noise, guidance, steps)

    head.sample = sample

    def restore():
        if own:
            head.sample = orig
        else:
            del head.sample
    return restore


def sampler_env(env) -> tuple[float, int] | None:
    """The setting named by ``S4C_SAMPLER``; None for the live default."""
    name = env.get("S4C_SAMPLER") or "live"
    setting = parse_sampler(name)
    return None if name == "live" else setting
