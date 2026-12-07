"""S4c P1: the sampler settings of the free-running test and the talk page.

``force_sampler`` makes every ``head.sample`` call use one guidance and one number
of head steps, whatever the caller passes (``DuplexSession`` or the server).
"live" (guidance 1.5, 1 step) is the S4b setting and must not change anything.
"""
import pytest

torch = pytest.importorskip("torch")

from harutrain.sampler import SAMPLERS, force_sampler, parse_sampler, sampler_env  # noqa: E402
from tiny_haru import HIDDEN, LATENT, _Head  # noqa: E402


def _euler(head, hidden, noise, guidance, steps):
    g = torch.full((noise.shape[0],), float(guidance))
    cond = head.cond_proj(hidden)
    z, h = noise, 1.0 / steps
    for i in range(steps):
        z = z + h * head.velocity(z, cond, i * h, h, g)
    return z


def _inputs():
    g = torch.Generator().manual_seed(0)
    return torch.randn(3, HIDDEN, generator=g), torch.randn(3, LATENT, generator=g)


def test_settings_of_p1():
    assert SAMPLERS == {"live": (1.5, 1), "g10": (1.0, 1), "s4": (1.5, 4)}


@pytest.mark.parametrize("name", ["g10", "s4"])
def test_forced_setting_wins_over_what_the_caller_passes(name):
    head = _Head()
    hidden, noise = _inputs()
    guidance, steps = SAMPLERS[name]
    restore = force_sampler(head, guidance, steps)
    try:
        with torch.no_grad():
            want = _euler(head, hidden, noise, guidance, steps)
            assert torch.equal(head.sample(hidden, noise), want)
            assert torch.equal(head.sample(hidden, noise, 1.5), want)        # the session's guidance
            assert torch.equal(head.sample(hidden, noise, 1.5, 1), want)     # and steps
            assert torch.equal(head.sample(hidden, noise, guidance=2.0, steps=8), want)
    finally:
        restore()
    with torch.no_grad():
        assert torch.equal(head.sample(hidden, noise, 1.5), _euler(head, hidden, noise, 1.5, 1))


def test_live_setting_is_the_unforced_sampler():
    head = _Head()
    hidden, noise = _inputs()
    with torch.no_grad():
        before = head.sample(hidden, noise, 1.5)
        restore = force_sampler(head, *SAMPLERS["live"])
        try:
            assert torch.equal(head.sample(hidden, noise, 1.5), before)
        finally:
            restore()


def test_sampler_from_the_environment():
    assert sampler_env({}) is None
    assert sampler_env({"S4C_SAMPLER": "live"}) is None
    assert sampler_env({"S4C_SAMPLER": "g10"}) == (1.0, 1)
    assert parse_sampler("s4") == (1.5, 4)
    with pytest.raises(SystemExit):
        sampler_env({"S4C_SAMPLER": "g2"})
