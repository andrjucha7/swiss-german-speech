"""S4 C7: the talk server serves nothing without the password, and it loads
Haru with the S4 adapter (unmerged unless S4_MERGE=1) when S4_ADAPTER is set."""
import asyncio
import base64
import types

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from haru_s1.serve import add_auth, authorized, use_adapter  # noqa: E402


def basic(pw, user="x"):
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


def test_authorized():
    assert authorized(basic("geheim"), "geheim")
    assert authorized(basic("geheim", user=""), "geheim")
    assert not authorized(basic("falsch"), "geheim")
    assert not authorized("", "geheim")
    assert not authorized("Basic !!!", "geheim")
    assert not authorized("Bearer geheim", "geheim")


def _server_mod():
    class DemoServer:
        def build_app(self):
            app = web.Application()

            async def index(_r):
                return web.Response(text="page")

            app.router.add_get("/", index)
            app.router.add_get("/api/config", index)
            return app

    return types.SimpleNamespace(DemoServer=DemoServer)


def _get(app, path, headers=None):
    async def go():
        async with TestClient(TestServer(app)) as c:
            r = await c.get(path, headers=headers or {})
            return r.status, r.headers.get("WWW-Authenticate"), await r.text()
    return asyncio.run(go())


def test_every_path_needs_the_password():
    mod = _server_mod()
    add_auth(mod, "geheim")
    for path in ("/", "/api/config", "/nothing"):
        status, challenge, body = _get(mod.DemoServer().build_app(), path)
        assert status == 401 and challenge.startswith("Basic") and "page" not in body
    assert _get(mod.DemoServer().build_app(), "/", {"Authorization": basic("falsch")})[0] == 401
    assert _get(mod.DemoServer().build_app(), "/", {"Authorization": basic("geheim")})[:3:2] == (200, "page")


def test_use_adapter_wraps_load_model_and_keeps_the_lora_unmerged():
    # run 2: merging into bf16 weights moved the held-out losses by up to 6.7 %, so the
    # server keeps the LoRA as separate fp32 layers unless S4_MERGE=1
    calls = []
    models = types.SimpleNamespace(load_model=lambda path, **kw: {"path": path})
    use_adapter(models, "/adapter", loader=lambda m, d, merge: calls.append((m["path"], d, merge)))
    assert models.load_model("/m", device="cuda") == {"path": "/m"}
    assert calls == [("/m", "/adapter", False)]
    use_adapter(models, "/adapter", loader=lambda m, d, merge: calls.append((m["path"], d, merge)), merge=True)
    models.load_model("/m")
    assert calls[-1] == ("/m", "/adapter", True)


def test_merge_only_with_s4_merge(monkeypatch):
    from haru_s1 import serve

    monkeypatch.delenv("S4_MERGE", raising=False)
    assert serve.s4_merge() is False
    monkeypatch.setenv("S4_MERGE", "1")
    assert serve.s4_merge() is True
    monkeypatch.setenv("S4_MERGE", "0")
    assert serve.s4_merge() is False


def test_adapter_without_password_refuses_to_start(monkeypatch):
    from haru_s1 import serve

    monkeypatch.setenv("S4_ADAPTER", "/adapter")
    monkeypatch.delenv("PREVIEW_PASSWORD", raising=False)
    with pytest.raises(SystemExit):
        serve.s4_settings()
    monkeypatch.setenv("PREVIEW_PASSWORD", "geheim")
    assert serve.s4_settings() == ("/adapter", "geheim")
    monkeypatch.delenv("S4_ADAPTER")
    assert serve.s4_settings() == (None, None)


# ---- run 2: the live prompt is the training prompt of the adapter -----------------

def _session_mod():
    import dataclasses

    @dataclasses.dataclass
    class Prompt:
        tokens: object
        model_latents: object
        user_latents: object
        model_mask: object
        user_mask: object

    def build_prompt(*a, **kw):
        raise AssertionError("the page's card and voice must not be used")

    return types.SimpleNamespace(build_prompt=build_prompt, Prompt=Prompt)


def _saved_prompt(tmp_path):
    import numpy as np
    from haruseq.sequence import build_prefix
    from harutrain.prompt import save_prompt

    rng = np.random.default_rng(0)
    p = build_prefix(list(rng.integers(0, 50, 6)), rng.standard_normal((4, 8)), 60, 61)
    save_prompt(p, tmp_path)
    return p


def test_training_prompt_replaces_the_page_card_and_voice(tmp_path):
    import numpy as np
    torch = pytest.importorskip("torch")
    from haru_s1.serve import use_training_prompt

    want = _saved_prompt(tmp_path)
    mod = _session_mod()
    info = use_training_prompt(mod, str(tmp_path), prompt_cls=mod.Prompt)
    assert info["positions"] == 10 and info["card_tokens"] == 6 and info["ref_frames"] == 4
    codec = types.SimpleNamespace(device=torch.device("cpu"))
    for card, voice, first in (("Karte A", np.ones(48_000, np.float32), False), ("", None, True)):
        got = mod.build_prompt(None, codec, None, card, voice, first, None)
        assert got.tokens.dtype == torch.long and got.model_latents.dtype == torch.float32
        assert got.model_mask.dtype == torch.bool
        for f in ("tokens", "model_latents", "user_latents", "model_mask", "user_mask"):
            assert np.array_equal(getattr(got, f).numpy(), getattr(want, f)), f


def test_adapter_without_training_prompt_refuses_to_start(tmp_path):
    from haru_s1.serve import use_training_prompt

    with pytest.raises(SystemExit):
        use_training_prompt(_session_mod(), str(tmp_path / "missing"))


def test_setup_s4_patches_model_prompt_and_login(tmp_path):
    from haru_s1.serve import setup_s4

    _saved_prompt(tmp_path)
    models = types.SimpleNamespace(load_model=lambda path, **kw: {"path": path})
    session = _session_mod()
    srv = _server_mod()
    orig = (models.load_model, session.build_prompt, srv.DemoServer.build_app)
    setup_s4(models, session, srv, str(tmp_path), "geheim", loader=lambda *a, **k: None, prompt_cls=session.Prompt)
    assert (models.load_model, session.build_prompt, srv.DemoServer.build_app) != orig
    assert all(a is not b for a, b in zip(orig, (models.load_model, session.build_prompt, srv.DemoServer.build_app)))
    assert _get(srv.DemoServer().build_app(), "/")[0] == 401


def test_base_control_keeps_prompt_and_login_but_loads_no_adapter(tmp_path):
    # run 2 diagnosis: the founder's control session runs the training prompt on the base model
    from haru_s1.serve import setup_s4

    _saved_prompt(tmp_path)
    loads = []
    models = types.SimpleNamespace(load_model=lambda path, **kw: {"path": path})
    session = _session_mod()
    srv = _server_mod()
    orig_load, orig_prompt = models.load_model, session.build_prompt
    setup_s4(models, session, srv, str(tmp_path), "geheim", loader=lambda *a, **k: loads.append(a),
             prompt_cls=session.Prompt, base=True)
    assert models.load_model is orig_load and loads == []
    assert session.build_prompt is not orig_prompt
    assert _get(srv.DemoServer().build_app(), "/")[0] == 401


def test_base_only_with_s4_base(monkeypatch):
    from haru_s1 import serve

    monkeypatch.delenv("S4_BASE", raising=False)
    assert serve.s4_base() is False
    monkeypatch.setenv("S4_BASE", "1")
    assert serve.s4_base() is True


def test_use_sampler_forces_guidance_and_head_steps_on_the_loaded_model():
    # S4c C7: the talk page runs the winner at the sampler setting it passed at
    from haru_s1.serve import use_sampler

    seen = []

    class Head:
        def sample(self, hidden, noise, guidance=None, steps=None):
            seen.append((guidance, steps))
            return noise

    models = types.SimpleNamespace(load_model=lambda path, **kw: types.SimpleNamespace(head=Head()))
    use_sampler(models, (1.0, 4))
    m = models.load_model("/m")
    m.head.sample("h", "n", 1.5)
    m.head.sample("h", "n", guidance=1.5, steps=1)
    assert seen == [(1.0, 4), (1.0, 4)]


def test_sampler_setting_from_the_environment(monkeypatch):
    from haru_s1 import serve

    monkeypatch.delenv("S4C_SAMPLER", raising=False)
    assert serve.s4c_sampler() is None
    monkeypatch.setenv("S4C_SAMPLER", "s4")
    assert serve.s4c_sampler() == (1.5, 4)
