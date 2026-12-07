"""Run haru-server with per-frame timing logs (S1, criterion C1).

Haru's server logs only the warm-up median. This launcher wraps
``haru.backends.LocalConversation`` so every live conversation logs its
mean and p95 frame compute time: a running line every 60 s of audio and a
final line when the conversation closes. Arguments go to haru-server as is.

It also adds the page ``/s1/voices`` to record the two voice clips into
``S1_REFS_DIR`` (default /workspace/refs) and to pick one as Haru's German
default voice.

S4: with ``S4_ADAPTER`` set to an adapter folder, Haru loads with that LoRA
attached as separate fp32 layers (run 2: merging it into the bf16 weights moved
the held-out losses by up to 6.7 %; ``S4_MERGE=1`` merges anyway), and every path needs HTTP Basic auth with the password
from ``PREVIEW_PASSWORD`` (any user name). Without the password it refuses to
start: the model is trained on call data. Every conversation then starts from
the adapter's training prompt (``prompt.npz``: the training card and voice
reference, run 2); the card and voice chosen on the page are not used. Without
``prompt.npz`` it refuses to start.

S4c: ``S4C_SAMPLER`` (``g10``: guidance 1.0; ``s4``: 4 head steps; default
``live``: guidance 1.5, 1 step) makes every latent use that sampler setting, so
the talk page runs an adapter at the setting it passed the free-running test at.

Usage on the pod:  python -m haru_s1.serve --model /workspace/models/Haru-4B ...
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import itertools
import logging
import os
import sys
from pathlib import Path

from . import refs
from .timing import FrameStats

logger = logging.getLogger("haru_s1")

FRAMES_PER_MINUTE = 450  # 60 s / 133.3 ms


def instrument(cls: type, every: int = FRAMES_PER_MINUTE) -> type:
    """Wrap the async ``step`` and ``close`` of a conversation class in place."""
    numbers = itertools.count(1)
    orig_step, orig_close = cls.step, cls.close

    def stats_of(self) -> FrameStats:
        if not hasattr(self, "_s1_stats"):
            self._s1_stats = FrameStats()
            self._s1_label = f"conversation {next(numbers)}"
            self._s1_logged = False
        return self._s1_stats

    async def step(self, user_audio):
        frame = await orig_step(self, user_audio)
        stats = stats_of(self)
        stats.add(frame.seconds)
        if stats.count % every == 0:
            logger.info(stats.line(self._s1_label))
        return frame

    async def close(self):
        try:
            return await orig_close(self)
        finally:
            stats = stats_of(self)
            if not self._s1_logged:
                self._s1_logged = True
                logger.info(stats.line(self._s1_label, final=True))

    cls.step, cls.close = step, close
    return cls


def add_voice_page(server_mod, refs_dir: Path, language: str = "de") -> None:
    """Patch ``DemoServer.build_app`` to serve /s1/voices and use the selected clip."""
    from aiohttp import web
    from haru.audio import decode_audio, prepare_reference

    orig_build_app = server_mod.DemoServer.build_app

    def build_app(self):
        app = orig_build_app(self)

        def use(name: str) -> None:
            path = refs.select(refs_dir, name)
            audio = decode_audio(path.read_bytes())
            self.assets.voices[language] = prepare_reference(audio, server_mod.REFERENCE_MAX_SECONDS)
            self.assets.voice_files[language] = path
            logger.info("voice: %s is Haru's %s voice (%s)", name, language, path)

        def fail(err: Exception) -> web.Response:
            return web.json_response({"error": str(err)}, status=400)

        async def page(_request):
            return web.Response(text=refs.PAGE, content_type="text/html")

        async def get_status(_request):
            return web.json_response(refs.status(refs_dir), headers={"Cache-Control": "no-store"})

        async def post_clip(request):
            name = request.match_info["name"]
            try:
                audio = await asyncio.to_thread(decode_audio, await request.read())
                seconds = await asyncio.to_thread(refs.save_reference, refs_dir, name, audio)
            except Exception as err:  # bad name, unreadable audio, wrong length
                return fail(err)
            logger.info("voice: saved %s, %.1f s", name, seconds)
            return web.json_response({"name": name, "seconds": seconds})

        async def post_voice(request):
            try:
                await asyncio.to_thread(use, request.match_info["name"])
            except Exception as err:
                return fail(err)
            return web.json_response(refs.status(refs_dir))

        app.router.add_get("/s1/voices", page)
        app.router.add_get("/s1/status", get_status)
        app.router.add_post("/s1/refs/{name}", post_clip)
        app.router.add_post("/s1/voice/{name}", post_voice)
        if refs.active(refs_dir):
            use(refs.active(refs_dir))
        return app

    server_mod.DemoServer.build_app = build_app


def authorized(header: str, password: str) -> bool:
    """An ``Authorization: Basic`` header whose password matches (any user name)."""
    if not header.startswith("Basic "):
        return False
    try:
        _, _, given = base64.b64decode(header[6:], validate=True).decode().partition(":")
    except (binascii.Error, UnicodeDecodeError):
        return False
    return hmac.compare_digest(given.encode(), password.encode())


def add_auth(server_mod, password: str, realm: str = "S4 talk") -> None:
    """Patch ``DemoServer.build_app``: every request needs the password, else 401."""
    from aiohttp import web

    orig_build_app = server_mod.DemoServer.build_app

    @web.middleware
    async def need_login(request, handler):
        if not authorized(request.headers.get("Authorization", ""), password):
            return web.Response(status=401, text="login required",
                                headers={"WWW-Authenticate": f'Basic realm="{realm}"'})
        return await handler(request)

    def build_app(self):
        app = orig_build_app(self)
        app.middlewares.insert(0, need_login)
        return app

    server_mod.DemoServer.build_app = build_app


def use_adapter(models_mod, adapter_dir: str, loader=None, merge: bool = False) -> None:
    """Patch ``haru.models.load_model`` to attach the S4 LoRA adapter after loading."""
    if loader is None:
        from harutrain.lora import load_adapter as loader
    orig = models_mod.load_model

    def load_model(path, *args, **kwargs):
        model = orig(path, *args, **kwargs)
        loader(model, adapter_dir, merge=merge)
        logger.info("S4 adapter %s", "merged" if merge else "attached, not merged")
        return model

    models_mod.load_model = load_model


def use_sampler(models_mod, setting) -> None:
    """Patch ``haru.models.load_model``: the head samples at ``setting`` = (guidance, steps)."""
    from harutrain.sampler import force_sampler

    orig = models_mod.load_model

    def load_model(path, *args, **kwargs):
        model = orig(path, *args, **kwargs)
        force_sampler(model.head, *setting)
        logger.info("S4c sampler: guidance %.1f, %d head step(s)", *setting)
        return model

    models_mod.load_model = load_model


def s4c_sampler():
    from harutrain.sampler import sampler_env

    return sampler_env(os.environ)


def use_training_prompt(session_mod, adapter_dir: str, prompt_cls=None) -> dict:
    """Patch ``haru.session.build_prompt``: every conversation (and the warm-up) starts
    from the adapter's training prefix, whatever card and voice the page sends."""
    from harutrain.prompt import describe, load_prompt, prompt_sha

    try:
        saved = load_prompt(adapter_dir)
    except FileNotFoundError:
        raise SystemExit(f"no prompt.npz in {adapter_dir}: refusing to serve without the training prompt")
    if prompt_cls is None:
        from haru.prompt import Prompt as prompt_cls
    info = {**describe(saved), "sha": prompt_sha(saved)}

    def build_prompt(config, codec, tokenizer, system_prompt="", reference=None, speak_first=False,
                     generator=None):
        import torch

        def t(x, dtype):
            return torch.as_tensor(x, dtype=dtype, device=codec.device).clone()

        logger.info("S4 prompt: training card and voice, %d positions (card %d, voice %d frames), sha %s; "
                    "page card %d chars and voice %d samples not used", info["positions"], info["card_tokens"],
                    info["ref_frames"], info["sha"], len(system_prompt or ""),
                    0 if reference is None else len(reference))
        return prompt_cls(tokens=t(saved.tokens, torch.long), model_latents=t(saved.model_latents, torch.float32),
                          user_latents=t(saved.user_latents, torch.float32),
                          model_mask=t(saved.model_mask, torch.bool), user_mask=t(saved.user_mask, torch.bool))

    session_mod.build_prompt = build_prompt
    return info


def setup_s4(models_mod, session_mod, server_mod, adapter_dir: str, password: str, loader=None,
             prompt_cls=None, merge: bool = False, base: bool = False) -> dict:
    """S4 serving: the training prompt (checked first), the adapter, the login.

    ``base`` (diagnosis control): the training prompt and the login, but no adapter."""
    info = use_training_prompt(session_mod, adapter_dir, prompt_cls)
    if base:
        logger.info("S4 control: base model, no adapter")
    else:
        use_adapter(models_mod, adapter_dir, loader, merge)
    add_auth(server_mod, password)
    return info


def s4_merge() -> bool:
    return os.environ.get("S4_MERGE", "") == "1"


def s4_base() -> bool:
    return os.environ.get("S4_BASE", "") == "1"


def s4_settings() -> tuple[str | None, str | None]:
    """(adapter dir, password) from the environment; an adapter needs a password."""
    adapter = os.environ.get("S4_ADAPTER") or None
    if adapter is None:
        return None, None
    password = os.environ.get("PREVIEW_PASSWORD") or ""
    if not password:
        raise SystemExit("S4_ADAPTER is set but PREVIEW_PASSWORD is empty: refusing to serve without a login")
    return adapter, password


def main(argv: list[str] | None = None) -> None:
    from haru import backends, models, server, session  # only on the pod

    adapter, password = s4_settings()
    if adapter:
        setup_s4(models, session, server, adapter, password, merge=s4_merge(), base=s4_base())
        setting = s4c_sampler()
        if setting:
            use_sampler(models, setting)
    instrument(backends.LocalConversation)
    add_voice_page(server, Path(os.environ.get("S1_REFS_DIR", "/workspace/refs")))
    server.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
