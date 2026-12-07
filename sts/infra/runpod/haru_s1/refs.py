"""Voice references for S1: two ~10 s clips, recorded in the browser, kept on the volume.

The clips never leave the pod: the browser posts them to the pod, the pod
saves them as 24 kHz mono WAV under /workspace/refs/, and Haru uses the
selected one as its German default voice.
"""

from __future__ import annotations

import wave
from array import array
from pathlib import Path
from typing import Iterable

SAMPLE_RATE = 24_000
NAMES = ("speaker_a", "speaker_b")
MIN_SECONDS = 5.0
MAX_SECONDS = 30.0


def ref_path(refs_dir: Path, name: str) -> Path:
    if name not in NAMES:
        raise ValueError(f"unknown voice {name!r}; use one of {', '.join(NAMES)}")
    return Path(refs_dir) / f"{name}.wav"


def save_reference(refs_dir: Path, name: str, samples: Iterable[float]) -> float:
    """Write float samples (24 kHz mono, -1..1) as 16-bit WAV; return the length in seconds."""
    path = ref_path(refs_dir, name)
    pcm = array("h", (int(max(-1.0, min(1.0, float(x))) * 32767) for x in samples))
    seconds = len(pcm) / SAMPLE_RATE
    if seconds < MIN_SECONDS:
        raise ValueError(f"clip too short: {seconds:.1f} s, at least {MIN_SECONDS:g} s is needed")
    if seconds > MAX_SECONDS:
        raise ValueError(f"clip too long: {seconds:.1f} s, at most {MAX_SECONDS:g} s is allowed")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    tmp.replace(path)
    return seconds


def _seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def active(refs_dir: Path) -> str | None:
    marker = Path(refs_dir) / "active"
    name = marker.read_text().strip() if marker.is_file() else ""
    return name if name in NAMES and ref_path(refs_dir, name).is_file() else None


def select(refs_dir: Path, name: str) -> Path:
    """Mark a saved clip as Haru's voice; the choice survives a pod restart."""
    path = ref_path(refs_dir, name)
    if not path.is_file():
        raise ValueError(f"no clip for {name}; record it first")
    (Path(refs_dir) / "active").write_text(name + "\n")
    return path


def status(refs_dir: Path) -> dict:
    return {
        "clips": {n: _seconds(ref_path(refs_dir, n)) for n in NAMES},
        "active": active(refs_dir),
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>S1 voices</title>
<style>
body{font:16px system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem}
section{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}
button{font:inherit;padding:.4rem .9rem;margin-right:.5rem}
.active{border-color:#2a7;box-shadow:0 0 0 2px #2a7}
</style></head><body>
<h1>S1 voices</h1>
<p>Record about 10 s of your normal voice in Zurich German, on a headset, in a quiet room.
The clip stays on the pod in <code>/workspace/refs/</code>.
Then click <b>Use as Haru's voice</b> for the session and open <a href="/">the Haru page</a>.</p>
<div id="voices"></div>
<p id="msg"></p>
<script>
const NAMES = ["speaker_a", "speaker_b"], SECONDS = 10;
const msg = t => document.getElementById("msg").textContent = t;
async function status() {
  const s = await (await fetch("/s1/status", {cache: "no-store"})).json();
  const box = document.getElementById("voices"); box.innerHTML = "";
  for (const n of NAMES) {
    const label = n[0].toUpperCase() + n.slice(1);
    const sec = document.createElement("section");
    if (s.active === n) sec.className = "active";
    const have = s.clips[n];
    sec.innerHTML = `<h2>${label}</h2><p>${have ? `Saved: ${have.toFixed(1)} s` : "No clip yet"}` +
      `${s.active === n ? " · <b>Haru's voice now</b>" : ""}</p>`;
    const rec = document.createElement("button");
    rec.textContent = `Record ${label} (${SECONDS} s)`; rec.onclick = () => record(n, rec);
    sec.appendChild(rec);
    if (have) {
      const use = document.createElement("button");
      use.textContent = "Use as Haru's voice"; use.onclick = () => select(n);
      sec.appendChild(use);
    }
    box.appendChild(sec);
  }
}
async function record(name, btn) {
  const stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false}});
  const rec = new MediaRecorder(stream), parts = [];
  rec.ondataavailable = e => parts.push(e.data);
  const done = new Promise(r => rec.onstop = r);
  rec.start();
  for (let left = SECONDS; left > 0; left--) { btn.textContent = `Recording… ${left}`; await new Promise(r => setTimeout(r, 1000)); }
  rec.stop(); await done; stream.getTracks().forEach(t => t.stop());
  msg("Saving…");
  const r = await fetch(`/s1/refs/${name}`, {method: "POST", body: new Blob(parts, {type: rec.mimeType})});
  const j = await r.json(); msg(r.ok ? `Saved ${name}: ${j.seconds.toFixed(1)} s` : `Error: ${j.error}`);
  status();
}
async function select(name) {
  const r = await fetch(`/s1/voice/${name}`, {method: "POST"});
  const j = await r.json(); msg(r.ok ? `Haru now speaks with the ${name} voice.` : `Error: ${j.error}`);
  status();
}
status();
</script></body></html>
"""
