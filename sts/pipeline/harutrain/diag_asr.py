"""S4 run-2 diagnosis, Whisper pass (venv-s2, pod only): the S3 Whisper scores the
generated model audio that ``diag`` left on the volume, and the real speaker_a track on
the same held-out segments as a reference.

Per 60 s clip, in two 30 s windows: German language probability and no-speech
probability (Whisper's first decoding position), mean token log-probability of the
German transcription, compression ratio of the text (Whisper's repetition check) and
words per minute. The text stays in memory and is dropped; stdout and
``diag_asr.json`` hold numbers only.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

from haruseq.grid import SAMPLE_RATE

from .diag import SEGMENT_OFFSETS_S, SEGMENT_S

WHISPER = "openai/whisper-large-v3"  # as haruseq.asr (S3)
ASR_SR = 16000
WINDOW_S = 30.0


def compression_ratio(text: str):
    b = text.encode("utf-8")
    return len(b) / len(zlib.compress(b)) if b else None


def words_per_minute(text: str, seconds: float) -> float:
    return len(text.split()) * 60.0 / seconds


def aggregate(windows: list[dict], seconds: float) -> dict:
    text = " ".join(w["text"] for w in windows).strip()
    tokens = sum(w["tokens"] for w in windows)
    return {"p_de": float(np.mean([w["p_de"] for w in windows])),
            "no_speech": float(np.mean([w["no_speech"] for w in windows])),
            "avg_logprob": sum(w["logprob_sum"] for w in windows) / tokens if tokens else None,
            "compression_ratio": compression_ratio(text),
            "words_per_min": words_per_minute(text, seconds)}


class Scorer:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.tokenization_whisper import LANGUAGES

        self.torch, self.device = torch, device
        self.proc = WhisperProcessor.from_pretrained(WHISPER)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            WHISPER, torch_dtype=torch.float16).to(device).eval()
        tok = self.proc.tokenizer
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.lang_ids = [tok.convert_tokens_to_ids(f"<|{c}|>") for c in LANGUAGES]
        self.de = list(LANGUAGES).index("de")
        ids = [tok.convert_tokens_to_ids(t) for t in ("<|nospeech|>", "<|nocaptions|>")]
        self.no_speech = next(i for i in ids if i is not None and i != tok.unk_token_id)

    def window(self, x16: np.ndarray) -> dict:
        torch = self.torch
        feats = self.proc(x16, sampling_rate=ASR_SR, return_tensors="pt").input_features.to(
            self.device, torch.float16)
        with torch.no_grad():
            enc = self.model.model.encoder(feats)
            dec = torch.tensor([[self.sot]], device=self.device)
            logits = self.model(encoder_outputs=enc, decoder_input_ids=dec).logits[0, -1].float()
            no_speech = torch.softmax(logits, -1)[self.no_speech].item()
            p_de = torch.softmax(logits[self.lang_ids], -1)[self.de].item()
            out = self.model.generate(feats, language="de", task="transcribe", return_dict_in_generate=True,
                                      output_scores=True)
            lp = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
        gen = out.sequences[0, -lp.shape[0]:]
        keep = (gen < self.eot) | (gen == self.eot)  # text tokens and the end token, as Whisper counts
        lp = lp[keep & torch.isfinite(lp)]
        text = self.proc.tokenizer.decode(out.sequences[0], skip_special_tokens=True)
        return {"p_de": p_de, "no_speech": no_speech, "logprob_sum": float(lp.sum()), "tokens": int(lp.numel()),
                "text": text}

    def clip(self, audio24: np.ndarray) -> dict:
        from scipy.signal import resample_poly

        x16 = resample_poly(np.asarray(audio24, np.float32), 2, 3).astype(np.float32)
        step = int(WINDOW_S * ASR_SR)
        windows = [self.window(x16[a:a + step]) for a in range(0, len(x16), step) if len(x16) - a >= ASR_SR]
        return aggregate(windows, len(x16) / ASR_SR)


def main(argv=None) -> None:
    from haruseq.run import load_call

    p = argparse.ArgumentParser()
    p.add_argument("recording_id")
    p.add_argument("--calls", default="/workspace/calls")
    p.add_argument("--out", default="/workspace/s4")
    a = p.parse_args(argv)
    if not (a.recording_id.isascii() and a.recording_id.isdigit()):
        p.error("recording_id must be digits only")
    diag_dir = Path(a.out) / a.recording_id / "diag"
    res = json.loads((diag_dir / "diag.json").read_text())
    scorer = Scorer()
    own = load_call(Path(a.calls) / a.recording_id).track("speaker_a")
    out = {}
    for name in res["models"]:
        rows = []
        for k, off in enumerate(SEGMENT_OFFSETS_S):
            if name == "call_speaker_a":
                s0 = res["stretches_s"]["held"][0] + off
                audio = own[round(s0 * SAMPLE_RATE):round((s0 + SEGMENT_S) * SAMPLE_RATE)]
            else:
                audio = np.load(diag_dir / f"{name}_seg{k}.npy")
            r = scorer.clip(audio)
            rows.append(r)
            print(json.dumps({"model": name, "segment": k,
                              **{x: (round(y, 4) if isinstance(y, float) else y) for x, y in r.items()}}), flush=True)
        out[name] = rows
    from haruseq.cache import _write

    _write(diag_dir / "diag_asr.json", json.dumps(out, indent=1).encode())
    print(json.dumps({"done": True}), flush=True)


if __name__ == "__main__":
    main()
