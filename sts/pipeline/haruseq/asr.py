"""German word timestamps for one speaker track (pod only, call data stays there).

Whisper large-v3 transcribes each speech region of the speaker (so it never
runs on long silence). A German wav2vec2 CTC model then aligns the words to the
audio (``align.py``); words it cannot align keep Whisper's own times.
Nothing here prints transcript text: the caller caches the words with mode 600
on the volume and reports numbers only.

Models (open weights, commercial use allowed):
- openai/whisper-large-v3 (Apache 2.0)
- jonatasgrosman/wav2vec2-large-xlsr-53-german (Apache 2.0)
"""
from __future__ import annotations

import numpy as np

from audio_common.intervals import merge

from .align import word_spans

WHISPER = "openai/whisper-large-v3"
W2V = "jonatasgrosman/wav2vec2-large-xlsr-53-german"
ASR_SR = 16000


def regions(speech, duration: float, gap: float = 1.0, pad: float = 0.2,
            max_len: float = 30.0) -> list[tuple[float, float]]:
    """Speech turns joined across gaps < ``gap``, cut to <= ``max_len``, padded
    by up to ``pad`` without overlapping a neighbour or leaving [0, duration]."""
    pieces = []
    for s, e in merge(speech):
        while e - s > max_len:
            pieces.append((s, s + max_len))
            s += max_len
        pieces.append((s, e))
    groups: list[list[float]] = []
    for s, e in pieces:
        if groups and s - groups[-1][1] < gap and e - groups[-1][0] <= max_len:
            groups[-1][1] = e
        else:
            groups.append([s, e])
    out = []
    for i, (s, e) in enumerate(groups):
        lo = 0.0 if i == 0 else (groups[i - 1][1] + s) / 2
        hi = duration if i == len(groups) - 1 else (e + groups[i + 1][0]) / 2
        out.append((max(lo, s - pad, 0.0), min(hi, e + pad, duration)))
    return out


class Transcriber:
    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline

        self.torch, self.device = torch, device
        self.asr = pipeline("automatic-speech-recognition", model=WHISPER,
                            torch_dtype=torch.float16, device=device)
        self.proc = Wav2Vec2Processor.from_pretrained(W2V)
        self.ctc = Wav2Vec2ForCTC.from_pretrained(W2V).to(device).eval()
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.proc.tokenizer.pad_token_id

    def words(self, audio24: np.ndarray, speech, duration: float) -> list[dict]:
        """[{start, end, word, aligned}] in seconds of the track. Call data."""
        from scipy.signal import resample_poly

        x16 = resample_poly(np.asarray(audio24, np.float32), 2, 3).astype(np.float32)
        out = []
        for a, b in regions(speech, duration):
            x = x16[int(a * ASR_SR):int(b * ASR_SR)]
            if len(x) < ASR_SR // 5:
                continue
            r = self.asr({"raw": x, "sampling_rate": ASR_SR}, return_timestamps="word",
                         chunk_length_s=30, batch_size=8,
                         generate_kwargs={"language": "german", "task": "transcribe"})
            chunks = [c for c in r.get("chunks", []) if c["text"].strip()]
            if not chunks:
                continue
            texts = [c["text"].strip() for c in chunks]
            with self.torch.no_grad():
                inp = self.proc(x, sampling_rate=ASR_SR, return_tensors="pt").input_values.to(self.device)
                lp = self.torch.log_softmax(self.ctc(inp).logits[0].float(), -1).cpu().numpy()
            spans = word_spans(texts, lp, self.vocab, self.blank,
                               frame_s=len(x) / ASR_SR / lp.shape[0], offset=a)
            for c, text, sp in zip(chunks, texts, spans):
                ws, we = c["timestamp"]
                ws = a + (ws or 0.0)
                we = a + we if we is not None else ws + 0.3
                if sp is None:
                    out.append({"start": ws, "end": max(we, ws), "word": text, "aligned": False,
                                "whisper_start": ws})
                else:
                    out.append({"start": sp[0], "end": sp[1], "word": text, "aligned": True,
                                "whisper_start": ws})
        return out
