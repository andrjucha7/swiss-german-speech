#!/usr/bin/env python3
"""Turn the recorded corpus (data/recordings/{base,domain,targeted}) into training clips.

Each take is already one sentence, so this replaces segment_audio.py's VAD
cutting for the corpus. Per take:
  1. Find the speech span with a frame-energy detector (threshold relative to
     the take's own noise floor).
  2. Keep exactly 150 ms of the take's own room tone before and after it.
  3. Apply ONE global gain to the whole corpus (KTD16), never per-clip.
  4. Resample 48 kHz -> 16 kHz (scipy resample_poly, Kaiser anti-alias) and
     write mono PCM_16 (KTD17). No dither: soundfile rounds to nearest.

The label is the Standard German prompt (the script's design: the LLM sends
Standard German at inference, the speaker answered in Zurich dialect).

Flags written to the review CSV (nothing is dropped here; the manifest
builder decides):
  tight_start / tight_end  less than 150 ms of room tone before/after speech:
                           the take may have started late or stopped early.
  long_pause               an internal pause over 1.0 s (hesitation, restart).
  clipped                  more than 100 source samples (2 ms) at full scale.
  quiet                    speech level more than 15 dB below the corpus median.
  rate_outlier             seconds-per-character far from the corpus norm, the
                           best cheap signal that a take does not match its prompt.

Usage:
    python3 scripts/prepare_corpus.py            # writes data/clips/, data/corpus_clips.csv
"""
import argparse
import csv
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SETS = [  # (script, recordings subdir, file prefix)
    ("data/recording_script_base.txt", "base", "base"),
    ("data/recording_script_domain.txt", "domain", "dom"),
    ("data/recording_script_targeted.txt", "targeted", "tgt"),
]
LINE_RE = re.compile(r"^(\d{4})\|([^|]*)\|(.*)$")
SR_IN, SR_OUT = 48000, 16000
FRAME, HOP = 0.020, 0.010
PAD = 0.150
TARGET_SPEECH_DB = -20.0
PEAK_CEILING_DB = -1.0


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def analyse(job):
    src, out_path = job
    audio, sr = sf.read(src, dtype="float32", always_2d=True)
    assert sr == SR_IN, f"{src}: {sr} Hz"
    x = audio.mean(axis=1)
    src_dur = len(x) / sr

    fl, hp = int(FRAME * sr), int(HOP * sr)
    n = max(1, 1 + (len(x) - fl) // hp)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, fl)), fl)[::hp][:n]
    rms_db = db(np.sqrt((frames ** 2).mean(axis=1)))
    floor = np.percentile(rms_db, 10)
    loud = np.percentile(rms_db, 95)
    thr = max(floor + 12, loud - 35)
    speech = rms_db > thr
    speech[:3] = speech[-3:] = False  # record-button clicks in the first/last 30 ms
    # ignore blips: keep only speech runs of at least 50 ms
    edges = np.flatnonzero(np.diff(np.r_[0, speech.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 5:
            speech[a:b] = False

    res = {"src": src, "path": out_path, "src_duration": round(src_dur, 3),
           "noise_floor_db": round(float(floor), 1), "src_peak_db": round(float(db(np.abs(x).max())), 2),
           "n_clipped": int((np.abs(x) >= 0.999).sum())}
    if not speech.any():
        res.update(empty=True)
        return res, None

    idx = np.flatnonzero(speech)
    s0 = idx[0] * hp
    s1 = min(len(x), idx[-1] * hp + fl)
    lead, trail = s0 / sr, (len(x) - s1) / sr
    pad = int(PAD * sr)
    clip = x[max(0, s0 - pad): min(len(x), s1 + pad)]

    # longest internal non-speech run between first and last speech frame
    gaps = np.diff(idx) - 1
    max_pause = float(gaps.max() * HOP) if len(gaps) else 0.0

    y = resample_poly(clip, SR_OUT, SR_IN).astype(np.float32)
    res.update(empty=False, lead_s=round(lead, 3), trail_s=round(trail, 3),
               max_pause_s=round(max_pause, 2),
               speech_db=round(float(db(np.sqrt((x[s0:s1] ** 2).mean()))), 2),
               peak16_db=round(float(db(np.abs(y).max())), 2),
               duration=round(len(y) / SR_OUT, 3))
    return res, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", type=Path, default=Path("data/recordings"),
                    help="root holding base/ and domain/ (a local copy if iCloud evicts the originals)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/clips"))
    ap.add_argument("--review", type=Path, default=Path("data/corpus_clips.csv"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", metavar="PREFIX",
                    help="process only this set (e.g. tgt) and merge it into the existing review CSV, "
                         "reusing the existing corpus's global gain and speaking-rate norm so the "
                         "clips already written stay valid")
    ap.add_argument("--gain-db", type=float,
                    help="use this global gain instead of deriving it; with --only, pass the gain the "
                         "existing clips were written with (measured: -0.90 dB on 2026-11-10)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    existing = []
    if args.only:
        with args.review.open(newline="") as f:
            existing = [r for r in csv.DictReader(f) if r["set"] != args.only]
        if not existing:
            sys.exit(f"--only needs an existing {args.review} with the rest of the corpus")

    items = []
    for script, rec_dir, prefix in SETS:
        if args.only and prefix != args.only:
            continue
        for line in Path(script).read_text().splitlines():
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            sid, cat, text = m.groups()
            src = args.recordings / rec_dir / f"{prefix}_{sid}.wav"
            if not src.exists():
                print(f"no recording for {prefix}_{sid}", file=sys.stderr)
                continue
            items.append({"id": f"{prefix}_{sid}", "set": prefix, "category": cat, "text": text,
                          "job": (str(src), str(args.out_dir / f"{prefix}_{sid}.wav"))})

    print(f"analysing {len(items)} takes...", file=sys.stderr)
    audio = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (item, (res, y)) in enumerate(zip(items, ex.map(analyse, [it["job"] for it in items], chunksize=16))):
            item.update(res)
            audio[item["id"]] = y
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(items)}", file=sys.stderr)

    ok = [it for it in items if not it["empty"]]
    if existing:
        # the gain and norms of the clips already on disk, recovered from the review CSV
        # (the peak cap used 16 kHz peaks, which the CSV lacks; source peaks are within ~0.1 dB)
        ref = [r for r in existing if "empty" not in r["flags"].split()]
        median_speech = float(np.median([float(r["speech_db"]) for r in ref]))
        peaks = [float(r["src_peak_db"]) for r in ref if int(r["n_clipped"]) == 0]
        ref_rates = np.array([float(r["sec_per_char"]) for r in ref])
    else:
        median_speech = float(np.median([it["speech_db"] for it in ok]))
        peaks = [it["peak16_db"] for it in ok if it["n_clipped"] == 0]
    gain_db = TARGET_SPEECH_DB - median_speech
    max_peak = float(np.percentile(peaks, 99.5))  # a stray loud take may brick-clip, not the corpus
    gain_db = min(gain_db, PEAK_CEILING_DB - max_peak)
    if args.gain_db is not None:
        gain_db = args.gain_db
    gain = 10 ** (gain_db / 20)
    print(f"median speech level {median_speech:.1f} dBFS -> one global gain of {gain_db:+.2f} dB", file=sys.stderr)

    # speaking rate norm, from the robust centre of the corpus
    # a digit is spoken as a whole word ("sieben"), so it counts ~5 characters
    def spoken_len(t):
        return len(re.sub(r"\d", "", t)) + 5 * sum(ch.isdigit() for ch in t)
    rates = np.array([(it["duration"] - 2 * PAD) / max(1, spoken_len(it["text"])) for it in ok])
    norm = ref_rates if existing else rates
    med, mad = np.median(norm), np.median(np.abs(norm - np.median(norm))) * 1.4826

    for it, rate in zip(ok, rates):
        flags = []
        if it["lead_s"] < PAD - 0.02: flags.append("tight_start")
        if it["trail_s"] < PAD - 0.02: flags.append("tight_end")
        if it["max_pause_s"] > 1.0: flags.append("long_pause")
        if it["n_clipped"] > 100: flags.append("clipped")  # >2 ms at full scale; 20-49 measured, inaudible
        if it["speech_db"] < median_speech - 15: flags.append("quiet")
        if abs(rate - med) > 4 * mad: flags.append("rate_outlier")
        it["sec_per_char"] = round(float(rate), 4)
        it["flags"] = " ".join(flags)
        y = np.clip(audio[it["id"]] * gain, -1.0, 1.0)
        sf.write(it["path"], y, SR_OUT, subtype="PCM_16")
    for it in items:
        if it["empty"]:
            it["flags"] = "empty"

    fields = ["id", "set", "category", "text", "path", "duration", "src_duration", "lead_s", "trail_s",
              "max_pause_s", "speech_db", "noise_floor_db", "src_peak_db", "n_clipped", "sec_per_char", "flags"]
    with args.review.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(existing)
        w.writerows(items)

    flagged = {}
    for it in items:
        for fl in it["flags"].split():
            flagged[fl] = flagged.get(fl, 0) + 1
    total = sum(it.get("duration", 0) for it in ok)
    print(f"\n{len(ok)} clips written to {args.out_dir}, {total / 3600:.2f} h after trimming", file=sys.stderr)
    print(f"flags: {flagged or 'none'}", file=sys.stderr)
    print(f"review CSV: {args.review}  (global gain {gain_db:+.2f} dB)", file=sys.stderr)


if __name__ == "__main__":
    main()
