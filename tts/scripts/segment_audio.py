#!/usr/bin/env python3
"""Segment the source recording into validator-clean training clips (U4).

Approach (see docs/plans/.../plan.md, unit U4):
  1. Detect pauses with ffmpeg silencedetect (noise=-30dB, d=0.3s minimum gap).
  2. Speech segments = complement of silence gaps, minus anything overlapping
     data/holdout.json's reserved ranges.
  3. Merge sub-3s fragments into a neighbour only across gaps <0.6s; drop
     isolated sub-3s fragments that can't merge that way.
  4. Split clips >30s at their largest internal silence gap, recursively.
  5. Extract each clip with a small margin, apply ONE global loudness gain
     (measured once over the whole file, not per clip — KTD16), resample to
     16kHz mono, and trim to exactly 150ms of silence at each end.
  6. Emit a review manifest (path, duration, peak, integrated loudness).

Scratch-grade per the plan's execution profile — no retry/error-recovery
beyond what's needed to trust the output.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

SILENCE_RE_START = re.compile(r"silence_start:\s*([-\d.]+)")
SILENCE_RE_END = re.compile(r"silence_end:\s*([-\d.]+)")
LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stderr


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def detect_silences(path: Path, noise_db: float, min_dur: float) -> list[tuple[float, float]]:
    stderr = run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", f"silencedetect=noise={noise_db}dB:d={min_dur}", "-f", "null", "-"])
    starts = [float(m) for m in SILENCE_RE_START.findall(stderr)]
    ends = [float(m) for m in SILENCE_RE_END.findall(stderr)]
    # silencedetect may not emit a trailing silence_end if silence runs to EOF; ffprobe duration covers that.
    pairs = list(zip(starts, ends))
    if len(starts) > len(ends):
        pairs.append((starts[-1], probe_duration(path)))
    return pairs


def measure_loudness(path: Path) -> dict:
    stderr = run(["ffmpeg", "-hide_banner", "-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"])
    m = LOUDNORM_JSON_RE.search(stderr)
    if not m:
        raise RuntimeError("loudnorm measurement pass produced no JSON block")
    return json.loads(m.group(0))


def speech_segments_excluding_silence(duration: float, silences: list[tuple[float, float]]) -> list[dict]:
    segs = []
    cursor = 0.0
    for s_start, s_end in silences:
        if s_start > cursor:
            segs.append({"start": cursor, "end": s_start})
        cursor = max(cursor, s_end)
    if cursor < duration:
        segs.append({"start": cursor, "end": duration})
    return [s for s in segs if s["end"] > s["start"]]


def overlaps_holdout(seg: dict, holdout_ranges: list[dict]) -> bool:
    return any(seg["start"] < r["end_s"] and seg["end"] > r["start_s"] for r in holdout_ranges)


def merge_short_fragments(segs: list, min_dur: float, merge_gap_max: float) -> list:
    out = []
    i = 0
    while i < len(segs):
        seg = dict(segs[i])
        while (seg["end"] - seg["start"]) < min_dur:
            gap_next = segs[i + 1]["start"] - seg["end"] if i + 1 < len(segs) else float("inf")
            gap_prev = seg["start"] - out[-1]["end"] if out else float("inf")
            if gap_next <= merge_gap_max and i + 1 < len(segs):
                seg["end"] = segs[i + 1]["end"]
                i += 1
            elif gap_prev <= merge_gap_max and out:
                out[-1]["end"] = seg["end"]
                seg = None
                break
            else:
                seg = None  # isolated sub-min fragment with no cheap merge — drop
                break
        if seg is not None:
            out.append(seg)
        i += 1
    return out


def split_long_clips(segs: list[dict], max_dur: float, all_silences: list[tuple[float, float]]) -> list[dict]:
    result = []
    for seg in segs:
        pieces = [seg]
        changed = True
        while changed:
            changed = False
            next_pieces = []
            for p in pieces:
                if p["end"] - p["start"] <= max_dur:
                    next_pieces.append(p)
                    continue
                internal = [(s, e) for s, e in all_silences if p["start"] < s < p["end"] and e < p["end"]]
                if not internal:
                    next_pieces.append(p)  # can't split further — over-length, flagged in manifest
                    continue
                s, e = max(internal, key=lambda pair: pair[1] - pair[0])
                mid = (s + e) / 2
                next_pieces.append({"start": p["start"], "end": mid})
                next_pieces.append({"start": mid, "end": p["end"]})
                changed = True
            pieces = next_pieces
        result.extend(pieces)
    return result


def extract_clip(src: Path, out_path: Path, start: float, end: float, gain_db: float, margin: float) -> dict:
    ex_start = max(0.0, start - margin)
    ex_end = end + margin
    # ffmpeg 9.0.1's silenceremove stop_periods mode produces empty output on this
    # build (hangs, zero-length result) — worked around with the standard
    # reverse/strip-leading/reverse trick to trim trailing silence instead.
    strip = "silenceremove=start_periods=1:start_duration=0:start_threshold=-40dB:detection=peak"
    af = f"volume={gain_db}dB,{strip},areverse,{strip},areverse,adelay=150|150,apad=pad_dur=0.15"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-y", "-loglevel", "error",
            "-i", str(src), "-ss", f"{ex_start}", "-to", f"{ex_end}",
            "-af", af, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(out_path),
        ],
        check=True,
    )
    dur = probe_duration(out_path)
    peak_stderr = run(["ffmpeg", "-hide_banner", "-i", str(out_path), "-af", "astats=metadata=1:reset=1", "-f", "null", "-"])
    peak_m = re.search(r"Peak level dB:\s*([-\d.]+)", peak_stderr)
    loud_stderr = run(["ffmpeg", "-hide_banner", "-i", str(out_path), "-af", "loudnorm=print_format=json", "-f", "null", "-"])
    loud_m = LOUDNORM_JSON_RE.search(loud_stderr)
    integrated = json.loads(loud_m.group(0))["input_i"] if loud_m else None
    return {
        "path": str(out_path),
        "duration_s": round(dur, 3),
        "peak_db": float(peak_m.group(1)) if peak_m else None,
        "integrated_loudness_lufs": integrated,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("sg-audio-30min.m4a"))
    ap.add_argument("--holdout", type=Path, default=Path("data/holdout.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/clips"))
    ap.add_argument("--manifest-out", type=Path, default=Path("data/clip_review_manifest.csv"))
    ap.add_argument("--noise-db", type=float, default=-30.0)
    ap.add_argument("--min-silence", type=float, default=1.0, help="minimum gap ffmpeg silencedetect must see to report it. Tuned empirically on this source: 0.3s over-fragments on normal word-level pauses (114 clips, 586s survived of ~1960s effective); 1.0s treats those as part of continuous speech instead (152 clips, 1193s survived).")
    ap.add_argument("--merge-gap-max", type=float, default=0.6)
    ap.add_argument("--min-clip", type=float, default=3.0)
    ap.add_argument("--max-clip", type=float, default=30.0)
    ap.add_argument("--target-lufs", type=float, default=-20.0)
    ap.add_argument("--true-peak-ceiling-db", type=float, default=-1.0)
    ap.add_argument("--margin", type=float, default=0.4, help="extra seconds pulled around each clip before trimming, so silenceremove has silence to work with")
    args = ap.parse_args()

    holdout = json.loads(args.holdout.read_text())["reserved_ranges"]
    duration = probe_duration(args.source)
    print(f"Source duration: {duration:.2f}s", file=sys.stderr)

    print("Measuring integrated loudness (single pass, whole file)...", file=sys.stderr)
    loud = measure_loudness(args.source)
    input_i = float(loud["input_i"])
    input_tp = float(loud["input_tp"])
    gain_db = args.target_lufs - input_i
    if input_tp + gain_db > args.true_peak_ceiling_db:
        capped = args.true_peak_ceiling_db - input_tp
        print(f"Requested gain {gain_db:.2f}dB would push true peak above {args.true_peak_ceiling_db}dBTP; capping at {capped:.2f}dB", file=sys.stderr)
        gain_db = capped
    print(f"Global gain: {gain_db:.2f}dB (measured input_i={input_i} LUFS, input_tp={input_tp} dBTP)", file=sys.stderr)

    print("Detecting silences...", file=sys.stderr)
    silences = detect_silences(args.source, args.noise_db, args.min_silence)
    print(f"{len(silences)} silence intervals found", file=sys.stderr)

    segs = speech_segments_excluding_silence(duration, silences)
    segs = [s for s in segs if not overlaps_holdout(s, holdout)]
    print(f"{len(segs)} speech segments after excluding holdout ranges", file=sys.stderr)

    segs = merge_short_fragments(segs, args.min_clip, args.merge_gap_max)
    print(f"{len(segs)} segments after merge/drop pass", file=sys.stderr)

    segs = split_long_clips(segs, args.max_clip, silences)
    print(f"{len(segs)} segments after split pass", file=sys.stderr)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, seg in enumerate(segs, start=1):
        dur = seg["end"] - seg["start"]
        out_path = args.out_dir / f"clip_{i:04d}.wav"
        row = extract_clip(args.source, out_path, seg["start"], seg["end"], gain_db, args.margin)
        row["source_start_s"] = round(seg["start"], 3)
        row["source_end_s"] = round(seg["end"], 3)
        row["within_bounds"] = args.min_clip <= dur <= args.max_clip + 0.5
        rows.append(row)

    with args.manifest_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "duration_s", "peak_db", "integrated_loudness_lufs", "source_start_s", "source_end_s", "within_bounds"])
        w.writeheader()
        w.writerows(rows)

    total_clip_dur = sum(r["duration_s"] for r in rows)
    out_of_bounds = [r for r in rows if not r["within_bounds"]]
    print(f"\n{len(rows)} clips written, {total_clip_dur:.1f}s total, manifest: {args.manifest_out}", file=sys.stderr)
    if out_of_bounds:
        print(f"WARNING: {len(out_of_bounds)} clips outside [{args.min_clip}, {args.max_clip}]s — review manually:", file=sys.stderr)
        for r in out_of_bounds:
            print(f"  {r['path']}: {r['duration_s']}s", file=sys.stderr)


if __name__ == "__main__":
    main()
