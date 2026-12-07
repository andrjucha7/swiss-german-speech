#!/usr/bin/env python3
"""Draw a random tranche from data/clip_review_manifest.csv and emit a
transcription worksheet (U5 step 2). The source is one speaker on one topic,
so a plain random draw is representative (no stratification needed)."""
import argparse
import csv
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/clip_review_manifest.csv"))
    ap.add_argument("--fraction", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=20260818)
    ap.add_argument("--out", type=Path, default=Path("data/transcription_worksheet_trancheA.csv"))
    ap.add_argument("--exclude-clips", type=Path, default=None, help="optional CSV with a 'path' column already drawn (e.g. tranche A, when drawing tranche B)")
    args = ap.parse_args()

    with args.manifest.open() as f:
        rows = list(csv.DictReader(f))
    clip_paths = [r["path"] for r in rows]

    if args.exclude_clips and args.exclude_clips.exists():
        with args.exclude_clips.open() as f:
            excluded = {r["path"] for r in csv.DictReader(f)}
        clip_paths = [p for p in clip_paths if p not in excluded]

    r = random.Random(args.seed)
    n = min(round(len(rows) * args.fraction), len(clip_paths))
    drawn = sorted(r.sample(clip_paths, n))

    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "transcript_dialect", "dialect_tag", "drop"])
        for p in drawn:
            w.writerow([p, "", "", ""])

    print(f"{len(drawn)} of {len(clip_paths)} clips drawn (fraction={args.fraction}, seed={args.seed})")
    print(f"Worksheet written to {args.out}")


if __name__ == "__main__":
    main()
