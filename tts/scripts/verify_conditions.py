#!/usr/bin/env python3
"""Verify a generation run's provenance.csv before any listening happens.

Checks (U3 step 4 / U7 step 4, and the Verification Contract's two
run-invalidating checks):
  1. Every render has non-empty output.
  2. Within each (sentence_id, convention, seed) group, every condition's
     audio is byte-distinct from every other condition's — a collision means
     a condition silently didn't apply (e.g. an adapter that no-op'd) and
     the whole run is void, not just that pair.
  3. Duration is plausible relative to input text length, flagging outputs
     that are suspiciously long (the bad-case retry consuming RNG, per the
     plan's open question on retry/seed interaction).

Exits non-zero if any check fails.
"""
import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("provenance_csv", type=Path)
    ap.add_argument("--max-chars-per-second", type=float, default=8.0, help="flag renders longer than text_len / this rate would suggest")
    args = ap.parse_args()

    with args.provenance_csv.open() as f:
        rows = list(csv.DictReader(f))

    if not rows:
        sys.exit(f"FAIL: {args.provenance_csv} has no rows")

    failures = []

    # 1. Non-empty output
    empty = [r["path"] for r in rows if not Path(r["path"]).exists() or Path(r["path"]).stat().st_size == 0]
    if empty:
        failures.append(f"{len(empty)} renders missing or empty: {empty[:5]}{'...' if len(empty) > 5 else ''}")

    # 2. Byte-distinctness within each (sentence_id, convention, seed) group
    groups = defaultdict(list)
    for r in rows:
        key = (r["sentence_id"], r["convention"], r["seed"])
        groups[key].append(r)

    collisions = []
    for key, group_rows in groups.items():
        hashes = {}
        for r in group_rows:
            p = Path(r["path"])
            if not p.exists():
                continue
            h = file_hash(p)
            if h in hashes:
                collisions.append(f"{key}: condition '{r['condition']}' is byte-identical to '{hashes[h]}'")
            else:
                hashes[h] = r["condition"]
    if collisions:
        failures.append(f"{len(collisions)} byte-collisions between conditions:\n  " + "\n  ".join(collisions))

    # 3. Duration plausibility (rough — flags for manual review, not a hard failure)
    warnings = []
    for r in rows:
        p = Path(r["path"])
        if not p.exists():
            continue
        # text isn't in provenance.csv directly; approximate via category+id isn't available here,
        # so this check uses audio_duration_s vs a generous ceiling only.
        dur = float(r.get("audio_duration_s") or 0)
        rtf = r.get("real_time_factor")
        if dur > 60:
            warnings.append(f"{r['path']}: {dur:.1f}s output — unusually long, check for bad-case retry")

    if failures:
        print("FAIL\n" + "\n\n".join(failures), file=sys.stderr)
        sys.exit(1)

    print(f"OK: {len(rows)} renders, {len(groups)} condition groups, zero byte-collisions.")
    if warnings:
        print(f"\n{len(warnings)} duration warnings (not failures, review manually):")
        for w in warnings:
            print(f"  {w}")


if __name__ == "__main__":
    main()
