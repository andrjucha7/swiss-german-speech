#!/usr/bin/env python3
"""Interactive transcription helper (U5). Plays each clip in a worksheet
produced by draw_tranche.py, and prompts for a dialect-spelling transcript,
a dialect tag, and whether to drop the clip (disfluent — see
docs/transcription-rules.md). Saves after every clip so an interrupted
session loses nothing.

Usage:
    python scripts/transcribe.py data/transcription_worksheet_trancheA.csv
"""
import argparse
import csv
import difflib
import subprocess
import sys
from pathlib import Path

COMMANDS = ("replay", "skip", "drop")


def play(path: str) -> None:
    if sys.platform == "darwin":
        subprocess.run(["afplay", path], check=False)
    else:
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], check=False)


def load(path: Path) -> list:
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "transcript_dialect", "dialect_tag", "drop"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("worksheet", type=Path)
    args = ap.parse_args()

    rows = load(args.worksheet)
    remaining = [r for r in rows if not r["transcript_dialect"] and not r["drop"]]
    print(f"{len(remaining)} of {len(rows)} clips left to transcribe.\n")
    print("Rules: docs/transcription-rules.md. Type 'drop' instead of a transcript for a disfluent clip.")
    print("Commands while a clip is loaded: 'replay' to hear it again, 'skip' to leave it for later.\n")

    for row in remaining:
        print(f"--- {row['path']} ---")
        play(row["path"])

        while True:
            text = input("Transcript (or 'drop' / 'replay' / 'skip'): ").strip()
            normalized = text.lower()

            if normalized not in COMMANDS and len(text) < 25:
                close = difflib.get_close_matches(normalized, COMMANDS, n=1, cutoff=0.6)
                if close:
                    confirm = input(f"That looks like you meant '{close[0]}', not a transcript — use '{close[0]}'? (y/n): ").strip().lower()
                    if confirm == "y":
                        normalized = close[0]

            if normalized == "replay":
                play(row["path"])
                continue
            if normalized == "skip":
                break
            if normalized == "drop":
                row["drop"] = "yes"
                row["transcript_dialect"] = ""
                row["dialect_tag"] = ""
                save(args.worksheet, rows)
                break
            tag = input("Dialect tag (zurich / st_gallen / mixed): ").strip()
            row["transcript_dialect"] = text
            row["dialect_tag"] = tag
            row["drop"] = ""
            save(args.worksheet, rows)
            break
        print()

    left = sum(1 for r in rows if not r["transcript_dialect"] and not r["drop"])
    print(f"Done for this session. {left} clips still unfilled (skipped ones).")


if __name__ == "__main__":
    main()
