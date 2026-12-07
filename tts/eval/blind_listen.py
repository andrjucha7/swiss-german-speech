#!/usr/bin/env python3
"""Blind pairwise forced-choice listening session.

Manifest format (JSON list), one entry per comparison. `kind` selects the response
flow (default "forced_choice" if omitted):

    forced_choice (phonology, no_reference, anchor_check) — 1/2/tie:
        {
          "pair_id": "gate0_p001_phon",
          "sentence_id": "003",
          "category": "phonology",
          "kind": "forced_choice",
          "condition_a": {"label": "base_incontext", "path": "out/gate0/.../003_a.wav"},
          "condition_b": {"label": "lora_r32_step400", "path": "out/gate1/.../003_b.wav"}
        }

    absolute_rating (naturalness) — a 1-5 rating collected for EACH condition
    separately (order randomized same as forced_choice), not a comparison:
        {"pair_id": ..., "kind": "absolute_rating", "condition_a": {...}, "condition_b": {...}}

    positive_control (timbre/prosody movement) — single yes/no after hearing both:
        {"pair_id": ..., "kind": "positive_control", "condition_a": {...}, "condition_b": {...}}

Presentation side (which file plays first, as "1") is randomized per pair using a
session-local random salt generated at first run and stored in the results file.
The condition labels are never printed during the session and the salt/mapping is
only used to resolve "1"/"2" back to condition_a/condition_b after the session
closes (via --reveal), so the mapping is unreadable mid-session and resolves
correctly after.

Usage:
    python blind_listen.py --manifest eval/listening_set_gate0.json \
        --results eval/results/session_gate0.json
    python blind_listen.py --results eval/results/session_gate0.json --reveal
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def play(path: str) -> None:
    if sys.platform == "darwin":
        subprocess.run(["afplay", path], check=False)
    else:
        # Fallback: ffplay ships with ffmpeg, which is already a dependency elsewhere in this plan.
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path], check=False)


def load_results(results_path: Path) -> dict:
    if results_path.exists():
        return json.loads(results_path.read_text())
    return {"salt": random.randint(0, 2**31), "responses": {}}


def save_results(results_path: Path, results: dict) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def side_for(pair_id: str, salt: int) -> bool:
    """True => condition_a plays as '1'. Deterministic per (pair_id, salt), so a
    resumed session replays the same side without re-randomizing mid-pair."""
    r = random.Random(f"{salt}:{pair_id}")
    return r.random() < 0.5


def run_session(manifest_path: Path, results_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text())
    results = load_results(results_path)
    salt = results["salt"]

    remaining = [p for p in manifest if p["pair_id"] not in results["responses"]]
    if not remaining:
        print("All pairs in this manifest already have responses. Use --reveal to see the tally.")
        return

    print(f"{len(remaining)} of {len(manifest)} pairs remaining. Ctrl-C any time — progress is saved after each pair.\n")

    for pair in remaining:
        kind = pair.get("kind", "forced_choice")
        a_first = side_for(pair["pair_id"], salt)
        first, second = (pair["condition_a"], pair["condition_b"]) if a_first else (pair["condition_b"], pair["condition_a"])

        print(f"--- {pair['pair_id']} ({pair.get('category', '?')}) [{kind}] ---")
        input("Press Enter to play sample 1...")
        play(first["path"])
        input("Press Enter to play sample 2...")
        play(second["path"])

        response = {"side_a_first": a_first}

        if kind == "absolute_rating":
            for slot in ("1", "2"):
                while True:
                    raw = input(f"Naturalness rating for sample {slot} (1-5), or replay: ").strip().lower()
                    if raw == "replay":
                        play(first["path"] if slot == "1" else second["path"])
                        continue
                    if raw in ("1", "2", "3", "4", "5"):
                        break
                    print("Enter 1-5, or replay.")
                response[f"rating_{slot}"] = int(raw)
        elif kind == "positive_control":
            while True:
                choice = input("Did timbre/prosody move toward the speaker after hearing both? yes/no/replay: ").strip().lower()
                if choice == "replay":
                    play(first["path"])
                    play(second["path"])
                    continue
                if choice in ("yes", "no"):
                    break
                print("Enter yes, no, or replay.")
            response["moved"] = choice == "yes"
        else:
            while True:
                choice = input("Preference — 1 / 2 / tie / replay: ").strip().lower()
                if choice == "replay":
                    play(first["path"])
                    play(second["path"])
                    continue
                if choice in ("1", "2", "tie"):
                    break
                print("Enter 1, 2, tie, or replay.")
            response["choice"] = choice  # "1", "2", or "tie" — NOT resolved to a condition label yet

        response["note"] = input("Free-text note (optional): ").strip()

        results["responses"][pair["pair_id"]] = response
        save_results(results_path, results)
        print()

    print("Session complete. Run with --reveal to unblind and tabulate.")


def reveal(manifest_path: Path, results_path: Path) -> None:
    manifest = {p["pair_id"]: p for p in json.loads(manifest_path.read_text())}
    results = load_results(results_path)

    tally = {}
    ratings = {}
    control_counts = {}
    rows = []
    for pair_id, resp in results["responses"].items():
        pair = manifest[pair_id]
        kind = pair.get("kind", "forced_choice")
        a_first = resp["side_a_first"]
        category = pair.get("category", "?")
        a_label, b_label = pair["condition_a"]["label"], pair["condition_b"]["label"]

        if kind == "absolute_rating":
            label_1 = a_label if a_first else b_label
            label_2 = b_label if a_first else a_label
            rows.append({
                "pair_id": pair_id, "category": category, "kind": kind,
                "ratings": {label_1: resp["rating_1"], label_2: resp["rating_2"]},
                "note": resp["note"],
            })
            for label, val in ((label_1, resp["rating_1"]), (label_2, resp["rating_2"])):
                ratings.setdefault(label, []).append(val)
            continue

        if kind == "positive_control":
            rows.append({
                "pair_id": pair_id, "category": category, "kind": kind,
                "moved": resp["moved"], "note": resp["note"],
            })
            control_counts.setdefault("yes" if resp["moved"] else "no", 0)
            control_counts["yes" if resp["moved"] else "no"] += 1
            continue

        if resp["choice"] == "tie":
            winner = "tie"
        else:
            picked_first = resp["choice"] == "1"
            winner_is_a = picked_first == a_first
            winner = a_label if winner_is_a else b_label

        rows.append({
            "pair_id": pair_id,
            "category": category,
            "kind": kind,
            "condition_a": a_label,
            "condition_b": b_label,
            "winner": winner,
            "note": resp["note"],
        })
        key = (category, a_label, b_label)
        tally.setdefault(key, {"a": 0, "b": 0, "tie": 0})
        if winner == a_label:
            tally[key]["a"] += 1
        elif winner == b_label:
            tally[key]["b"] += 1
        else:
            tally[key]["tie"] += 1

    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print("\n--- Forced-choice tally ---")
    for (category, a_label, b_label), counts in tally.items():
        total = counts["a"] + counts["b"] + counts["tie"]
        print(f"[{category}] {a_label} vs {b_label}: {a_label}={counts['a']} {b_label}={counts['b']} tie={counts['tie']} (n={total})")

    if ratings:
        print("\n--- Naturalness ratings (absolute) ---")
        for label, vals in ratings.items():
            print(f"{label}: mean={sum(vals)/len(vals):.2f} n={len(vals)} values={vals}")

    if control_counts:
        print("\n--- Positive control (timbre/prosody moved toward speaker) ---")
        total = sum(control_counts.values())
        print(f"yes={control_counts.get('yes', 0)} no={control_counts.get('no', 0)} (n={total})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, help="Listening-set manifest (required unless --reveal-only on an already-resolved run)")
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--reveal", action="store_true", help="Unblind and tabulate an existing results file instead of running the session")
    args = ap.parse_args()

    if args.reveal:
        if not args.manifest:
            sys.exit("--reveal needs --manifest to resolve labels")
        reveal(args.manifest, args.results)
    else:
        if not args.manifest:
            sys.exit("--manifest is required to run a session")
        run_session(args.manifest, args.results)
