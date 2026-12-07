#!/usr/bin/env python3
"""Assemble the U7 Gate 1 blind listening set per eval/threshold.md's declared
composition: 20 phonology + 10 no_reference + 10 naturalness + 5 positive_control
= 45 items, plus 4 anchor_check validity items (not counted toward the threshold).

Base renders are copied by reference from the archived Gate 0 output (KTD15 — not
regenerated). Adapted renders come from the selected checkpoint's own generation
run (out/gate1/blind_set by default).
"""
import argparse
import json
from pathlib import Path

PHONOLOGY_IDS = [f"{i:03d}" for i in range(1, 21)]
NO_REFERENCE_IDS = ["021", "023", "028", "029", "030", "033", "035", "037", "038", "039"]
NATURALNESS_IDS = ["022", "023", "027", "031", "032", "033", "035", "037", "038", "040"]
POSITIVE_CONTROL_IDS = ["028", "029", "036", "037", "039"]
ANCHOR_IDS = ["003", "022", "031", "037"]


def load_categories(path: Path) -> dict:
    cats = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sid, category, _ = line.split("|", 2)
        cats[sid] = category
    return cats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0-dir", type=Path, default=Path("out/gate0"))
    ap.add_argument("--adapted-dir", type=Path, default=Path("out/gate1/blind_set"))
    ap.add_argument("--anchor-dir", type=Path, default=Path("data/reference"))
    ap.add_argument("--seed", default="1234")
    ap.add_argument("--adapted-label", default="lora_train100_step100")
    ap.add_argument("--out", type=Path, default=Path("eval/listening_set_gate1.json"))
    args = ap.parse_args()

    categories = load_categories(Path("eval/test_sentences_gsw.txt"))

    def base_incontext(sid: str) -> str:
        return str(args.gate0_dir / f"{sid}_dialect_incontext_dialect_seed{args.seed}.wav")

    def base_unconditioned(sid: str) -> str:
        return str(args.gate0_dir / f"{sid}_dialect_unconditioned_seed{args.seed}.wav")

    def adapted_incontext(sid: str) -> str:
        return str(args.adapted_dir / f"{sid}_dialect_incontext_dialect_seed{args.seed}.wav")

    def adapted_unconditioned(sid: str) -> str:
        return str(args.adapted_dir / f"{sid}_dialect_unconditioned_seed{args.seed}.wav")

    items = []

    # Positive control first (U7 step 6) — must pass before any negative decision.
    for sid in POSITIVE_CONTROL_IDS:
        items.append({
            "pair_id": f"gate1_positive_control_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "kind": "positive_control",
            "condition_a": {"label": "base_unconditioned", "path": base_unconditioned(sid)},
            "condition_b": {"label": f"{args.adapted_label}_unconditioned", "path": adapted_unconditioned(sid)},
        })

    # Anchors — session-validity check, not counted toward the 65% threshold.
    for sid in ANCHOR_IDS:
        items.append({
            "pair_id": f"gate1_anchor_check_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "kind": "forced_choice",
            "condition_a": {"label": "anchor_natural", "path": str(args.anchor_dir / f"anchor_{sid}.wav")},
            "condition_b": {"label": f"{args.adapted_label}_incontext", "path": adapted_incontext(sid)},
        })

    # Phonology — the pass/fail set (20 items, all of 001-020).
    for sid in PHONOLOGY_IDS:
        items.append({
            "pair_id": f"gate1_phonology_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "kind": "forced_choice",
            "condition_a": {"label": "base_incontext", "path": base_incontext(sid)},
            "condition_b": {"label": f"{args.adapted_label}_incontext", "path": adapted_incontext(sid)},
        })

    # No-reference arm — adaptation's effect independent of reference cloning.
    for sid in NO_REFERENCE_IDS:
        items.append({
            "pair_id": f"gate1_no_reference_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "kind": "forced_choice",
            "condition_a": {"label": "base_unconditioned", "path": base_unconditioned(sid)},
            "condition_b": {"label": f"{args.adapted_label}_unconditioned", "path": adapted_unconditioned(sid)},
        })

    # Naturalness — absolute rating on both, to catch regression.
    for sid in NATURALNESS_IDS:
        items.append({
            "pair_id": f"gate1_naturalness_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "kind": "absolute_rating",
            "condition_a": {"label": "base_incontext", "path": base_incontext(sid)},
            "condition_b": {"label": f"{args.adapted_label}_incontext", "path": adapted_incontext(sid)},
        })

    missing = []
    for item in items:
        for cond in ("condition_a", "condition_b"):
            if not Path(item[cond]["path"]).exists():
                missing.append(item[cond]["path"])
    if missing:
        raise FileNotFoundError(f"{len(missing)} referenced audio files missing:\n" + "\n".join(missing))

    scored = sum(1 for i in items if i["kind"] != "forced_choice" or "anchor" not in i["pair_id"])
    args.out.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"{len(items)} items written to {args.out} "
          f"({len(POSITIVE_CONTROL_IDS)} positive_control + {len(ANCHOR_IDS)} anchor_check + "
          f"{len(PHONOLOGY_IDS)} phonology + {len(NO_REFERENCE_IDS)} no_reference + "
          f"{len(NATURALNESS_IDS)} naturalness = {len(POSITIVE_CONTROL_IDS)+len(ANCHOR_IDS)+len(PHONOLOGY_IDS)+len(NO_REFERENCE_IDS)+len(NATURALNESS_IDS)})")


if __name__ == "__main__":
    main()
