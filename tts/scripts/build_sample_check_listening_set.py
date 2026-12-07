#!/usr/bin/env python3
"""Listening set for U6's early-signal check on tranche A (step_0000100 LoRA
checkpoint vs. the Gate 0 baseline) — not the full Gate 1 threshold session,
just enough to decide whether tranche B is worth transcribing.

- Positive control (unconditioned pair): must be checked first — if timbre
  didn't move at all, the run is inconclusive by setup, not by result.
- Phonology set targets the /k/->[kx] vs "sch" confusion the owner flagged
  from the Gate 0 listening session.
"""
import json
from pathlib import Path

PHONOLOGY_IDS = ["002", "010", "016", "018", "037"]
POSITIVE_CONTROL_ID = "029"
SEED = "1234"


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
    categories = load_categories(Path("eval/test_sentences_gsw.txt"))
    pairs = []

    pairs.append({
        "pair_id": f"positive_control_{POSITIVE_CONTROL_ID}",
        "sentence_id": POSITIVE_CONTROL_ID,
        "category": categories[POSITIVE_CONTROL_ID],
        "condition_a": {"label": "base_unconditioned", "path": f"out/gate0/{POSITIVE_CONTROL_ID}_dialect_unconditioned_seed{SEED}.wav"},
        "condition_b": {"label": "lora_step100_unconditioned", "path": f"out/gate1/sample_check/{POSITIVE_CONTROL_ID}_dialect_unconditioned_seed{SEED}.wav"},
    })

    for sid in PHONOLOGY_IDS:
        pairs.append({
            "pair_id": f"phonology_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "condition_a": {"label": "base_incontext", "path": f"out/gate0/{sid}_dialect_incontext_dialect_seed{SEED}.wav"},
            "condition_b": {"label": "lora_step100_incontext", "path": f"out/gate1/sample_check/{sid}_dialect_incontext_dialect_seed{SEED}.wav"},
        })

    for p in pairs:
        for cond in ("condition_a", "condition_b"):
            if not Path(p[cond]["path"]).exists():
                raise FileNotFoundError(p[cond]["path"])

    out_path = Path("eval/listening_set_sample_check.json")
    out_path.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))
    print(f"{len(pairs)} pairs written to {out_path}")


if __name__ == "__main__":
    main()
