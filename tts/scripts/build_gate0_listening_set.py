#!/usr/bin/env python3
"""Build eval/listening_set_gate0.json from the composition declared in
eval/threshold.md (gate0_convention, gate0_conditioning) — ids are copied
verbatim from that file, not recomputed here, since threshold.md is the
fixed-before-generation source of truth (KTD7)."""
import json
from pathlib import Path

GATE0_CONVENTION = "002,003,004,005,009,011,012,018,019,020,022,023,026,027,029,031,032,036,038,040".split(",")
GATE0_CONDITIONING = "003,004,010,020,021,022,029,030".split(",")

OUT_DIR = "out/gate0"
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

    for sid in GATE0_CONVENTION:
        pairs.append({
            "pair_id": f"gate0_convention_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "condition_a": {"label": "dialect_text", "path": f"{OUT_DIR}/{sid}_dialect_incontext_dialect_seed{SEED}.wav"},
            "condition_b": {"label": "standard_text", "path": f"{OUT_DIR}/{sid}_standard_incontext_dialect_seed{SEED}.wav"},
        })

    for sid in GATE0_CONDITIONING:
        pairs.append({
            "pair_id": f"gate0_conditioning_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "condition_a": {"label": "isolated_ref", "path": f"{OUT_DIR}/{sid}_dialect_isolated_seed{SEED}.wav"},
            "condition_b": {"label": "incontext_ref", "path": f"{OUT_DIR}/{sid}_dialect_incontext_dialect_seed{SEED}.wav"},
        })

    # Session-validity check (KTD8 / threshold.md "Anchors"): the recorded speaker's
    # own delivery vs. the best synthesized condition for that sentence. If an
    # anchor loses or ties, the session isn't discriminating and its results are
    # discarded per the Verification Contract — so these are inserted into every
    # session, not scored toward the 65% threshold.
    for sid in ("003", "022", "031", "037"):
        pairs.append({
            "pair_id": f"anchor_check_{sid}",
            "sentence_id": sid,
            "category": categories[sid],
            "condition_a": {"label": "anchor_natural", "path": f"data/reference/anchor_{sid}.wav"},
            "condition_b": {"label": "synth_incontext_dialect", "path": f"{OUT_DIR}/{sid}_dialect_incontext_dialect_seed{SEED}.wav"},
        })

    for p in pairs:
        for cond in ("condition_a", "condition_b"):
            if not Path(p[cond]["path"]).exists():
                raise FileNotFoundError(p[cond]["path"])

    out_path = Path("eval/listening_set_gate0.json")
    out_path.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))
    print(f"{len(pairs)} pairs written to {out_path}")


if __name__ == "__main__":
    main()
