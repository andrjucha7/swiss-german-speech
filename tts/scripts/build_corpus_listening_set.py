#!/usr/bin/env python3
"""Blind listening sets for the corpus LoRA (renders from generate_corpus_eval.py).

Two stages, on disjoint prompts so picking the checkpoint cannot bias the verdict:

  select  12 prompts (one per category where possible, seeded). Each prompt gives
          two absolute-rating items, (step1000, step2000) and (step2750, step3000),
          so every candidate gets a blind 1-5 rating on the same 12 sentences.
          Rate: "how natural Zurich German does this sound?"
  final   the other prompts: forced choice, --winner vs base ("which sounds more
          like natural Zurich German?"), plus anchor_check items pairing the real
          take with --winner. The real take should win nearly every anchor; if it
          does not, the session is not discriminating and the verdict is void.

Usage:
    python3 scripts/build_corpus_listening_set.py --stage select
    python3 eval/blind_listen.py --manifest eval/listening_set_corpus_select.json \
        --results eval/results/session_corpus_select.json
    python3 scripts/build_corpus_listening_set.py --stage final --winner step2000
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

CANDIDATE_PAIRS = [("step1000", "step2000"), ("step2750", "step3000")]
N_SELECT = 12
N_ANCHORS = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["select", "final", "timenorm", "normrun", "names"])
    ap.add_argument("--winner", help="final stage: the checkpoint label picked in stage select")
    ap.add_argument("--prompts", type=Path, default=Path("eval/test_prompts.tsv"))
    ap.add_argument("--renders", type=Path, default=Path("out/corpus_eval"))
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()

    with args.prompts.open() as f:
        prompts = list(csv.DictReader(f, delimiter="\t"))
    rng = random.Random(args.seed)
    by_cat = defaultdict(list)
    for p in prompts:
        by_cat[(p["set"], p["category"])].append(p)
    select = []
    for key in sorted(by_cat):
        select.append(rng.choice(by_cat[key]))
    rest = [p for p in prompts if p not in select]
    rng.shuffle(rest)
    select += rest[: max(0, N_SELECT - len(select))]
    select = select[:N_SELECT]
    select_ids = {p["id"] for p in select}
    final = [p for p in prompts if p["id"] not in select_ids]

    def render(label, pid):
        return {"label": label, "path": str(args.renders / label / f"{pid}.wav")}

    items = []
    if args.stage == "select":
        for p in select:
            for a, b in CANDIDATE_PAIRS:
                items.append({"pair_id": f"sel_{p['id']}_{a}_{b}", "sentence_id": p["id"],
                              "category": f"{p['set']}/{p['category']}", "kind": "absolute_rating",
                              "condition_a": render(a, p["id"]), "condition_b": render(b, p["id"])})
        rng.shuffle(items)
    elif args.stage == "timenorm":
        # same checkpoint, same seed: digit label ("19.30 Uhr") vs spoken-form label ("halb acht")
        with open("eval/time_test_prompts.tsv") as f:
            timed = list(csv.DictReader(f, delimiter="\t"))
        winner = args.winner or "step2000"
        for p in timed:
            items.append({"pair_id": f"time_{p['id']}", "sentence_id": p["id"], "category": "timenorm",
                          "kind": "forced_choice", "condition_a": render(winner, p["id"]),
                          "condition_b": render(f"{winner}_timenorm", p["id"])})
        rng.shuffle(items)
    elif args.stage == "normrun":
        # run 2 (trained on normalized labels) vs run 1, both step2000, both reading normalized text.
        # All prompts whose text the normalizer changed, plus 10 unchanged ones as a general-quality check.
        with open("eval/test_prompts.tsv") as f:
            raw = {p["id"]: p["text"] for p in csv.DictReader(f, delimiter="\t")}
        changed = [p for p in prompts if raw.get(p["id"]) != p["text"]]
        same = [p for p in prompts if raw.get(p["id"]) == p["text"]]
        for p in changed + rng.sample(same, min(10, len(same))):
            cat = "normrun/numbers" if p in changed else "normrun/plain"
            items.append({"pair_id": f"norm_{p['id']}", "sentence_id": p["id"], "category": cat,
                          "kind": "forced_choice", "condition_a": render("step2000_normtext", p["id"]),
                          "condition_b": render("norm_step2000", p["id"])})
        rng.shuffle(items)
    elif args.stage == "names":
        # run 3 (+ targeted names/weekdays set) vs run 1, both step2000, on eval/names_weekdays_prompts.tsv.
        # Anchors: the real take vs run 3 on the held-out targeted prompts.
        with open("eval/names_weekdays_prompts.tsv") as f:
            nw = list(csv.DictReader(f, delimiter="\t"))
        for p in nw:
            items.append({"pair_id": f"names_{p['id']}", "sentence_id": p["id"], "category": f"names/{p['category']}",
                          "kind": "forced_choice", "condition_a": render("step2000_names", p["id"]),
                          "condition_b": render("tgt_step2000", p["id"])})
        for p in nw:
            if p["reference"]:
                items.append({"pair_id": f"anchor_{p['id']}", "sentence_id": p["id"], "category": "anchor_check",
                              "kind": "forced_choice", "condition_a": {"label": "real_take", "path": p["reference"]},
                              "condition_b": render("tgt_step2000", p["id"])})
        rng.shuffle(items)
    else:
        if not args.winner:
            ap.error("--stage final needs --winner")
        for p in final:
            items.append({"pair_id": f"fin_{p['id']}", "sentence_id": p["id"],
                          "category": f"{p['set']}/{p['category']}", "kind": "forced_choice",
                          "condition_a": render("base", p["id"]), "condition_b": render(args.winner, p["id"])})
        for p in rng.sample(final, N_ANCHORS):
            items.append({"pair_id": f"anchor_{p['id']}", "sentence_id": p["id"], "category": "anchor_check",
                          "kind": "forced_choice", "condition_a": {"label": "real_take", "path": p["reference"]},
                          "condition_b": render(args.winner, p["id"])})
        rng.shuffle(items)

    missing = [c["path"] for it in items for c in (it["condition_a"], it["condition_b"]) if not Path(c["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} missing files, e.g. {missing[:3]}")
    out = Path(f"eval/listening_set_corpus_{args.stage}.json")
    out.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"{len(items)} items -> {out}")


if __name__ == "__main__":
    main()
