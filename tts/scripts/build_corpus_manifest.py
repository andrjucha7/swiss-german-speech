#!/usr/bin/env python3
"""Build train/val/test manifests from the recorded corpus (data/corpus_clips.csv).

Label = the Standard German prompt the speaker read in Zurich dialect: this is
what the LLM sends at inference, so the model learns German text -> Zurich speech.

Splits are by sentence, stratified by (set, category), seeded:
  test  held out entirely. Its prompts are the eval inputs and its real takes
        are the natural-speech anchors in the blind listening test.
  val   used for val loss during training.
  train everything else.
Any prompt text that occurs more than once is kept in one split only, so an
exact test prompt is never in train.

Flagged clips (see prepare_corpus.py) are dropped from train only when the
flag says the audio may not match the label (rate_outlier, empty) or is damaged
(clipped). tight_start/tight_end/long_pause/quiet stay in, but are listed.

Containment: reports test prompts that share a 4-gram with train. On a
template-generated script that is expected (it is the deployment distribution);
the report gives the share of test prompts with NO overlap, the cleaner
generalization subset.

Writes data/{train,val,test}.jsonl (paths relative to data/) and
eval/test_prompts.tsv (id, set, category, text, reference take).
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

DROP_FLAGS = {"rate_outlier", "clipped", "empty"}


def tokenize(text):
    return re.findall(r"[0-9]+|[a-zA-ZäöüÄÖÜß']+", text.lower())


def ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=Path("data/corpus_clips.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--test-prompts", type=Path, default=Path("eval/test_prompts.tsv"))
    ap.add_argument("--test-frac", type=float, default=0.025)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--ref-audio-fill", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()

    with args.clips.open() as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(args.seed)

    # group identical prompt texts so a text lands in exactly one split
    by_text = defaultdict(list)
    for r in rows:
        by_text[r["text"].strip()].append(r)
    strata = defaultdict(list)
    for text, group in by_text.items():
        strata[(group[0]["set"], group[0]["category"])].append(group)

    split = {}
    for key in sorted(strata):
        groups = strata[key]
        rng.shuffle(groups)
        n_test = max(2, round(len(groups) * args.test_frac))
        n_val = max(1, round(len(groups) * args.val_frac))
        for i, g in enumerate(groups):
            s = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            for r in g:
                split[r["id"]] = s

    out = {"train": [], "val": [], "test": []}
    dropped = []
    for r in rows:
        flags = set(r["flags"].split())
        if any(c.isdigit() for c in r["text"]):
            flags.discard("rate_outlier")  # digit reading speed varies too much to judge
        if split[r["id"]] != "test" and flags & DROP_FLAGS:
            dropped.append(r)
            continue
        out[split[r["id"]]].append(r)

    def rel(p):
        return str(Path(p).relative_to(args.out_dir))

    def entries(rs, assign_ref):
        es = [{"audio": rel(r["path"]), "text": r["text"].strip(), "duration": float(r["duration"])} for r in rs]
        if assign_ref:
            pool = [e["audio"] for e in es]
            for i in rng.sample(range(len(es)), round(len(es) * args.ref_audio_fill)):
                choice = es[i]["audio"]
                while choice == es[i]["audio"]:
                    choice = rng.choice(pool)
                es[i]["ref_audio"] = choice
        return es

    for name in ("train", "val", "test"):
        es = entries(out[name], assign_ref=(name == "train"))
        rng.shuffle(es) if name == "train" else None
        with (args.out_dir / f"{name}.jsonl").open("w") as f:
            for e in es:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        h = sum(e["duration"] for e in es) / 3600
        print(f"{name:5s} {len(es):5d} clips  {h:.2f} h", file=sys.stderr)

    args.test_prompts.parent.mkdir(parents=True, exist_ok=True)
    with args.test_prompts.open("w") as f:
        f.write("id\tset\tcategory\ttext\treference\n")
        for r in sorted(out["test"], key=lambda r: r["id"]):
            f.write(f"{r['id']}\t{r['set']}\t{r['category']}\t{r['text'].strip()}\t{r['path']}\n")

    train_ng = set()
    for r in out["train"]:
        train_ng |= ngrams(tokenize(r["text"]), 4)
    clean = [r for r in out["test"] if not (ngrams(tokenize(r["text"]), 4) & train_ng)]
    print(f"\ndropped from train/val: {len(dropped)} "
          f"({', '.join(sorted({fl for r in dropped for fl in r['flags'].split()} & DROP_FLAGS)) or '-'})", file=sys.stderr)
    print(f"test prompts sharing no 4-gram with train: {len(clean)}/{len(out['test'])} "
          f"(by set: {dict((s, sum(1 for r in clean if r['set'] == s)) for s in ('base', 'dom'))})", file=sys.stderr)
    kept_flagged = [r for r in out["train"] if r["flags"]]
    print(f"kept-but-flagged train clips: {len(kept_flagged)}", file=sys.stderr)
    print(f"test prompts -> {args.test_prompts}", file=sys.stderr)


if __name__ == "__main__":
    main()
