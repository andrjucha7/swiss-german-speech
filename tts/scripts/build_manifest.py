#!/usr/bin/env python3
"""Build the VoxCPM training manifest from a transcription worksheet (U5).

Schema (examples/train_data_example.jsonl in the VoxCPM repo): `audio` and
`text` required, `duration` on every row (lets the loader skip re-probing
audio during filtering), no `speaker_id` field, `dataset_id` left at default.
`ref_audio` populated on ~40% of rows per KTD20 (conformance, not
load-bearing — preserves zero-shot cloning across speakers, out of scope here).

Runs the n-gram containment check (U5 step 9) against both test-sentence
files: exact-match will basically never fire on natural transcripts, but a
shared support phrase or number format might, and that's the realistic
contamination risk.
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path


def tokenize(text: str) -> list:
    return re.findall(r"[a-zA-ZäöüÄÖÜàéèêç']+", text.lower())


def ngrams(tokens: list, n: int) -> set:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def load_durations(manifest_csv: Path) -> dict:
    with manifest_csv.open() as f:
        return {r["path"]: float(r["duration_s"]) for r in csv.DictReader(f)}


def load_test_sentences(*paths: Path) -> list:
    out = []
    for p in paths:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            _, _, text = line.split("|", 2)
            out.append(text)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worksheet", nargs="+", type=Path, default=[Path("data/transcription_worksheet_trancheA.csv")])
    ap.add_argument("--clip-manifest", type=Path, default=Path("data/clip_review_manifest.csv"))
    ap.add_argument("--test-sentences", nargs="+", type=Path, default=[Path("eval/test_sentences_gsw.txt"), Path("eval/test_sentences_de.txt")])
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--tranche-name", default="train_40")
    ap.add_argument("--val-size", type=int, default=20)
    ap.add_argument("--fixed-val", type=Path, default=None, help="existing val.jsonl to reuse verbatim (KTD13) instead of drawing a fresh val split")
    ap.add_argument("--fractions", type=str, default=None, help="comma-separated fractions (e.g. 0.25,0.5) of the full train set to also emit as train_XX.jsonl, nested prefixes of the same shuffle order")
    ap.add_argument("--ref-audio-fill", type=float, default=0.4)
    ap.add_argument("--ngram-n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260818)
    args = ap.parse_args()

    durations = load_durations(args.clip_manifest)

    wrows = []
    for wpath in args.worksheet:
        with wpath.open() as f:
            wrows.extend(list(csv.DictReader(f)))

    kept = [r for r in wrows if not r["drop"] and r["transcript_dialect"].strip()]
    dropped_n = len(wrows) - len(kept)
    print(f"{len(kept)} clips kept, {dropped_n} dropped", file=sys.stderr)

    # n-gram containment check against both test-sentence files
    test_sentences = load_test_sentences(*args.test_sentences)
    test_ngrams = set()
    for s in test_sentences:
        test_ngrams |= ngrams(tokenize(s), args.ngram_n)

    flagged = []
    for r in kept:
        overlap = ngrams(tokenize(r["transcript_dialect"]), args.ngram_n) & test_ngrams
        if overlap:
            flagged.append((r["path"], overlap))
    if flagged:
        print(f"\n{len(flagged)} clips share a {args.ngram_n}-gram with a test sentence — review:", file=sys.stderr)
        for path, overlap in flagged:
            print(f"  {path}: {overlap}", file=sys.stderr)
    else:
        print(f"\nNo {args.ngram_n}-gram overlap between tranche transcripts and test sentences.", file=sys.stderr)

    r = random.Random(args.seed)

    if args.fixed_val:
        with args.fixed_val.open() as f:
            fixed_val_audio = {json.loads(line)["audio"] for line in f}
        # fixed_val entries are relative to out_dir (e.g. "clips/clip_0004.wav");
        # worksheet paths are relative to repo root (e.g. "data/clips/clip_0004.wav").
        fixed_val_paths = {str(args.out_dir / a) for a in fixed_val_audio}
        val_rows = [row for row in kept if row["path"] in fixed_val_paths]
        train_rows = [row for row in kept if row["path"] not in fixed_val_paths]
        missing = fixed_val_paths - {row["path"] for row in val_rows}
        if missing:
            print(f"WARNING: {len(missing)} fixed-val clips not found in this worksheet set: {missing}", file=sys.stderr)
        r.shuffle(train_rows)
    else:
        shuffled = kept[:]
        r.shuffle(shuffled)
        val_rows = shuffled[:args.val_size]
        train_rows = shuffled[args.val_size:]

    other_paths = [row["path"] for row in train_rows]
    ref_pool = {row["path"]: [p for p in other_paths if p != row["path"]] for row in train_rows}

    def rel(path: str) -> str:
        # VoxCPM's validator/loader resolves `audio`/`ref_audio` relative to the
        # manifest FILE's own directory, not the process cwd — write paths
        # relative to args.out_dir (where the .jsonl lands), not the repo root.
        return str(Path(path).relative_to(args.out_dir))

    def build_rows(rows: list, assign_ref: bool) -> list:
        out = []
        for row in rows:
            entry = {
                "audio": rel(row["path"]),
                "text": row["transcript_dialect"].strip(),
                "duration": durations[row["path"]],
            }
            out.append(entry)
        if assign_ref:
            n_ref = round(len(out) * args.ref_audio_fill)
            ref_indices = r.sample(range(len(out)), min(n_ref, len(out)))
            for i in ref_indices:
                path = rows[i]["path"]
                out[i]["ref_audio"] = rel(r.choice(ref_pool[path]))
        return out

    train_manifest = build_rows(train_rows, assign_ref=True)
    val_manifest = build_rows(val_rows, assign_ref=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def write_jsonl(path: Path, rows: list) -> None:
        with path.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / f"{args.tranche_name}.jsonl", train_manifest)
    write_jsonl(args.out_dir / "val.jsonl", val_manifest)

    if args.fractions:
        for frac_str in args.fractions.split(","):
            frac = float(frac_str)
            n = round(len(train_manifest) * frac)
            subset = train_manifest[:n]
            frac_name = f"train_{round(frac * 100)}.jsonl"
            write_jsonl(args.out_dir / frac_name, subset)
            print(f"{len(subset)} rows -> {frac_name} (fraction={frac})", file=sys.stderr)

    ref_fill_actual = sum(1 for e in train_manifest if "ref_audio" in e) / len(train_manifest)
    total_dur = sum(e["duration"] for e in train_manifest) + sum(e["duration"] for e in val_manifest)

    print(f"\n{len(train_manifest)} train rows -> {args.tranche_name}.jsonl", file=sys.stderr)
    print(f"{len(val_manifest)} val rows -> val.jsonl", file=sys.stderr)
    print(f"ref_audio fill rate: {ref_fill_actual:.1%}", file=sys.stderr)
    print(f"total duration (train+val): {total_dur:.1f}s ({total_dur/60:.1f} min)", file=sys.stderr)

    dialect_tags = {}
    for row in kept:
        dialect_tags[row["dialect_tag"]] = dialect_tags.get(row["dialect_tag"], 0) + 1
    print(f"dialect tag distribution: {dialect_tags}", file=sys.stderr)


if __name__ == "__main__":
    main()
