#!/usr/bin/env python3
"""Eval prompts for run 3 (targeted names + weekdays): eval/names_weekdays_prompts.tsv.

Four groups, so the A/B shows where any gain comes from:
  heldout       the targeted takes held out of training (have real takes, used as anchors)
  weekday_new   every weekday in frames that never occur in the recording scripts
  name_seen     names that were recorded, in new frames
  name_unseen   names never recorded (does the gain generalize, or is it memorized?)

Text is passed through the inference normalizer (times, numbers) so both models
read exactly what they would read in production.

Usage:
    python3 scripts/build_names_eval_prompts.py --normalizer path/to/normalize_text.py
"""
import argparse
import csv
import importlib.util
from pathlib import Path

DAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
WEEKDAY_NEW = [
    "Bis {d} sollte alles erledigt sein.",
    "Ab nächstem {d} gelten neue Öffnungszeiten.",
]
NAME_NEW = [
    "{T} {L} hat heute Morgen schon angerufen.",
    "Können Sie {TA} {L} bitte ausrichten, dass das Paket da ist?",
    "Ich schaue kurz nach, ob {T} {L} am {d} Zeit hat.",
    "Der Rückruf von {TA} {L} kommt am {d} um 9 Uhr.",
]
SEEN = [("Hürlimann", "f"), ("Bösch", "m"), ("Wüthrich", "m"), ("Ferreira", "m"),
        ("Kovačević", "m"), ("Schärer", "f"), ("Yilmaz", "f"), ("Lüthi", "f")]
UNSEEN = [("Zürcher", "f"), ("Bachofner", "m"), ("Hasler", "f"), ("Wyss", "m"),
          ("Bianchi", "m"), ("Morina", "f"), ("Petrović", "m"), ("Costa", "f")]


def person(last, g):
    return {"T": "Frau" if g == "f" else "Herr", "TA": "Frau" if g == "f" else "Herrn", "L": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normalizer", type=Path, default=Path("scripts/normalize_text.py"))
    ap.add_argument("--test-prompts", type=Path, default=Path("eval/test_prompts.tsv"))
    ap.add_argument("--out", type=Path, default=Path("eval/names_weekdays_prompts.tsv"))
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("normalize_text", args.normalizer)
    norm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(norm)

    rows = []
    with args.test_prompts.open() as f:
        for p in csv.DictReader(f, delimiter="\t"):
            if p["set"] == "tgt":
                rows.append((p["id"], "heldout", p["text"], p["reference"]))
    k = 0
    for i, d in enumerate(DAYS):
        for f in WEEKDAY_NEW:
            k += 1
            rows.append((f"nw_wd{k:02d}", "weekday_new", f.format(d=d), ""))
    for group, people in (("name_seen", SEEN), ("name_unseen", UNSEEN)):
        for j, (last, g) in enumerate(people):
            f = NAME_NEW[j % len(NAME_NEW)]
            text = f.format(d=DAYS[(j * 3) % 7], **person(last, g))
            rows.append((f"nw_{group[5:]}{j + 1:02d}", group, text, ""))

    with args.out.open("w") as f:
        f.write("id\tset\tcategory\ttext\treference\n")
        for pid, cat, text, ref in rows:
            f.write(f"{pid}\tnw\t{cat}\t{norm.normalize(text)}\t{ref}\n")
    print(f"{len(rows)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
