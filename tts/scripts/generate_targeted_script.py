"""Write data/recording_script_targeted.txt: a short set aimed at names and weekdays.

Run 1 handles everyday sentences well, but names and weekdays are weak spots.
This set puts every weekday and each name in several sentence positions
(start, middle, end) and grammatical frames, so the LoRA sees how they sound
in dialect.

Edit PEOPLE / EXTRA_PLACES below to add the real names your agent must say,
then rerun:

    python3 scripts/generate_targeted_script.py

Deterministic (fixed seed), so rerunning without edits gives the same file.
"""
from __future__ import annotations

import random
from pathlib import Path

OUT = Path("data/recording_script_targeted.txt")
RNG = random.Random(20261110)

# (first name, surname, "f"/"m"). Mix of names already in the corpus and new
# ones: common Swiss surnames plus names of other origins heard on Swiss phones.
PEOPLE = [
    ("Andrea", "Meier", "f"), ("Peter", "Huber", "m"), ("Sandra", "Keller", "f"),
    ("Markus", "Weber", "m"), ("Urs", "Graf", "m"), ("Petra", "Lüthi", "f"),
    ("Beat", "Moser", "m"), ("Isabelle", "Marti", "f"),
    ("Reto", "Bösch", "m"), ("Corinne", "Schärer", "f"), ("Martin", "Kälin", "m"),
    ("Barbara", "Hürlimann", "f"), ("Lukas", "Wüthrich", "m"), ("Silvia", "Rüegg", "f"),
    ("Jürg", "Ammann", "m"), ("Esther", "Bühler", "f"), ("Adrian", "Egli", "m"),
    ("Franziska", "Gisler", "f"),
    ("Marco", "Rossi", "m"), ("Giulia", "Bernasconi", "f"), ("João", "Ferreira", "m"),
    ("Ana", "Pereira", "f"), ("Arben", "Hoxha", "m"), ("Elif", "Yilmaz", "f"),
    ("Milan", "Kovačević", "m"), ("Linh", "Nguyen", "f"),
]
DAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
DAYS_ADV = ["montags", "dienstags", "mittwochs", "donnerstags", "freitags", "samstags", "sonntags"]
TIMES = ["um 8 Uhr", "um halb 9", "um 10 Uhr", "um Viertel nach 11", "um 14 Uhr",
         "um halb 4", "um Viertel vor 5", "um 17 Uhr"]
PARTS = ["am Morgen", "am Vormittag", "am Nachmittag", "am Abend"]
EXTRA_PLACES: list[str] = []  # e.g. your business name, add if you like


def title(g: str) -> str:
    return "Frau" if g == "f" else "Herr"


def title_acc(g: str) -> str:
    return "Frau" if g == "f" else "Herrn"


# --- weekdays: each day in 6 frames (start, middle, end, adverb, contrast) ---
DAY_FRAMES = [
    "Am {d} haben wir leider geschlossen.",
    "Ich kann Ihnen einen Termin am {d} anbieten.",
    "Passt es Ihnen am {d}?",
    "Wir sind {a} von 8 bis 12 Uhr erreichbar.",
    "Der {d} ist schon ausgebucht, aber {n} hätte ich noch etwas frei.",
    "Dann sehen wir uns also am {d}.",
]

# --- day + time combinations ---
DAY_TIME_FRAMES = [
    "Ich habe Sie für {d} {t} eingetragen.",
    "Am {d} {p} wäre noch etwas frei.",
    "Geht es auch nächsten {d} {t}?",
]

# --- names: greeting, reference, addressing ---
NAME_FRAMES = [
    "Grüezi {T} {L}, schön, dass Sie anrufen.",
    "Darf ich kurz nachfragen, spreche ich mit {TA} {L}?",
    "Ich verbinde Sie gleich mit {TA} {L}.",
    "{T} {L} ist heute leider nicht im Büro.",
    "Ich habe hier {F} {L}, stimmt das so?",
    "Danke vielmals, {T} {L}, und einen schönen Tag noch.",
    "Ich habe den Termin auf den Namen {F} {L} gespeichert.",
]

# --- name + weekday together (what the agent actually says) ---
COMBO_FRAMES = [
    "{T} {L}, Ihr Termin ist am {d} {t}.",
    "{TA} {L} erreichen Sie am {d} wieder.",
    "Am {d} ist {T} {L} den ganzen Tag da.",
]


def build() -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for i, d in enumerate(DAYS):
        nxt = DAYS[(i + 1) % 7]
        for f in DAY_FRAMES:
            lines.append(("weekday", f.format(d=d, a=DAYS_ADV[i], n=f"am {nxt}")))
    for d in DAYS:
        for f in DAY_TIME_FRAMES:
            lines.append(("weekday_time", f.format(d=d, t=RNG.choice(TIMES), p=RNG.choice(PARTS))))
    # every person gets 2 different frames; frames rotate so all are used evenly
    k = 0
    for first, last, g in PEOPLE:
        for _ in range(2):
            f = NAME_FRAMES[k % len(NAME_FRAMES)]
            k += 1
            lines.append(("name", f.format(T=title(g), TA=title_acc(g), L=last, F=first)))
    people = PEOPLE[:]
    RNG.shuffle(people)
    for j, (first, last, g) in enumerate(people[:14]):
        f = COMBO_FRAMES[j % len(COMBO_FRAMES)]
        lines.append(("name_weekday", f.format(T=title(g), TA=title_acc(g), L=last,
                                               d=DAYS[j % 7], t=RNG.choice(TIMES))))
    for place in EXTRA_PLACES:
        lines.append(("place", f"Grüezi, Sie sind bei {place} gelandet."))
        lines.append(("place", f"Ich bin von {place}, ich rufe wegen Ihrem Termin an."))
    return lines


def main() -> None:
    lines = build()
    header = [
        "# Recording script — targeted set: names and weekdays",
        "# STANDARD GERMAN prompts, formal Sie-register. Read each sentence aloud in",
        "# your natural Zurich dialect, the way you would say it on the phone.",
        "# Say names the way a Zurich caller would; weekdays in dialect (Zischtig, Dunschtig ...).",
        "# Generated by scripts/generate_targeted_script.py. Format: id|category|sentence",
        "",
    ]
    out = header + [f"{i:04d}|{c}|{s}" for i, (c, s) in enumerate(lines, 1)]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} sentences to {OUT}")


if __name__ == "__main__":
    main()
