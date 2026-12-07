#!/usr/bin/env python3
"""Text normalization in front of the TTS (and on the training labels).

Rewrites digits, times, prices, dates, phone numbers, IDs, postcodes and codes
into Standard German words written the way the speaker says them. The voice
model then only has to dialectize words it knows ("halb acht" -> "halbi achti")
instead of inventing the "19.30 Uhr" -> "halbi achti" mapping itself.

Conventions are the owner's spoken forms (survey, 2026-11-07); every answer is a
case in self_test(). Summary:
  times     12-hour, never "Uhr": 14:00 -> zwei, 8:07 -> sieben nach acht,
            8:25 -> acht fünfundzwanzig, 19:30 -> halb acht, 8-17 Uhr -> von acht bis fünf
  prices    68.90 Franken / CHF 68.90 -> achtundsechzig Franken, neunzig Rappen
  phone     single digits grouped as written, comma pause per group; +41 -> plus vier eins
  IDs       digit by digit; >4 digits split evenly (6=3+3, 8=4+4, 9=3+3+3)
  dates     am 10. August -> am zehnten August; 10.08.2026 -> zehnter August, zweitausend sechsundzwanzig
  postcode  8180 Bülach -> acht eins acht null, Bülach
Defaults where no answer existed: other 4+-digit runs are read as grouped digits,
1-3 digit numbers as cardinals, a 4-digit number before a noun as a cardinal.

    python3 scripts/normalize_text.py --test
    python3 scripts/normalize_text.py --text "Um 19.30 Uhr kostet es CHF 68.90."
    python3 scripts/normalize_text.py --jsonl data/train.jsonl --out data/train.norm.jsonl
    python3 scripts/normalize_text.py --tsv eval/test_prompts.tsv --out eval/test_prompts.norm.tsv
"""
import argparse
import csv
import json
import re
import sys

DIGITS = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
ONES = DIGITS + ["zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn",
                 "siebzehn", "achtzehn", "neunzehn"]
TENS = [None, None, "zwanzig", "dreissig", "vierzig", "fünfzig", "sechzig", "siebzig",
        "achtzig", "neunzig"]
HOURS = ["zwölf"] + ONES[1:12]
MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August",
          "September", "Oktober", "November", "Dezember"]
CANTONS = "ZH|BE|LU|UR|SZ|OW|NW|GL|ZG|FR|SO|BS|BL|SH|AR|AI|SG|GR|AG|TG|TI|VD|VS|NE|GE|JU"
TLDS = {"ch": "C H", "de": "D E", "li": "L I", "at": "A T", "com": "com", "net": "net", "org": "org"}

# ordinal endings chosen by the word before the number
ORD_EN = {"am", "im", "zum", "zur", "vom", "beim", "dem", "den", "des", "einem", "einen",
          "ihrem", "ihren", "meinem", "meinen", "unserem", "unseren", "seinem", "bis", "ab",
          "seit", "per", "nach", "vor"}
ORD_E = {"der", "die", "das"}
ORD_ER = {"ein", "ihr", "mein", "unser", "sein", "kein"}
ORD_NOUNS = {"Stock", "Etage", "Obergeschoss", "Untergeschoss", "Klasse", "Mal", "Termin",
             "Stelle", "Platz", "Rang", "Mahnung", "Rate", "Quartal", "Woche", "Tag", "Anruf"}
FEM_WORDS = {"Person", "Frau", "Nacht", "Nummer", "Tür", "Zahl", "Uhr", "Rechnung"}


# ---------------------------------------------------------------- number words
def _lt100(n, final=True):
    if n < 20:
        return "ein" if n == 1 and not final else ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] if o == 0 else ("ein" if o == 1 else ONES[o]) + "und" + TENS[t]


def _lt1000(n, final=True):
    h, r = divmod(n, 100)
    s = ("" if h == 1 else _lt100(h, False)) + "hundert" if h else ""
    return s + (_lt100(r, final) if r else "")


def card(n):
    """Cardinal: 101 hunderteins, 1250 tausend zweihundertfünfzig, 10**6 eine Million."""
    if n == 0:
        return "null"
    parts = []
    mil, rest = divmod(n, 1_000_000)
    if mil:
        parts.append("eine Million" if mil == 1 else f"{_lt1000(mil)} Millionen")
    th, r = divmod(rest, 1000)
    if th:
        parts.append(("" if th == 1 else _lt1000(th, False)) + "tausend")
    if r:
        parts.append(_lt1000(r))
    return " ".join(parts)


def ein(n):
    return "ein" if n == 1 else card(n)


def year(n):
    if 1100 <= n < 2000:
        h, r = divmod(n, 100)
        return _lt100(h) + "hundert" + (f" {_lt100(r)}" if r else "")
    return card(n)


def ordinal(n, ending):
    stem = {1: "erst", 3: "dritt", 7: "siebt", 8: "acht"}.get(n)
    if stem is None:
        stem = card(n).replace(" ", "") + ("t" if n < 20 else "st")
    return stem + ending


def digits(s):
    return " ".join(DIGITS[int(c)] for c in s)


def grouped(s):
    """Digit by digit; over 4 digits split evenly, larger groups first, comma pause."""
    if len(s) <= 4:
        return digits(s)
    k = -(-len(s) // 4)
    base, extra = divmod(len(s), k)
    out, i = [], 0
    for size in [base + 1] * extra + [base] * (k - extra):
        out.append(digits(s[i:i + size]))
        i += size
    return ", ".join(out)


def decimal(i, d):
    return f"{card(int(i))} Komma {digits(d)}" if d else card(int(i))


def letters(s):
    return " ".join(s)


def to_int(s):
    return int(re.sub(r"['’]", "", s))


def prev_word(s, i):
    m = re.search(r"(\S+)\s*$", s[:i])
    return m.group(1).strip(",.;:!?()").lower() if m else ""


def ord_ending(prev):
    return "en" if prev in ORD_EN else "e" if prev in ORD_E else "er"


# ---------------------------------------------------------------- times
def say_time(h, m=0):
    if h > 24 or m > 59:
        return None
    this, nxt = HOURS[h % 12], HOURS[(h + 1) % 12]
    if m == 0:
        return this
    if m == 15:
        return f"Viertel nach {this}"
    if m == 30:
        return f"halb {nxt}"
    if m == 45:
        return f"Viertel vor {nxt}"
    if m <= 20:
        return f"{card(m)} nach {this}"
    if m in (40, 50, 55) or m > 50:
        return f"{card(60 - m)} vor {nxt}"
    return f"{this} {card(m)}"  # 8:25 acht fünfundzwanzig, 8:43 acht dreiundvierzig


def _t(h, m):
    return say_time(int(h), int(m) if m else 0)


# ---------------------------------------------------------------- rules
NUM = r"\d{1,3}(?:['’]\d{3})+|\d+"
AMT = rf"({NUM})(?:[.,](\d{{2}}|[–-]{{1,2}}))?"
T = r"(\d{1,2})(?:[.:](\d{2}))?"

EMAIL_RE = re.compile(r"\b([\w.+-]+)@([\w-]+(?:\.[\w-]+)+)\b")
URL_RE = re.compile(r"\b(?:https?://)?(www\.[\w-]+(?:\.[\w-]+)+)\b")
PHONE_RE = re.compile(r"(?<![\w+'’])("
                      r"(?:\+|00)\d{2} (?:\(0\))?\d{2}(?: \d{2,3}){3}"
                      r"|0\d{2}(?:[ /.\-]\d{2,3}){3}"
                      r"|0[89]\d{2} \d{3} \d{3}"
                      r"|0\d{9})(?!\d)")
UNIT_RE = re.compile(r"(?<=\d)\s*(km|kg)\b")
PCT_RE = re.compile(r"(?<![\d.])(\d+)(?:[.,](\d+))?\s*(?:%|Prozent\b)")
HALF_RE = re.compile(r"(?<![\d.])(\d+)[.,]5 (?!Prozent)([A-ZÄÖÜ]\w*)")  # 2.5 Zimmer, 1.5 Stunden
RANGE_UHR_RE = re.compile(rf"\b(?:(von|zwischen)\s+)?{T}\s*(?:–|-|bis|und)\s*{T}\s*(?:Uhr\b|h\b)")
RANGE_COLON_RE = re.compile(r"\b(?:(von|zwischen)\s+)?(\d{1,2}):(\d{2})\s*(?:–|-|bis|und)\s*(\d{1,2}):(\d{2})\b")
TIME_UHR_RE = re.compile(rf"\b{T}\s*Uhr\b")
TIME_H_RE = re.compile(rf"\b{T}h\b")
TIME_COLON_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
TIME_UM_RE = re.compile(r"\bum (\d{1,2})\.(\d{2})(?!\d|\.\d|\s*(?:Franken|CHF))")
DATE_RE = re.compile(r"(?<![\d.'’])(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2}(?!\d))?")
YEAR_RE = re.compile(rf"\b(Jahr|Jahre|Jahres|Jahrgang|seit|im|bis|ab|von|Ende|Anfang|Mitte|"
                     rf"Frühling|Sommer|Herbst|Winter|{'|'.join(MONTHS)})\s+((?:19|20)\d{{2}})\b")
ORD_RE = re.compile(r"(?<![\d.'’])(\d{1,2})\.(?=\s+(\S+)(?:\s+(\S+))?)")
PLATE_RE = re.compile(rf"\b({CANTONS}) ?(\d{{3}} \d{{3}}|\d{{1,6}})\b")
LID_RE = re.compile(r"\b([A-Z]{1,4})-(\d+(?:-\d+)*)\b|\b([A-Z]{1,3})(\d{3,})\b")
SPACED_RE = re.compile(r"(?<![\d'’.,])\d{2,4}(?: \d{2,4})+(?![\d'’])")
PLZ_RE = re.compile(r"(?<![\d'’])([1-9]\d{3}) (?=[A-ZÄÖÜ][a-zäöü-]+(?:[.,;!?]|$))")
THOUS_RE = re.compile(r"(?<![\d'’])\d{1,3}(?:['’]\d{3})+(?![\d'’])")
DEC_RE = re.compile(r"(?<![\d.'’])(\d+)[.,](\d+)(?!\d|\.\d)")
NRANGE_RE = re.compile(r"(?<![\d.'’-])(\d{1,3}) ?(?:[–-]|bis) ?(\d{1,3})(?![\d.'’-])")
HOUSE_RE = re.compile(r"(?<![\d'’])(\d{1,3})([a-z])\b")
QTY4_RE = re.compile(r"(?<![\d'’])([1-9]\d{3})(?= [A-ZÄÖÜ][a-zäöü])")
LONG_RE = re.compile(r"(?<![\d'’])(?:0\d+|\d{4,})(?![\d'’])")
ONE_RE = re.compile(r"(?<![\d'’.,])1(?= ([A-ZÄÖÜ]\w*))")
SMALL_RE = re.compile(r"(?<![\d'’])\d{1,3}(?![\d'’])")


def _email(mo):
    local = re.sub(r"\d+", lambda d: f" {digits(d.group())} ", mo.group(1))
    local = local.replace(".", " Punkt ").replace("-", " Strich ").replace("_", " Unterstrich ")
    *host, tld = mo.group(2).split(".")
    return f"{local} ät {' Punkt '.join(host)} Punkt {TLDS.get(tld.lower(), tld)}"


def _url(mo):
    *host, tld = mo.group(1).split(".")
    host = ["w w w" if h == "www" else h for h in host]
    return f"{' Punkt '.join(host)} Punkt {TLDS.get(tld.lower(), tld)}"


def _phone(mo):
    s = mo.group(1).replace("(0)", "")
    groups = [g for g in re.split(r"[ /.\-]+", s) if g]
    if len(groups) == 1 and len(s) == 10:  # 0441234567 -> 044 123 45 67
        groups = [s[:3], s[3:6], s[6:8], s[8:]]
    out = []
    for i, g in enumerate(groups):
        if g.startswith("+") or (i == 0 and g.startswith("00") and len(g) == 4):
            out.append("plus " + digits(g.lstrip("+")[-2:]))
        elif i == 0 and len(g) == 4 and g[0] == "0" and g.endswith("00"):
            out.append("null " + card(int(g[1:])))  # 0800 null achthundert
        else:
            out.append(digits(g))
    return ", ".join(out)


def _money(big, small):
    def sub(mo):
        fr = to_int(mo.group(1))
        rp = int(mo.group(2)) if mo.group(2) and mo.group(2).isdigit() else 0
        parts = []
        if fr or not rp:
            parts.append(f"{ein(fr)} {big}")
        if rp:
            parts.append(f"{ein(rp)} {small}")
        return ", ".join(parts)
    return sub


MONEY = [
    (re.compile(rf"(?:CHF|SFr\.|Fr\.) ?{AMT}"), _money("Franken", "Rappen")),
    (re.compile(rf"(?<![\d'’.]){AMT} ?(?:Franken|CHF|Fr\.)"), _money("Franken", "Rappen")),
    (re.compile(rf"(?:EUR|€) ?{AMT}"), _money("Euro", "Cent")),
    (re.compile(rf"(?<![\d'’.]){AMT} ?(?:Euro|EUR|€)"), _money("Euro", "Cent")),
]


def _half(mo):
    n = int(mo.group(1))
    return f"{'anderthalb' if n == 1 else card(n) + 'einhalb'} {mo.group(2)}"


def _range(mo):
    a, b = _t(mo.group(2), mo.group(3)), _t(mo.group(4), mo.group(5))
    if not (a and b):
        return mo.group(0)
    return f"zwischen {a} und {b}" if mo.group(1) == "zwischen" else f"von {a} bis {b}"


def _time(mo):
    return _t(mo.group(1), mo.group(2)) or mo.group(0)


def _date(mo):
    d, m, y = int(mo.group(1)), int(mo.group(2)), mo.group(3)
    if not (1 <= d <= 31 and 1 <= m <= 12):
        return mo.group(0)
    s = f"{ordinal(d, ord_ending(prev_word(mo.string, mo.start())))} {MONTHS[m - 1]}"
    if y:
        yy = int(y)
        if len(y) == 2:
            yy += 2000 if yy < 50 else 1900
        return f"{s}, {year(yy)}"
    rest = mo.string[mo.end():]
    return s + "." if re.match(r"\s*$|\s+[A-ZÄÖÜ]", rest) else s  # the dot also ended the sentence


def _year(mo):
    sep = ", " if mo.group(1) in MONTHS else " "
    return f"{mo.group(1)}{sep}{year(int(mo.group(2)))}"


def _ord(mo):
    n, nxt, after = int(mo.group(1)), mo.group(2).strip(",.;:!?"), mo.group(3) or ""
    prev = prev_word(mo.string, mo.start())
    ok = (nxt in MONTHS or nxt in ORD_NOUNS
          or (nxt in ("bis", "und", "–", "-") and after[:1].isdigit())
          or (prev in ORD_EN | ORD_E | ORD_ER and nxt[:1].isupper()))
    return ordinal(n, ord_ending(prev)) if ok and n >= 1 else mo.group(0)


def _plate(mo):
    nums = mo.group(2)
    return f"{letters(mo.group(1))} " + (", ".join(digits(g) for g in nums.split()) if " " in nums else grouped(nums))


def _lid(mo):
    if mo.group(1):
        return f"{letters(mo.group(1))} " + ", ".join(grouped(p) for p in mo.group(2).split("-"))
    return f"{letters(mo.group(3))} {grouped(mo.group(4))}"


def _one(mo):
    noun = mo.group(1)
    fem = noun in FEM_WORDS or noun.endswith(("ung", "heit", "keit", "schaft", "ion", "tät", "e", "ei"))
    return "eine" if fem else "ein"


RULES = [
    (UNIT_RE, lambda mo: {"km": " Kilometer", "kg": " Kilogramm"}[mo.group(1)]),
    (EMAIL_RE, _email),
    (URL_RE, _url),
    (PHONE_RE, _phone),
    *MONEY,
    (PCT_RE, lambda mo: f"{decimal(mo.group(1), mo.group(2))} Prozent"),
    (HALF_RE, _half),
    (RANGE_UHR_RE, _range),
    (RANGE_COLON_RE, _range),
    (TIME_UHR_RE, _time),
    (TIME_H_RE, _time),
    (TIME_COLON_RE, _time),
    (TIME_UM_RE, lambda mo: "um " + (_t(mo.group(1), mo.group(2)) or mo.group(0)[3:])),
    (DATE_RE, _date),
    (YEAR_RE, _year),
    (ORD_RE, _ord),
    (PLATE_RE, _plate),
    (LID_RE, _lid),
    (SPACED_RE, lambda mo: ", ".join(digits(g) for g in mo.group(0).split())),
    (PLZ_RE, lambda mo: digits(mo.group(1)) + ", "),
    (THOUS_RE, lambda mo: card(to_int(mo.group(0)))),
    (DEC_RE, lambda mo: decimal(mo.group(1), mo.group(2))),
    (NRANGE_RE, lambda mo: f"{ein(int(mo.group(1)))} bis {card(int(mo.group(2)))}"),
    (HOUSE_RE, lambda mo: f"{card(int(mo.group(1)))} {mo.group(2)}"),
    (QTY4_RE, lambda mo: card(int(mo.group(1)))),
    (LONG_RE, lambda mo: grouped(mo.group(0))),
    (ONE_RE, _one),
    (SMALL_RE, lambda mo: card(int(mo.group(0)))),
]


def normalize(text):
    for rx, fn in RULES:
        text = rx.sub(fn, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r",\s*([,.?!])", r"\1", text)
    return text.strip()


normalize_times = normalize  # old name, kept for callers


# ---------------------------------------------------------------- self-test
CASES = [
    # times (first six: the original time answers)
    ("19.30 Uhr", "halb acht"), ("09:10 Uhr", "zehn nach neun"), ("17.00 Uhr", "fünf"),
    ("12.45 Uhr", "Viertel vor eins"), ("05.15 Uhr", "Viertel nach fünf"),
    ("20.40 Uhr", "zwanzig vor neun"),
    ("14 Uhr", "zwei"), ("14:00", "zwei"), ("14h", "zwei"),
    ("8:05", "fünf nach acht"), ("8:07", "sieben nach acht"),
    ("8:25", "acht fünfundzwanzig"), ("8:35", "acht fünfunddreissig"),
    ("12:00", "zwölf"), ("0:30", "halb eins"),
    ("von 8 bis 12 Uhr", "von acht bis zwölf"), ("8–17 Uhr", "von acht bis fünf"),
    ("zwischen 8.30 und 9.00 Uhr", "zwischen halb neun und neun"),
    ("Wir öffnen um 14.30 wieder.", "Wir öffnen um halb drei wieder."),
    ("in 20 Minuten", "in zwanzig Minuten"), ("1.5 Stunden", "anderthalb Stunden"),
    ("eine halbe Stunde", "eine halbe Stunde"),
    # phone
    ("044 123 45 67", "null vier vier, eins zwei drei, vier fünf, sechs sieben"),
    ("000 456 78 90", "null null null, vier fünf sechs, sieben acht, neun null"),
    ("+41 00 123 45 67", "plus vier eins, null null, eins zwei drei, vier fünf, sechs sieben"),
    ("0800 123 456", "null achthundert, eins zwei drei, vier fünf sechs"),
    # IDs
    ("723991", "sieben zwei drei, neun neun eins"), ("013349", "null eins drei, drei vier neun"),
    ("1234", "eins zwei drei vier"), ("AB-1234", "A B eins zwei drei vier"),
    ("R-2026-0457", "R zwei null zwei sechs, null vier fünf sieben"),
    ("100045", "eins null null, null vier fünf"),
    ("12345678", "eins zwei drei vier, fünf sechs sieben acht"),
    ("123456789", "eins zwei drei, vier fünf sechs, sieben acht neun"),
    ("Ihre Kundennummer lautet also 723991, ist das korrekt?",
     "Ihre Kundennummer lautet also sieben zwei drei, neun neun eins, ist das korrekt?"),
    # prices
    ("68.90 Franken", "achtundsechzig Franken, neunzig Rappen"),
    ("CHF 68.90", "achtundsechzig Franken, neunzig Rappen"),
    ("Fr. 12.–", "zwölf Franken"), ("12.00 Franken", "zwölf Franken"),
    ("0.50 Franken", "fünfzig Rappen"),
    ("1'250 Franken", "tausend zweihundertfünfzig Franken"),
    ("1'250.50 Franken", "tausend zweihundertfünfzig Franken, fünfzig Rappen"),
    ("Das macht 68.90 Franken.", "Das macht achtundsechzig Franken, neunzig Rappen."),
    ("3.5 Prozent", "drei Komma fünf Prozent"), ("15%", "fünfzehn Prozent"),
    # dates
    ("am 10. August", "am zehnten August"), ("am 1. März", "am ersten März"),
    ("10.08.", "zehnter August."), ("Am 10.08. um 9 Uhr", "Am zehnten August um neun"),
    ("10.08.2026", "zehnter August, zweitausend sechsundzwanzig"),
    ("10.8.1985", "zehnter August, neunzehnhundert fünfundachtzig"),
    ("Montag, 3. November", "Montag, dritter November"),
    ("im Jahr 2026", "im Jahr zweitausend sechsundzwanzig"),
    ("im Jahr 1985", "im Jahr neunzehnhundert fünfundachtzig"),
    ("vom 3. bis 5. Mai", "vom dritten bis fünften Mai"),
    ("Sind Sie am 10. August geboren?", "Sind Sie am zehnten August geboren?"),
    # addresses
    ("8180 Bülach", "acht eins acht null, Bülach"),
    ("Bahnhofstrasse 86", "Bahnhofstrasse sechsundachtzig"),
    ("Gartenweg 12a", "Gartenweg zwölf a"), ("3. Stock", "dritter Stock"),
    ("im 3. Stock", "im dritten Stock"), ("Postfach 1234", "Postfach eins zwei drei vier"),
    ("Schulhausstrasse 8 in 8180 Bülach?", "Schulhausstrasse acht in acht eins acht null, Bülach?"),
    # plain numbers
    ("21", "einundzwanzig"), ("35", "fünfunddreissig"), ("99", "neunundneunzig"),
    ("101", "hunderteins"), ("250", "zweihundertfünfzig"),
    ("1'000", "tausend"), ("2'500", "zweitausend fünfhundert"), ("1'000'000", "eine Million"),
    ("2.5 km", "zweieinhalb Kilometer"),
    ("der 3. Termin", "der dritte Termin"), ("Ihr 2. Anruf", "Ihr zweiter Anruf"),
    ("2 Personen", "zwei Personen"), ("1 Person", "eine Person"), ("1 Termin", "ein Termin"),
    ("2-3 Tage", "zwei bis drei Tage"), ("in 1 bis 10 Tagen", "in ein bis zehn Tagen"),
    ("Die Wohnung hat 2.5 Zimmer.", "Die Wohnung hat zweieinhalb Zimmer."),
    # letters and codes
    ("ZH 123 456", "Z H eins zwei drei, vier fünf sechs"),
    ("anna.muster@example.com", "anna Punkt muster ät example Punkt com"),
    ("info@example.com", "info ät example Punkt C H"),
]


def self_test():
    bad = [(k, normalize(k), v) for k, v in CASES if normalize(k) != v]
    for k, got, want in bad:
        print(f"FAIL {k!r}\n   got  {got!r}\n   want {want!r}", file=sys.stderr)
    print(f"{len(CASES) - len(bad)}/{len(CASES)} ok")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--text")
    ap.add_argument("--tsv", help="prompts TSV with a 'text' column")
    ap.add_argument("--jsonl", help="training manifest with a 'text' field")
    ap.add_argument("--out")
    ap.add_argument("--only-changed", action="store_true")
    ap.add_argument("--show", type=int, default=0, help="print this many changed samples")
    args = ap.parse_args()
    if args.test:
        sys.exit(0 if self_test() else 1)
    if args.text:
        print(normalize(args.text))
        return
    if args.jsonl:
        with open(args.jsonl) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        with open(args.tsv) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    out, changed = [], []
    for r in rows:
        new = normalize(r["text"])
        if new != r["text"]:
            changed.append((r["text"], new))
        elif args.only_changed:
            continue
        out.append({**r, "text": new})
    if args.out:
        with open(args.out, "w", newline="") as f:
            if args.jsonl:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
            else:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
                w.writeheader()
                w.writerows(out)
    leftover = [r["text"] for r in out if re.search(r"\d", r["text"])]
    print(f"{len(rows)} rows, {len(changed)} changed, {len(leftover)} still contain digits"
          + (f" -> {args.out}" if args.out else ""))
    for old, new in changed[:args.show]:
        print(f"  {old}\n  -> {new}")
    for t in leftover[:10]:
        print(f"  DIGITS LEFT: {t}")


if __name__ == "__main__":
    main()
