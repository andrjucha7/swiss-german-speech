#!/usr/bin/env python3
"""Generate the base (~2hr) and domain (~5hr) recording scripts by expanding
hand-written sentence frames against fitted word banks.

Both scripts are STANDARD GERMAN prompts. The speaker reads German and says it in
natural Zurich dialect, so dialect features are targeted through German lexical
choice (Kind -> Chind, Haus -> Huus, das Kind -> S'Chind) rather than written out.
Nothing here is assistant-written dialect any more, which removes the correctness
risk the earlier version carried — but the sentences still want a read-through for
natural phrasing before recording.

Numbers appear as digits, matching what an LLM sends at inference time, with a
minority spelled out (de_int_word / de_price_word) so the model handles both
surfaces.

Every frame carries its own filler bank, chosen to fit that frame; frames are
drawn round-robin so a small bank cannot cap a category below its target.

Output: data/recording_script_base.txt, data/recording_script_domain.txt
Run: python3 scripts/generate_recording_script.py
"""
import itertools
import random
from pathlib import Path

RNG = random.Random(20260821)

# ---------------------------------------------------------------------------
# Shared word banks
#
# Everything here is Standard German: both recording scripts are German prompts
# now, so the old dialect number machinery (dialect cardinals, ordinals, the
# extrapolated füf+e+zwänzg linking pattern, dialect month and day names) is gone.
# That was the single largest correctness risk in this generator and it no longer
# exists — the speaker supplies the dialect.
# ---------------------------------------------------------------------------
NAMES = ["Andrea Meier", "Peter Huber", "Sandra Keller", "Markus Weber",
         "Nadine Steiner", "Thomas Frei", "Claudia Baumann", "Stefan Brunner",
         "Monika Zimmermann", "Daniel Widmer", "Karin Bachmann", "Urs Graf",
         "Nicole Suter", "Beat Moser", "Sabine Hofer", "Christian Vogel",
         "Petra Lüthi", "Roland Schneider", "Isabelle Marti", "Hans Gerber"]
LASTNAMES = [n.split()[1] for n in NAMES]


# Businesses and products carry grammatical gender, so every frame can take the
# case and preposition it needs. A single article-baked list produces
# "bei der Fitnessstudio Puls" and "zu dem Haarschnitt".
_BUSINESSES = [
    ("Coiffeuse Meier", "f"), ("Zahnarztpraxis Huber", "f"),
    ("Garage Schmid", "f"), ("Restaurant Sonnenblick", "n"),
    ("Coiffeur-Salon Vögeli", "m"), ("Blumenladen Flora", "m"),
    ("Apotheke Zentral", "f"), ("Velowerkstatt Frei", "f"),
    ("Möbelhaus Bachmann", "n"), ("Fitnessstudio Puls", "n"),
    ("Reinigungsfirma Glanz", "f"), ("Immobilienfirma Weber", "f"),
    ("Versicherungsbüro Keller", "n"), ("Bäckerei Suter", "f"),
    ("Tierarztpraxis Moser", "f"), ("Optiker Zimmermann", "m"),
    ("Malerfirma Widmer", "f"), ("Physiopraxis Graf", "f"),
    ("Treuhandbüro Vogel", "n"), ("Gärtnerei Lüthi", "f"),
    ("Elektrofirma Schneider", "f"), ("Sanitärfirma Marti", "f"),
    ("Küchenstudio Gerber", "n"), ("Autolackiererei Brunner", "f"),
    ("Confiserie Hofer", "f"), ("Reisebüro Baumann", "n"),
    ("Praxis für Physiotherapie", "f"), ("Hotel Rössli", "n"),
    ("Bäckerei Steiner", "f"), ("Metzgerei Frei", "f"),
]

# Products also carry a "kind", so a frame only draws products it makes sense for:
#   apt = appointment/booking, ord = goods order, svc = quotable job, sub = recurring
_PRODUCTS = [
    ("Haarschnitt", "m", "apt"), ("Zahnreinigung", "f", "apt"),
    ("Tischreservation", "f", "apt"), ("Impfung", "f", "apt"),
    ("Massage", "f", "apt"), ("Hotelbuchung", "f", "apt"),
    ("Ferienreise", "f", "apt"), ("Steuererklärung", "f", "apt"),
    ("Terminverschiebung", "f", "apt"),
    ("Blumenstrauss", "m", "ord"), ("Medikament", "n", "ord"),
    ("Sofa", "n", "ord"), ("Gipfeli-Bestellung", "f", "ord"),
    ("Brille", "f", "ord"), ("Pralinen-Bestellung", "f", "ord"),
    ("Backwaren-Bestellung", "f", "ord"), ("Metzgerei-Bestellung", "f", "ord"),
    ("Ölwechsel", "m", "svc"), ("Veloservice", "m", "svc"),
    ("Wohnungsreinigung", "f", "svc"), ("Elektro-Reparatur", "f", "svc"),
    ("Sanitär-Notfall", "m", "svc"), ("Küchenumbau", "m", "svc"),
    ("Autolackierung", "f", "svc"), ("Gartenpflege", "f", "svc"),
    ("Offerte für die Wandfarbe", "f", "svc"),
    ("Fitness-Abo", "n", "sub"), ("Wohnungsversicherung", "f", "sub"),
    ("Physiotherapie", "f", "sub"),
]

_NOM = {"m": "der", "f": "die", "n": "das"}
_ACC = {"m": "den", "f": "die", "n": "das"}
_DAT = {"m": "dem", "f": "der", "n": "dem"}
_BEI = {"m": "beim", "f": "bei der", "n": "beim"}
_ZU = {"m": "zum", "f": "zur", "n": "zum"}
_VON = {"m": "vom", "f": "von der", "n": "vom"}


def _forms(table, art, kinds=None):
    return [f"{art[row[1]]} {row[0]}" for row in table
            if kinds is None or row[2] in kinds]


BUSINESSES_NOM = _forms(_BUSINESSES, _NOM)
BUSINESSES_ACC = _forms(_BUSINESSES, _ACC)
BUSINESSES_DAT = _forms(_BUSINESSES, _DAT)
BUSINESSES_BEI = _forms(_BUSINESSES, _BEI)
BUSINESSES_VON = _forms(_BUSINESSES, _VON)

PRODUCTS_NOM = _forms(_PRODUCTS, _NOM)
PRODUCTS_ACC = _forms(_PRODUCTS, _ACC)
PRODUCTS_DAT = _forms(_PRODUCTS, _DAT)
PRODUCTS_ZU = _forms(_PRODUCTS, _ZU)
PRODUCTS_BEI = _forms(_PRODUCTS, _BEI)

# Kind-restricted views, so no frame offers instalments on a box of pralines.
ORDERS_NOM = _forms(_PRODUCTS, _NOM, {"ord"})
ORDERS_ACC = _forms(_PRODUCTS, _ACC, {"ord"})
BOOKINGS_ACC = _forms(_PRODUCTS, _ACC, {"apt"})
JOBS_ACC = _forms(_PRODUCTS, _ACC, {"svc"})
JOBS_NOM = _forms(_PRODUCTS, _NOM, {"svc"})
RECURRING_ACC = _forms(_PRODUCTS, _ACC, {"sub"})
RECURRING_BEI = _forms(_PRODUCTS, _BEI, {"sub", "svc"})


# ---------------------------------------------------------------------------
# Generic expansion helpers
# ---------------------------------------------------------------------------

def expand(templates_with_banks: list, target: int) -> list:
    """templates_with_banks: list of (template_str, [bank1, bank2, ...] or callables).
    Each bank entry is either a list (sampled) or a zero-arg callable (called fresh
    each time, e.g. for random numbers/phone strings). Templates with no banks are
    fixed hand-written sentences and are included once each, not multiplied.

    Templates are drawn round-robin rather than given an equal fixed quota, so a
    template with a small bank cannot cap the category below its target — the
    templates that still have unused combinations take up the slack."""
    fixed = [t for t, banks in templates_with_banks if not banks]
    templated = [(t, banks) for t, banks in templates_with_banks if banks]

    out = list(dict.fromkeys(fixed))
    seen = set(out)

    # [template, banks, product-or-None, cursor]. product is None when the template
    # has only callables, which can be sampled indefinitely.
    pools = []
    for template, banks in templated:
        list_banks = [b for b in banks if isinstance(b, list)]
        if list_banks:
            product = list(itertools.product(*list_banks))
            RNG.shuffle(product)
        else:
            product = None
        pools.append([template, banks, product, 0])

    progress = True
    while len(out) < target and progress:
        progress = False
        for entry in pools:
            if len(out) >= target:
                break
            template, banks, product, pos = entry
            if product is not None:
                if pos >= len(product):
                    continue
                combo = list(product[pos])
            else:
                if pos >= target:  # bound the callable-only templates
                    continue
                combo = []
            entry[3] = pos + 1
            progress = True

            filled, ci = [], 0
            for b in banks:
                if isinstance(b, list):
                    filled.append(combo[ci]); ci += 1
                else:
                    filled.append(b())
            s = template.format(*filled)
            s = s[0].upper() + s[1:]  # banks are lowercase for mid-sentence use
            if s not in seen:
                seen.add(s)
                out.append(s)

    RNG.shuffle(out)
    return out[:target]


def write_script(path: Path, header: str, sections: list) -> int:
    lines = [header, ""]
    idx = 1
    total = 0
    for category, sentences in sections:
        lines.append(f"# --- {category} ({len(sentences)}) ---")
        for s in sentences:
            lines.append(f"{idx:04d}|{category}|{s}")
            idx += 1
            total += 1
        lines.append("")
    path.write_text("\n".join(lines))
    return total


# ---------------------------------------------------------------------------
# BASE set templates — Standard German prompts
#
# The speaker reads Standard German and says it in natural Zurich dialect, so a
# dialect feature is targeted through DE *lexical choice*: sentences dense in
# words whose Zurich realisation carries the feature (Kind -> Chind, Haus -> Huus,
# das Kind -> S'Chind). Nothing below is written in dialect — the speaker supplies
# that, which also removes the largest correctness risk from the old script.
#
# Every frame carries its own filler bank, chosen to fit that frame. The previous
# version crossed one subject bank against unrelated predicates, which is how
# "Sis Chnopfloch isch hüt scho früeh ufgstande" got in.
#
# Numbers appear as DIGITS, not spelled out: production input comes from an LLM
# and will contain digits, so the prompt should too. Swiss Standard German
# conventions throughout (ss not ß, Velo, Billett, parkieren).
# ---------------------------------------------------------------------------

DE_MONTHS = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
             "August", "September", "Oktober", "November", "Dezember"]
DE_DAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag",
           "Samstag", "Sonntag"]
DE_STREETS = ["Bahnhofstrasse", "Seestrasse", "Wiesenstrasse", "Dorfstrasse",
              "Kirchgasse", "Hauptstrasse", "Gartenweg", "Bergstrasse",
              "Poststrasse", "Schulhausstrasse", "Industriestrasse",
              "Zürichstrasse", "Feldstrasse", "Rosenweg", "Lindenstrasse"]
DE_TOWNS = ["Zürich", "Winterthur", "Uster", "Rapperswil", "Horgen", "Wetzikon",
            "Dietikon", "Baar", "Zug", "Wallisellen", "Kloten", "Dübendorf",
            "Wädenswil", "Thalwil", "Bülach"]


def de_date() -> str:
    return f"{RNG.randint(1, 28)}. {RNG.choice(DE_MONTHS)}"


def de_time(lo: int = 8, hi: int = 19) -> str:
    return f"{RNG.randint(lo, hi)}.{RNG.choice([0, 15, 30, 45]):02d} Uhr"


def de_time_between(lo: int, hi: int):
    """Bounded clock times, so a frame cannot close a shop at 7.45 Uhr."""
    return lambda: de_time(lo, hi)


def de_price(lo=10, hi=950) -> str:
    n = RNG.randint(lo, hi)
    r = RNG.choice([0, 0, 0, 20, 50, 80, 90])
    return f"{n}.{r:02d} Franken" if r else f"{n} Franken"


def de_phone() -> str:
    # Public copy: numbers start with "000", which no Swiss number does, so a generated line can
    # never be someone's real number. The private corpus used realistic 07x mobile prefixes.
    return (f"000 {RNG.randint(200, 999)} "
            f"{RNG.randint(10, 99)} {RNG.randint(10, 99)}")


def de_plz() -> str:
    return str(RNG.randint(1000, 9600))


def de_digits(n: int) -> str:
    return "".join(str(RNG.randint(0, 9)) for _ in range(n))


def de_int(lo: int, hi: int):
    return lambda: str(RNG.randint(lo, hi))


# Spelled-out German numbers. Digits are the default (that is what an LLM sends),
# but a minority of prompts use words so the model handles both surfaces — LLMs do
# sometimes write "in zwei bis drei Tagen".
_DE_ONES = ["null", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben",
            "acht", "neun", "zehn", "elf", "zwölf", "dreizehn", "vierzehn",
            "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
_DE_TENS = {20: "zwanzig", 30: "dreissig", 40: "vierzig", 50: "fünfzig",
            60: "sechzig", 70: "siebzig", 80: "achtzig", 90: "neunzig"}


def de_words(n: int) -> str:
    """German number words, Swiss spelling (dreissig, not dreißig)."""
    if n == 1:
        return "eins"                      # standalone; compounds use "ein"
    if n < 20:
        return _DE_ONES[n]
    if n < 100:
        tens, ones = (n // 10) * 10, n % 10
        return _DE_TENS[tens] if ones == 0 else f"{_DE_ONES[ones]}und{_DE_TENS[tens]}"
    hundreds, rem = n // 100, n % 100
    word = ("hundert" if hundreds == 1 else f"{_DE_ONES[hundreds]}hundert")
    return word if rem == 0 else word + de_words(rem)


def de_int_word(lo: int, hi: int):
    return lambda: de_words(RNG.randint(lo, hi))


def de_price_word(lo=10, hi=400):
    return lambda: f"{de_words(RNG.randint(lo, hi))} Franken"


# Pre-paired alternatives, so a frame can never produce "am Montag oder am Montag".
DAY_PAIRS = [f"{a} oder am {b}" for a, b in itertools.permutations(DE_DAYS, 2)]

base_sections = {}

# ---------------------------------------------------------------------------
# chshift — Standard German /k/ that becomes [x] / [kx] in Zurich German:
# Kind, Küche, Kuchen, Katze, kalt, kurz, kaufen, kommen, Kleider, Knopf,
# Kessel, Käse, Keller, Kette, Korb, Kissen, Kappe, Knie, Kunde, klein, krank.
# ---------------------------------------------------------------------------
CH_TASK = [                      # infinitive phrases; all fit "kurz {}" frames
    "die Küche aufräumen",
    "das Kind abholen",
    "den Küchenschrank aufmachen",
    "einen Kuchen backen",
    "die Katze füttern",
    "die Kleider zusammenlegen",
    "den Kessel aufsetzen",
    "die Kette am Velo richten",
    "den Korb in den Keller tragen",
    "die Kanne ausspülen",
    "den Käse in den Kühlschrank stellen",
    "die Karte für den Kunden schreiben",
    "das Kissen aus dem Kasten holen",
    "den Knopf an der Jacke annähen",
    "die Kerzen auf den Tisch stellen",
]
CH_KID = ["das Kind", "der Kleine", "meine Tochter", "mein Sohn",
          "das kleine Kind", "der Enkel"]
CH_CALLER = ["der Kunde", "der Nachbar", "mein Kollege", "die Kundin",
             "der Kollege aus der Kirchgasse"]
CH_PET = ["die Katze", "das Kaninchen", "der kleine Hund"]
CH_KITCHEN = ["der Kessel", "die Kanne", "der Korb", "der Käse", "der Kuchen"]
CH_ROOM = ["die Küche", "der Keller", "der Küchenschrank", "der Kasten"]
CH_GARMENT = ["meinem Hemd", "der Jacke", "dem Kleid", "dem Kragen", "der Kappe"]
CH_MISLAID = ["der Kessel", "die Kanne", "meine Kappe", "die Kette",
              "der Korb", "das Kissen", "die Karte"]

base_sections["chshift"] = expand([
    # --- hand-written, no banks -------------------------------------------
    ("Mir ist heute den ganzen Tag kalt gewesen.", []),
    ("Der Kuchen ist noch nicht ganz fertig.", []),
    ("Im Keller ist es auch im Sommer kalt.", []),
    ("Sie hat sich beim Spielen am Knie wehgetan.", []),
    ("Der Knopf an meinem Hemd ist abgegangen.", []),
    ("Wir kommen kurz vor zwei bei der Kirche vorbei.", []),
    ("Die Kette an meinem Velo ist gerissen.", []),
    ("Das kleine Kind ist heute krank und bleibt zu Hause.", []),
    ("Kannst du kurz den Küchenschrank aufmachen?", []),
    ("Der Käse muss noch in den Kühlschrank.", []),
    ("Wir haben den Korb in den Keller getragen.", []),
    ("Die Katze schläft schon wieder auf dem Sofa.", []),
    ("Der Kunde hat kurz vor Feierabend angerufen.", []),
    ("Ich habe die Karten in den Kasten gelegt.", []),
    ("Kannst du mir kurz mit dem Kind helfen?", []),
    ("Der Kessel steht noch auf dem Herd.", []),
    ("Sie hat eine Kappe und eine kurze Jacke angezogen.", []),
    ("Die Kinder haben in der Küche aufgeräumt.", []),
    ("Es kommt heute kein Paket mehr.", []),
    ("Der kleine Hund ist unter den Küchentisch gekrochen.", []),
    ("Wir kaufen auf dem Heimweg noch Käse und Brot.", []),
    ("Die Kanne ist heruntergefallen und kaputtgegangen.", []),
    ("Ich komme kurz nach dem Essen bei euch vorbei.", []),
    ("Der Kragen an dieser Jacke ist mir zu eng.", []),
    ("Kannst du das kurz erklären?", []),
    ("Die Kerze auf dem Küchentisch brennt noch.", []),
    ("Mein Kollege kommt heute etwas später zur Arbeit.", []),
    ("Wir haben zu wenig Kraft, um den Kasten zu tragen.", []),
    ("Das Kind hat seine Kleider auf den Boden geworfen.", []),
    ("Sie kocht heute Abend für die ganze Familie.", []),
    # --- frames with fitted banks -----------------------------------------
    ("Kannst du kurz {}?", [CH_TASK]),
    ("Könnten Sie kurz {}?", [CH_TASK]),
    ("Wir müssen heute noch {}.", [CH_TASK]),
    ("Ich muss zuerst noch {}, dann komme ich.", [CH_TASK]),
    ("Vor dem Essen müssen wir noch {}.", [CH_TASK]),
    ("Hast du Zeit, heute noch {} zu helfen?", [["mir in der Küche",
                                                 "mir mit den Kindern",
                                                 "meinem Kollegen"]]),
    ("{} ist heute früh aufgestanden.", [CH_KID]),
    ("{} ist heute krank und bleibt zu Hause.", [CH_KID]),
    ("{} hat sich am Knie wehgetan.", [CH_KID]),
    ("{} kommt heute etwa zwei Stunden später.", [CH_CALLER]),
    ("{} hat gestern kurz angerufen.", [CH_CALLER]),
    ("{} schläft schon wieder auf dem Kissen.", [CH_PET]),
    ("{} hat den ganzen Tag nichts gefressen.", [CH_PET]),
    ("{} steht noch in der Küche.", [CH_KITCHEN]),
    ("{} ist noch nicht ganz fertig.", [["der Kuchen", "die Küche",
                                        "das Kleid", "die Karte"]]),
    ("{} muss heute noch aufgeräumt werden.", [CH_ROOM]),
    ("In {} ist es auch im Sommer kalt.", [["dem Keller", "der Kirche",
                                           "der kleinen Kammer"]]),
    ("Der Knopf an {} ist abgegangen.", [CH_GARMENT]),
    ("Wo ist eigentlich {} hingekommen?", [CH_MISLAID]),
    ("Ich habe {} im Korb neben der Küchentür gelassen.",
     [["den Käse", "die Karten", "die Kappe", "das Kissen"]]),
    ("Der Kunde hat {} gekauft.", [["einen Kuchen", "einen Kessel",
                                   "eine Kappe", "eine Kette"]]),
    ("Wir kaufen heute noch {} ein.", [["Käse", "einen Kuchen", "Kartoffeln"]]),
    ("{} liegt noch im Kasten in der Küche.", [["Das Kissen", "Die Kappe",
                                               "Die Kette", "Die Karte"]]),
    ("Bevor {} kommt, muss ich noch {}.", [CH_CALLER, CH_TASK]),
    ("Kannst du kurz {}, während ich mich um {} kümmere?",
     [CH_TASK, ["das Kind", "die Katze", "die Kundin"]]),
], 350)

# ---------------------------------------------------------------------------
# vowels — DE diphthongs and vowels that stay monophthongal or lengthen in
# Zurich German: Haus -> Huus, Wein -> Wii, Eis -> Iis, Zeit -> Ziit,
# Leute -> Lüt, Buch -> Buech, Stuhl -> Stuel, Fuss -> Fuess, gut -> guet.
# ---------------------------------------------------------------------------
VOWEL_LIKED = ["das Haus am See", "das neue Buch", "der Baum im Garten",
               "das alte Sofa", "die Wohnung im dritten Stock"]
VOWEL_OLD = ["der Stuhl in der Stube", "die alte Uhr", "das Sofa",
             "der Teppich im Gang", "die Waschmaschine"]
VOWEL_NEED = ["Brot und Milch", "neue Schuhe", "ein gutes Buch",
              "eine neue Lampe", "Blumen für den Tisch"]

base_sections["vowels"] = expand([
    ("Wir haben ein neues Haus am See gekauft.", []),
    ("Er trinkt am Abend gern ein Glas Wein.", []),
    ("Das Eis schmilzt heute sehr schnell.", []),
    ("Die Zeit vergeht viel zu schnell.", []),
    ("Sie liest jeden Abend ein gutes Buch.", []),
    ("Meine Füsse tun mir nach dem langen Tag weh.", []),
    ("Die Blumen im Garten blühen schon.", []),
    ("Es sind heute viele Leute auf der Strasse.", []),
    ("Wir wohnen in einem kleinen Haus am Dorfrand.", []),
    ("Mein Bruder hat neue Schuhe für die Schule gebraucht.", []),
    ("Der Stuhl in der Stube ist leider kaputt.", []),
    ("Draussen ist es heute den ganzen Abend laut gewesen.", []),
    ("Das Buch liegt auf dem Tisch neben der Lampe.", []),
    ("Wir sitzen im Sommer gern draussen im Garten.", []),
    ("Die Blumen in der Vase sind noch ganz frisch.", []),
    ("Meine Mutter kommt am Sonntag zu Besuch.", []),
    ("Er hat sich beim Laufen den Fuss verstaucht.", []),
    ("Das Feuer im Cheminée brennt schon den ganzen Abend.", []),
    ("Sie trinkt im Sommer gern kalten Wein.", []),
    ("Die Leute vor dem Haus warten auf den Bus.", []),
    ("Mein Freund wohnt seit drei Jahren in dieser Wohnung.", []),
    ("Der Baum vor dem Haus ist im Sturm umgefallen.", []),
    ("Wir haben heute genug Zeit für einen Spaziergang.", []),
    ("Das Wasser im See ist noch viel zu kalt zum Schwimmen.", []),
    ("Sie hat mir ein gutes Buch über die Schweiz geliehen.", []),
    ("Im Winter ist es hier draussen bitterkalt.", []),
    ("Wir haben die ganze Zeit auf ihn gewartet.", []),
    ("Mein Sohn geht seit dem Sommer in die Schule.", []),
    ("{} gefällt mir sehr gut.", [VOWEL_LIKED]),
    ("{} steht schon lange leer.", [["das Haus am Dorfrand",
                                    "die Wohnung im dritten Stock",
                                    "das alte Schulhaus"]]),
    ("{} muss bald ersetzt werden.", [VOWEL_OLD]),
    ("{} ist noch ganz gut in Schuss.", [VOWEL_OLD]),
    ("Wir brauchen heute noch {}.", [VOWEL_NEED]),
    ("Sie hat mir {} mitgebracht.", [VOWEL_NEED]),
    ("Mein Bruder hat {} gekauft.", [["ein neues Haus", "neue Schuhe",
                                     "ein gutes Buch", "einen neuen Stuhl",
                                     "eine alte Uhr", "ein Velo"]]),
    ("Im Sommer sitzen wir gern {}.", [["draussen im Garten", "unter dem Baum",
                                       "am See", "auf der Terrasse",
                                       "vor dem Haus"]]),
    ("Wir haben heute genug Zeit für {}.", [["einen Spaziergang am See",
                                            "ein gutes Buch", "einen Kaffee",
                                            "einen kurzen Besuch",
                                            "eine Runde um den See"]]),
    ("{} ist heute viel zu kalt zum Schwimmen.", [["das Wasser im See",
                                                  "der Fluss",
                                                  "das Wasser im Freibad"]]),
    ("Meine Füsse tun mir nach {} weh.", [["dem langen Tag", "dem Spaziergang",
                                          "der Arbeit", "der Wanderung"]]),
    ("{} blühen im Garten schon seit Wochen.", [["die Blumen", "die Rosen",
                                                "die weissen Blumen"]]),
    ("{} vor dem Haus ist im Sturm umgefallen.", [["der Baum", "der grosse Baum",
                                                  "die alte Buche"]]),
    ("Die Leute draussen warten schon lange auf {}.", [["den Bus", "den Zug",
                                                       "das Taxi",
                                                       "die Führung"]]),
    ("Er hat sich beim Laufen {} verstaucht.", [["den Fuss", "das Bein",
                                                "den rechten Fuss"]]),
    ("Sie liest {} am liebsten am Abend.", [["ein gutes Buch", "die Zeitung",
                                            "ihre Bücher"]]),
    ("Wir wohnen seit {} Jahren in diesem Haus.", [de_int(2, 30)]),
    ("{} liegt noch draussen auf dem Tisch.", [["das Buch", "die Zeitung",
                                               "das Glas", "die Schüssel"]]),
    ("Auf dem Heimweg haben wir noch {} geholt.", [["Brot", "Milch", "Blumen",
                                                   "eine Zeitung"]]),
], 200)

# ---------------------------------------------------------------------------
# contractions — DE article and preposition forms that clitiise in Zurich
# German: das X -> S'X, die X -> D'X, in einem -> i-me, in der -> ide,
# auf dem -> ufem, ein/eine -> e/es/en.
# ---------------------------------------------------------------------------
# Portable things (can be borrowed, returned, carried) vs. things you can only
# receive or be given — kept apart so no frame produces "ein Zimmer zurückgebracht".
CONTR_PORTABLE = ["ein Buch", "ein Velo", "einen Rucksack", "eine Jacke",
                  "einen Schlüssel", "eine Tasse", "ein Radio", "einen Teppich",
                  "eine Lampe", "ein Telefon", "einen Ordner", "eine Vase",
                  "ein Kissen", "einen Spiegel", "eine Kerze", "eine Zeitung"]
CONTR_RECEIVED = ["einen Termin", "eine Rechnung", "eine Bestätigung",
                  "eine Nachricht", "eine Antwort", "ein Paket"]
CONTR_TABLE = ["Das Buch", "Der Schlüssel", "Die Rechnung", "Das Telefon",
               "Die Zeitung", "Der Ordner"]

base_sections["contractions"] = expand([
    ("Das Kind will heute in die Schule gehen.", []),
    ("Die Sonne scheint heute den ganzen Tag.", []),
    ("Ich habe ein Glas Wasser gebraucht.", []),
    ("Er hat ein Velo für seine Tochter gekauft.", []),
    ("Wir wohnen in einem Haus beim Bahnhof.", []),
    ("Das Wetter ist heute wirklich schön.", []),
    ("Die Katze liegt auf dem Sofa.", []),
    ("Sie ist in der Stadt einkaufen gegangen.", []),
    ("Ich brauche einen neuen Rucksack.", []),
    ("Das Buch ist schon lange ausgelesen.", []),
    ("Die Zeit ist heute viel zu knapp.", []),
    ("Wir haben ein Zimmer im oberen Stock.", []),
    ("Er wohnt schon lange in der Nachbarschaft.", []),
    ("Das Fenster in der Stube ist noch offen.", []),
    ("Die Rechnung ist schon bezahlt worden.", []),
    ("Ich habe ein bisschen Angst vor dem Termin.", []),
    ("Wir sitzen in der Küche zusammen.", []),
    ("Das Auto steht schon vor der Türe.", []),
    ("Die Nachbarn sind sehr freundlich.", []),
    ("Ich habe einen Termin am Morgen.", []),
    ("Das Paket ist gestern in der Post liegen geblieben.", []),
    ("Die Schlüssel liegen in der Schublade beim Fenster.", []),
    ("Wir treffen uns in einem Café in der Altstadt.", []),
    ("Das Licht im Gang brennt noch.", []),
    ("Ich habe heute {} gebraucht.", [CONTR_PORTABLE]),
    ("Sie hat heute {} bekommen.", [CONTR_PORTABLE + CONTR_RECEIVED]),
    ("{} hat heute {} bekommen.", [NAMES, CONTR_RECEIVED]),
    ("Wir brauchen noch {} für {}.", [CONTR_PORTABLE, NAMES]),
    ("Die Nachbarin hat {} für {} zurückgebracht.", [CONTR_PORTABLE, NAMES]),
    ("Ich habe {} für {} in die Stube gelegt.", [CONTR_PORTABLE, NAMES]),
    ("Wir haben {} noch nicht bekommen.", [CONTR_RECEIVED]),
    ("{} liegt noch auf dem Tisch in der Küche.", [CONTR_TABLE]),
    ("{} ist heute Morgen liegen geblieben.", [CONTR_TABLE]),
], 200)

# ---------------------------------------------------------------------------
# verbs — DE forms that shift in Zurich German: ist -> isch, hat -> hät,
# haben -> händ, nicht -> nöd, -en plural -> -ed (geben -> gäbed).
# ---------------------------------------------------------------------------
base_sections["verbs"] = expand([
    ("Wir geben Ihnen heute noch Bescheid.", []),
    ("Wir entschuldigen uns für die Wartezeit.", []),
    ("Wir schätzen Ihr Verständnis sehr.", []),
    ("Bitte laden Sie das Dokument hoch.", []),
    ("Die Mitarbeiter arbeiten immer bis am Abend.", []),
    ("Sie hat das nicht gewusst.", []),
    ("Er ist heute nicht zu Hause.", []),
    ("Wir haben das Päckli noch nicht bekommen.", []),
    ("Das ist leider nicht möglich.", []),
    ("Die Kinder spielen draussen im Garten.", []),
    ("Wir werden das morgen erledigen.", []),
    ("Sie hat heute fast nichts gegessen.", []),
    ("Wir gehen heute nicht in die Stadt.", []),
    ("Die Leute warten schon lange vor der Tür.", []),
    ("Er hat das Formular nicht ausgefüllt.", []),
    ("Wir bitten Sie um einen Moment Geduld.", []),
    ("Sie reden immer sehr laut.", []),
    ("Wir hoffen, das passt Ihnen trotzdem gut.", []),
    ("Wir nehmen das gern für Sie auf.", []),
    ("Sie haben mir gestern nicht geantwortet.", []),
    ("Wir schauen das heute noch für Sie an.", []),
    ("Das hat leider nicht funktioniert.", []),
    ("Die Rechnung ist noch nicht bezahlt worden.", []),
    ("Wir schicken Ihnen die Bestätigung per Mail.", []),
    ("Sie kommen heute nicht mehr dazu.", []),
    ("Wir haben Ihre Nachricht erhalten.", []),
    ("{} hat das leider nicht gewusst.", [NAMES]),
    ("{} war heute nicht erreichbar.", [NAMES]),
    ("{} ist am {} nicht zu Hause gewesen.", [NAMES, DE_DAYS]),
    ("Wir haben {} am {} nicht erreicht.", [NAMES, DE_DAYS]),
    ("{} hat das Formular nicht ausgefüllt.", [NAMES]),
    ("Wir hoffen, das passt {} trotzdem gut.", [NAMES]),
    ("{} hat sich noch nicht zurückgemeldet.", [NAMES]),
], 200)

# ---------------------------------------------------------------------------
# particles — heute -> hüt, noch -> no, etwa -> öppe, schon -> scho,
# immer -> geng, ein bisschen -> es bitzli.
# ---------------------------------------------------------------------------
base_sections["particles"] = expand([
    ("Heute ist wirklich ein schöner Tag.", []),
    ("Wir gehen heute noch ein bisschen spazieren.", []),
    ("Er ist noch nicht zu Hause angekommen.", []),
    ("Sie hat noch etwas zu erledigen.", []),
    ("Können Sie noch ein bisschen warten?", []),
    ("Heute Morgen hat es fast geschneit.", []),
    ("Wir haben noch etwa zehn Minuten Zeit.", []),
    ("Das dauert heute etwa zwei Stunden.", []),
    ("Sie ist schon etwa drei Jahre da.", []),
    ("Heute Abend gehen wir noch in die Stadt.", []),
    ("Wir sind noch nicht fertig mit Einkaufen.", []),
    ("Er kommt immer ein bisschen zu spät.", []),
    ("Das habe ich schon fast wieder vergessen.", []),
    ("Wir sind heute schon etwa zwei Stunden unterwegs.", []),
    ("Sie hat noch nie in Zürich gearbeitet.", []),
    ("Heute hat es fast den ganzen Tag geregnet.", []),
    ("{} ist heute noch nicht zu Hause gewesen.", [NAMES]),
    ("Heute hat {} noch etwas zu erledigen.", [NAMES]),
    ("Wir warten noch etwa {} Minuten auf {}.", [de_int(2, 20), NAMES]),
    ("{} kommt heute noch ein bisschen später.", [NAMES]),
    ("Etwa um {} kommt der Zug.", [de_time]),
    ("Wir sind schon etwa {} Jahre hier.", [de_int(2, 25)]),
], 150)

# ---------------------------------------------------------------------------
# numbers — digits, dates, times, prices, phone numbers, postal codes, as an
# LLM would emit them at inference time.
# ---------------------------------------------------------------------------
base_sections["numbers"] = expand([
    ("Er ist am {} geboren.", [de_date]),
    ("Der Termin ist am {} um {}.", [de_date, de_time]),
    ("Das kostet {}.", [de_price]),
    ("Wir treffen uns um {}.", [de_time]),
    ("Die Rechnung beträgt {}.", [lambda: de_price(50, 900)]),
    ("Sie wohnt an der {} Nummer {}.", [DE_STREETS, de_int(1, 90)]),
    ("Am {} haben wir geschlossen.", [de_date]),
    ("Der Zug fährt um {} ab.", [de_time]),
    ("Wir waren {} Personen.", [de_int(2, 20)]),
    ("Er hat mich am {} angerufen.", [de_date]),
    ("Die Nummer ist {}.", [de_phone]),
    ("Das Zimmer kostet {} pro Nacht.", [lambda: de_price(80, 400)]),
    ("Ich habe am {} Geburtstag.", [de_date]),
    ("Der Termin ist um {}.", [de_time]),
    ("Wir brauchen noch {} Wochen Zeit.", [de_int(2, 12)]),
    ("Die Bestellung kommt in {} bis {} Tagen an.", [de_int(1, 4), de_int(5, 10)]),
    ("Er hat {} Jahre in dieser Firma gearbeitet.", [de_int(2, 30)]),
    ("Wir sind am {} umgezogen.", [de_date]),
    ("Die Postleitzahl ist {}.", [de_plz]),
    ("Es sind heute noch {} Plätze frei.", [de_int(2, 30)]),
    ("Wir öffnen um {}.", [de_time]),
    ("Sie zahlt monatlich {}.", [lambda: de_price(30, 300)]),
    ("Die Uhr zeigt schon {}.", [de_time]),
    ("Es sind noch {} Tage bis zum Termin.", [de_int(2, 20)]),
    ("Der Vertrag läuft bis am {}.", [de_date]),
    ("Meine Telefonnummer ist {}.", [de_phone]),
    ("Die Kundennummer lautet {}.", [lambda: de_digits(6)]),
    ("Wir sind seit {} an dieser Adresse.", [de_int(1998, 2024)]),
    ("Das Paket wiegt {} Kilo.", [de_int(1, 25)]),
    ("Wir geben Ihnen {} Prozent Rabatt.", [de_int(5, 40)]),
    ("Der Anlass beginnt am {} um {}.", [DE_DAYS, de_time]),
    ("Die Fahrt dauert etwa {} Minuten.", [de_int(5, 90)]),
    ("Wir haben von {} bis {} geöffnet.", [de_time, de_time]),
    ("Die Wohnung hat {} Zimmer.", [lambda: RNG.choice(["2.5", "3.5", "4.5", "5.5"])]),
    ("Das macht zusammen {}.", [lambda: de_price(20, 600)]),
    ("Die Adresse ist {} {}, {} {}.",
     [DE_STREETS, de_int(1, 90), de_plz, DE_TOWNS]),
    ("Bitte überweisen Sie den Betrag bis am {}.", [de_date]),
    ("Wir haben noch {} Stück an Lager.", [de_int(1, 50)]),
], 500)

# ---------------------------------------------------------------------------
# prosody — questions, alternatives, lists, exclamations, and longer sentences
# with internal phrasing, so the model sees more than declarative contours.
# ---------------------------------------------------------------------------
base_sections["prosody"] = expand([
    ("Kommen Sie heute noch vorbei?", []),
    ("Wann haben Sie Zeit: heute, morgen oder übermorgen?", []),
    ("Ist das wirklich schon so spät?", []),
    ("Was für einen Termin brauchen Sie: einen kurzen oder einen längeren?", []),
    ("Das ist ja eine schöne Überraschung!", []),
    ("Brauchen Sie Wasser, Kaffee oder Tee?", []),
    ("Können Sie das bitte noch einmal sagen?", []),
    ("Wer hat Ihnen das empfohlen?", []),
    ("Das war wirklich ausgezeichnet!", []),
    ("Sind Sie sicher, dass das stimmt?", []),
    ("Wo genau ist der Termin: bei uns oder bei Ihnen?", []),
    ("Endlich ist Wochenende!", []),
    ("Moment, das schaue ich kurz für Sie nach.", []),
    ("Entschuldigung, ich habe Sie akustisch nicht verstanden.", []),
    ("Warten Sie, ich notiere mir das schnell.", []),
    ("Das ist überhaupt kein Problem, das machen wir gern.", []),
    ("Wenn Sie möchten, rufe ich Sie morgen noch einmal an, sobald ich mehr weiss.", []),
    ("Ich schaue kurz nach, ob wir am Nachmittag noch etwas frei haben, "
     "und melde mich dann gleich wieder.", []),
    ("Sobald die Bestellung eingetroffen ist, geben wir Ihnen telefonisch Bescheid.", []),
    ("Bevor ich Sie weiterverbinde: Haben Sie Ihre Kundennummer zur Hand?", []),
    ("Oh, das tut mir wirklich leid!", []),
    ("Aber sicher, das machen wir gern für Sie.", []),
    ("Kommen Sie am {}?", [DAY_PAIRS]),
    ("Passt es Ihnen besser am {}?", [DAY_PAIRS]),
    ("Ist der Termin am {} noch frei?", [de_date]),
    ("Wollen Sie den Termin um {} oder um {}?", [de_time, de_time]),
    ("Soll ich das für {} oder für {} eintragen?", [NAMES, NAMES]),
    ("Brauchen Sie das bis am {} oder reicht später auch?", [de_date]),
], 200)

base_total = write_script(
    Path("data/recording_script_base.txt"),
    "# Recording script — phonetic/prosodic base set (~2hrs)\n"
    "# STANDARD GERMAN prompts. Read each sentence aloud in your natural Zurich\n"
    "# dialect — say it the way you would actually say it, don't translate word for\n"
    "# word. The dialect features are targeted through the German word choice.\n"
    "# Numbers appear as digits on purpose: that is what the LLM sends at inference.\n"
    "# Format: id|category|sentence",
    [(k, v) for k, v in base_sections.items()],
)

# ---------------------------------------------------------------------------
# DOMAIN set templates — Standard German prompts
#
# Voice AI agent for Swiss businesses. Formal Sie-register throughout. Same
# principle as the base set: German in, natural Zurich dialect out of the
# speaker. "Grüezi" stays because that is what a Swiss agent actually says and
# what an LLM will emit for this context.
#
# Frames draw the case form they need (BUSINESSES_BEI, PRODUCTS_ZU, ...) and the
# product kind they make sense for (ORDERS can be returned, RECURRING can be paid
# monthly, JOBS can be quoted).
#
# Numbers are digits by default — that is the surface the LLM sends — with a
# minority spelled out (de_int_word / de_price_word) so the model handles both.
# ---------------------------------------------------------------------------
domain_sections = {}

domain_sections["greeting"] = expand([
    ("Grüezi, wie kann ich Ihnen heute helfen?", []),
    ("Grüezi, wie kann ich Ihnen behilflich sein?", []),
    ("Guten Tag, danke, dass Sie uns kontaktiert haben.", []),
    ("Willkommen, ich helfe Ihnen gern weiter.", []),
    ("Guten Nachmittag, was kann ich für Sie tun?", []),
    ("Grüezi, schön, dass Sie angerufen haben.", []),
    ("Guten Morgen, was darf ich für Sie tun?", []),
    ("Grüezi, willkommen {}.", [BUSINESSES_BEI]),
    ("Grüezi, danke, dass Sie {} angerufen haben.", [BUSINESSES_BEI]),
    ("Guten Tag, Sie sind verbunden mit {}.", [BUSINESSES_DAT]),
    ("Willkommen beim Kundendienst {}, mit wem habe ich das Vergnügen?",
     [BUSINESSES_VON]),
    ("Guten Morgen, danke für Ihren Anruf {}.", [BUSINESSES_BEI]),
    ("Grüezi, Sie sind {} gelandet.", [BUSINESSES_BEI]),
    ("Herzlich willkommen {}.", [BUSINESSES_BEI]),
    ("Grüezi, Sie sprechen mit dem Kundenservice {}.", [BUSINESSES_VON]),
    ("Guten Abend, Sie erreichen {}.", [BUSINESSES_ACC]),
    ("Grüezi, hier ist {}, was kann ich für Sie tun?", [BUSINESSES_NOM]),
], 250)

domain_sections["identity"] = expand([
    ("Können Sie mir bitte Ihre Kundennummer geben?", []),
    ("Wie ist Ihr vollständiger Name, bitte?", []),
    ("Können Sie mir Ihre Adresse bestätigen?", []),
    ("Wie ist Ihre Telefonnummer, bitte?", []),
    ("Können Sie mir bitte Ihr Geburtsdatum sagen?", []),
    ("Können Sie mir bitte die Bestellnummer geben?", []),
    ("Wie schreibt sich Ihr Nachname genau?", []),
    ("Können Sie mir Ihre Postleitzahl sagen?", []),
    ("Können Sie sich bitte mit Ihrem Ausweis ausweisen?", []),
    ("Wie lautet Ihre Kundennummer genau?", []),
    ("Können Sie mir bestätigen, dass das Ihr Konto ist?", []),
    ("Wer ist der Kontoinhaber dieser Bestellung?", []),
    ("Auf welchen Namen läuft die Buchung?", []),
    ("Sind Sie schon bei uns registriert?", []),
    ("Ist das noch Ihre aktuelle Adresse: {} {} in {}?",
     [DE_STREETS, de_int(1, 90), DE_TOWNS]),
    ("Habe ich Ihren Namen richtig verstanden: {}?", [NAMES]),
    ("Ist Ihre Telefonnummer noch {}?", [de_phone]),
    ("Sind Sie Herr oder Frau {}?", [LASTNAMES]),
    ("Ihre Kundennummer lautet also {}, ist das korrekt?", [lambda: de_digits(6)]),
    ("Ist Ihr Wohnort noch {}?", [DE_TOWNS]),
    ("Sind Sie am {} geboren?", [de_date]),
], 350)

domain_sections["scheduling"] = expand([
    ("Wann würde Ihnen ein Termin am {} passen?", [DE_DAYS]),
    ("Ich hätte noch einen freien Platz am {} um {}.",
     [DE_DAYS, de_time_between(8, 18)]),
    ("Können Sie am {} am Nachmittag?", [DE_DAYS]),
    ("Der nächste freie Termin ist am {}.", [de_date]),
    ("Wir müssen den Termin leider auf {} verschieben.", [DE_DAYS]),
    ("Können Sie den Termin auf den {} verlegen?", [de_date]),
    ("Ich habe Ihnen einen Termin um {} reserviert.", [de_time_between(8, 18)]),
    ("Wann passt es Ihnen am besten: am {}?", [DAY_PAIRS]),
    ("Wir haben leider keinen früheren Termin vor dem {} frei.", [de_date]),
    ("Ich möchte meinen Termin am {} gern absagen.", [de_date]),
    ("Können Sie mir eine Bestätigung für den {} per SMS schicken?", [de_date]),
    ("Der Termin am {} ist für {} angesetzt.", [de_date, de_time_between(8, 18)]),
    ("Wir schicken Ihnen einen Tag vor dem {} eine Erinnerung.", [de_date]),
    ("Ist der Termin am {} noch verfügbar?", [DE_DAYS]),
    ("Ich möchte gern einen neuen Termin für den {} vereinbaren.", [de_date]),
    ("Passt Ihnen {} oder wäre {} besser?",
     [de_time_between(8, 12), de_time_between(13, 18)]),
    ("Wir haben am {} noch {} Termine frei.", [DE_DAYS, de_int(2, 6)]),
    ("Der Termin dauert etwa {} Minuten.", [de_int_word(20, 90)]),
    ("Soll ich Sie für den {} eintragen?", [de_date]),
    ("Wir sind am {} leider schon ausgebucht.", [de_date]),
    ("Für {} hätte ich am {} noch etwas frei.", [BOOKINGS_ACC, DE_DAYS]),
], 500)

domain_sections["confirmation"] = expand([
    ("Wir bestätigen Ihnen die Bestellung per E-Mail.", []),
    ("Wir haben Ihre Änderungen übernommen.", []),
    ("Ihre Anmeldung ist bei uns eingegangen.", []),
    ("Das ist so notiert, vielen Dank.", []),
    ("Ihre Bestellung für {} ist erfolgreich aufgegeben worden.", [ORDERS_ACC]),
    ("Ihre Reservation ist für {} Personen gemacht worden.", [de_int(2, 10)]),
    ("Wir haben Ihre Bestellung für {} sofort weiterbearbeitet.", [ORDERS_ACC]),
    ("Die Bestellung kommt voraussichtlich am {} an.", [de_date]),
    ("Ihre Buchung für den {} ist bestätigt.", [de_date]),
    ("Die Bestellnummer lautet: {}.", [lambda: de_digits(8)]),
    ("Ihre Zahlung von {} ist erfolgreich eingegangen.", [lambda: de_price(20, 800)]),
    ("Wir schicken Ihnen noch eine Bestätigungsmail für {}.", [PRODUCTS_ACC]),
    ("Ihre Bestellung wird am {} verschickt.", [de_date]),
    ("Die Reservation ist für {} gemacht.", [de_time_between(11, 20)]),
    ("Wir haben Ihr Paket am {} versandt.", [de_date]),
    ("Ihre Buchung für {} ist definitiv und bestätigt.", [BOOKINGS_ACC]),
    ("Wir freuen uns auf Ihren Besuch am {}.", [de_date]),
    ("Die Lieferung kommt in {} bis {} Tagen.",
     [de_int_word(2, 4), de_int_word(5, 10)]),
    ("Ihr Termin für {} ist notiert.", [BOOKINGS_ACC]),
    ("Wir haben {} für Sie reserviert.", [BOOKINGS_ACC]),
], 450)

domain_sections["pricing"] = expand([
    ("Diese Leistung ist im Preis inbegriffen.", []),
    ("Ist der Preis mit oder ohne Mehrwertsteuer?", []),
    ("Wir brauchen noch genauere Angaben für eine Offerte.", []),
    ("Die Erstberatung ist für Sie kostenlos.", []),
    ("Der Endpreis wird nach der Besichtigung festgelegt.", []),
    ("Der Preis versteht sich inklusive Mehrwertsteuer.", []),
    ("Das kostet insgesamt {}.", [de_price]),
    ("Der Grundpreis für {} liegt bei {}.", [PRODUCTS_ACC, lambda: de_price(20, 200)]),
    ("Wir machen Ihnen gern eine unverbindliche Offerte für {}.", [JOBS_ACC]),
    ("Es fallen noch Versandkosten von {} an.", [lambda: de_price(5, 30)]),
    ("Der Preis für {} variiert je nach Umfang der Arbeit.", [JOBS_ACC]),
    ("Wir können Ihnen einen Rabatt von {} Prozent geben.", [de_int_word(5, 30)]),
    ("Die Reparatur kostet zwischen {} und {}.",
     [lambda: de_price(50, 200), lambda: de_price(200, 600)]),
    ("Wir schicken Ihnen die Offerte für {} per E-Mail zu.", [JOBS_ACC]),
    ("Der Monatsbeitrag für {} beträgt {}.",
     [RECURRING_ACC, lambda: de_price(20, 150)]),
    ("Wir können Ihnen {} eine Ratenzahlung anbieten.", [RECURRING_BEI]),
    ("Das macht {}, bitte.", [de_price_word(20, 90)]),
    ("Für {} verrechnen wir {} pro Stunde.", [JOBS_ACC, lambda: de_price(80, 180)]),
    ("Die Anfahrt kostet zusätzlich {}.", [lambda: de_price(20, 90)]),
    ("{} kostet bei uns {}.", [ORDERS_NOM, lambda: de_price(10, 300)]),
], 400)

domain_sections["hours_location"] = expand([
    ("Wir haben von Montag bis Freitag geöffnet.", []),
    ("Sie können die Parkplätze hinter dem Gebäude nutzen.", []),
    ("Vom Bahnhof sind es nur fünf Minuten zu Fuss.", []),
    ("Wir sind gleich neben dem Coop im zweiten Stock.", []),
    ("Die Bushaltestelle ist direkt vor unserem Laden.", []),
    ("Wir haben an Feiertagen geschlossen.", []),
    ("Sie können über den Seiteneingang hereinkommen.", []),
    ("Wir sind am Sonntag ausnahmsweise geöffnet.", []),
    ("Über Mittag sind wir eine Stunde geschlossen.", []),
    ("Am Sonntag bleibt unser Geschäft geschlossen.", []),
    ("Unsere Öffnungszeiten sind von {} bis {}.",
     [de_time_between(7, 10), de_time_between(16, 20)]),
    ("Am Samstag sind wir bis {} da.", [de_time_between(12, 18)]),
    ("Wir befinden uns an der {} in {}.", [DE_STREETS, DE_TOWNS]),
    ("Unser Standort in {} ist gut mit dem ÖV erreichbar.", [DE_TOWNS]),
    ("Die Einfahrt ist auf der linken Seite der {}.", [DE_STREETS]),
    ("Unser Büro ist im dritten Stock, Türe {}.", [de_int(1, 40)]),
    ("Wir sind ab dem {} länger offen.", [de_date]),
    ("Sie finden uns an der {} {} in {} {}.",
     [DE_STREETS, de_int(1, 90), de_plz, DE_TOWNS]),
    ("Am {} sind wir von {} bis {} für Sie da.",
     [DE_DAYS, de_time_between(7, 10), de_time_between(16, 20)]),
    ("Ab {} nehmen wir keine Kunden mehr an.", [de_time_between(16, 19)]),
], 300)

domain_sections["returns"] = expand([
    ("Wir entschuldigen uns für die Umstände.", []),
    ("Das hätte so nicht passieren sollen.", []),
    ("Wir prüfen Ihren Fall noch einmal genau.", []),
    ("Wir bedauern den Fehler sehr.", []),
    ("Wir übernehmen die Versandkosten für die Rücksendung.", []),
    ("Ihre Beschwerde wird an die zuständige Abteilung weitergeleitet.", []),
    ("Wir tun unser Bestes, das rasch zu lösen.", []),
    ("Können Sie mir den Grund für die Rückgabe angeben?", []),
    ("Können Sie uns ein Foto vom Schaden schicken?", []),
    ("Das war eindeutig unser Fehler, das tut mir leid.", []),
    ("Wir melden uns, sobald wir die Ware geprüft haben.", []),
    ("Es tut mir leid, dass {} nicht funktioniert hat.", [ORDERS_NOM]),
    ("Sie können {} innerhalb von {} Tagen zurückgeben.",
     [ORDERS_ACC, de_int_word(10, 20)]),
    ("Die Rückerstattung für {} dauert etwa zehn Werktage.", [ORDERS_ACC]),
    ("Ihre Reklamation {} wird ernst genommen.", [PRODUCTS_ZU]),
    ("Wir schicken Ihnen {} als Ersatz.", [ORDERS_ACC]),
    ("Die Rückerstattung von {} geht direkt auf Ihr Konto.",
     [lambda: de_price(10, 500)]),
    ("Wir haben {} bereits storniert.", [PRODUCTS_ACC]),
    ("Der Betrag von {} wird Ihnen gutgeschrieben.", [lambda: de_price(20, 400)]),
    ("Bitte senden Sie uns die Ware bis am {} zurück.", [de_date]),
    ("{} war leider beschädigt, als sie bei Ihnen ankam.", [ORDERS_NOM]),
], 400)

domain_sections["hold_transfer"] = expand([
    ("Einen Moment bitte, ich schaue das gerade nach.", []),
    ("Ich verbinde Sie jetzt mit der zuständigen Person.", []),
    ("Bleiben Sie bitte kurz in der Leitung.", []),
    ("Das dauert nur noch einen Moment.", []),
    ("Ich stelle Sie gerade zum Kollegen durch.", []),
    ("Vielen Dank für Ihre Geduld.", []),
    ("Ich muss das kurz mit meinem Kollegen abklären.", []),
    ("Bitte warten Sie noch einen kleinen Moment.", []),
    ("Ich habe Sie jetzt in die Warteschleife gesetzt.", []),
    ("Ich bin gleich wieder für Sie da.", []),
    ("Danke, dass Sie so geduldig sind.", []),
    ("Das klären wir am besten kurz miteinander ab.", []),
    ("Ich komme gleich noch einmal auf Sie zurück.", []),
    ("Einen Moment, ich frage kurz meine Kollegin.", []),
    ("Ich verbinde Sie mit der Fachabteilung.", []),
    ("Bleiben Sie dran, ich hole gerade die Unterlagen.", []),
    ("Ich schaue kurz im System nach, einen Augenblick.", []),
    ("Entschuldigen Sie die kurze Wartezeit.", []),
    ("Ich lege Sie kurz auf Halten, ist das in Ordnung?", []),
    ("Mein Kollege übernimmt gleich für Sie.", []),
    ("Danke fürs Warten, ich bin wieder da.", []),
    ("Ich habe die Information jetzt vor mir.", []),
    ("{}, ich verbinde Sie jetzt mit unserer Fachabteilung.", [NAMES]),
    ("{}, bleiben Sie bitte kurz in der Leitung.", [NAMES]),
    ("Ich schaue das gerade für {} nach.", [NAMES]),
    ("Ich verbinde Sie am {} mit der zuständigen Person.", [DE_DAYS]),
    ("Es dauert noch etwa {} Minuten, bis jemand frei ist.", [de_int_word(2, 10)]),
    ("{}, danke fürs Warten, ich habe die Antwort für Sie.", [NAMES]),
], 250)

domain_sections["clarification"] = expand([
    ("Können Sie das bitte noch einmal sagen?", []),
    ("Ich habe Sie leider akustisch nicht gut verstanden.", []),
    ("Können Sie das bitte kurz buchstabieren?", []),
    ("Können Sie langsamer sprechen, bitte?", []),
    ("Meinen Sie die Adresse Ihrer Firma oder privat?", []),
    ("Können Sie bitte noch einmal die Nummer sagen?", []),
    ("Können Sie das bitte präzisieren?", []),
    ("Können Sie mir das kurz zusammenfassen?", []),
    ("Habe ich Sie richtig verstanden?", []),
    ("Können Sie das bitte etwas lauter sagen?", []),
    ("Entschuldigung, die Verbindung ist gerade schlecht.", []),
    ("Meinen Sie den Termin am {}?", [DAY_PAIRS]),
    ("Habe ich das richtig verstanden: {} Personen?", [de_int_word(2, 8)]),
    ("Verstehe ich richtig, dass Sie {} stornieren wollen?", [PRODUCTS_ACC]),
    ("Ist das die Adresse {} mit oder ohne Hausnummer?", [DE_STREETS]),
    ("Meinen Sie heute oder {}?", [DE_DAYS]),
    ("Habe ich Sie richtig verstanden, {}?", [NAMES]),
    ("Können Sie mir das noch einmal sagen, {}?", [NAMES]),
    ("Meinen Sie die {} in {}?", [DE_STREETS, DE_TOWNS]),
    ("Geht es um {} oder um etwas anderes?", [PRODUCTS_ACC]),
    ("War das {} oder {}?", [de_time_between(8, 12), de_time_between(13, 18)]),
], 350)

domain_sections["fallback"] = expand([
    ("Das habe ich leider nicht verstanden.", []),
    ("Entschuldigung, das ist gerade technisch nicht möglich.", []),
    ("Können Sie das bitte noch einmal probieren?", []),
    ("Wir haben gerade eine technische Störung.", []),
    ("Das liegt gerade ausserhalb meiner Möglichkeiten.", []),
    ("Ich leite Ihre Anfrage an einen Mitarbeiter weiter.", []),
    ("Entschuldigung, das hat leider nicht geklappt.", []),
    ("Ich kann das gerade leider nicht nachschauen.", []),
    ("Unser System reagiert gerade etwas langsam.", []),
    ("Können Sie es in ein paar Minuten noch einmal probieren?", []),
    ("Ich verstehe Ihre Frage leider nicht ganz.", []),
    ("Es tut mir leid, aber das kann ich nicht lösen.", []),
    ("Ich verbinde Sie mit einem Menschen, wenn Sie möchten.", []),
    ("Dafür bin ich leider nicht die richtige Ansprechperson.", []),
    ("Das kann ich Ihnen am Telefon leider nicht beantworten.", []),
    ("Darf ich Sie zurückrufen, sobald ich mehr weiss?", []),
    ("Ich notiere Ihr Anliegen und leite es weiter.", []),
    ("Momentan habe ich keinen Zugriff auf diese Daten.", []),
    ("Ich kann Ihnen {} leider gerade nicht bestätigen.", [PRODUCTS_ACC]),
    ("{} ist gerade leider nicht verfügbar.", [PRODUCTS_NOM]),
    ("Es tut mir leid, {}, aber das ist gerade nicht verfügbar.", [NAMES]),
    ("Entschuldigung {}, das kann ich gerade leider nicht nachschauen.", [NAMES]),
    ("Unser System hat gerade Probleme mit {}.", [PRODUCTS_DAT]),
    ("Bitte versuchen Sie es nach {} noch einmal.", [de_time_between(9, 17)]),
], 350)

domain_sections["closing"] = expand([
    ("Vielen Dank für Ihren Anruf, einen schönen Tag noch.", []),
    ("Habe ich sonst noch etwas für Sie tun können?", []),
    ("Danke, dass Sie sich für uns entschieden haben.", []),
    ("Wir freuen uns auf Ihren nächsten Besuch.", []),
    ("Bis bald und einen schönen Abend noch.", []),
    ("Vielen Dank für Ihr Verständnis.", []),
    ("Es war mir eine Freude, Ihnen helfen zu dürfen.", []),
    ("Auf Wiedersehen und alles Gute.", []),
    ("Danke für Ihr Vertrauen in uns.", []),
    ("Melden Sie sich gern wieder, wenn etwas ist.", []),
    ("Ich wünsche Ihnen noch einen schönen Rest des Tages.", []),
    ("Danke für Ihre Zeit, auf Wiederhören.", []),
    ("Habe ich Sie mit allen Informationen versorgt?", []),
    ("Es war uns eine Freude, Sie zu bedienen.", []),
    ("Gibt es sonst noch etwas, das ich für Sie klären kann?", []),
    ("Dann wünsche ich Ihnen einen guten Start in die Woche.", []),
    ("Kommen Sie gut nach Hause.", []),
    ("Wir sehen uns dann nächste Woche.", []),
    ("Schönes Wochenende und bis zum nächsten Mal.", []),
    ("Habe ich Ihre Frage {} beantworten können?", [PRODUCTS_ZU]),
    ("Vielen Dank, {}, für Ihr Vertrauen in uns.", [NAMES]),
    ("Wir sehen uns am {}, {}.", [DE_DAYS, NAMES]),
    ("Danke für Ihre Bestellung, {}.", [NAMES]),
], 250)

domain_sections["spelling"] = expand([
    ("Ich buchstabiere Ihren Namen: {}.",
     [lambda: "-".join(RNG.choice(LASTNAMES).upper())]),
    ("Die Adresse ist: {} {}, {}.", [DE_STREETS, de_int(1, 90), DE_TOWNS]),
    ("Die Postleitzahl ist {}.", [de_plz]),
    ("Meine Nummer ist {}.", [de_phone]),
    ("Die E-Mail schreibt sich: {} at firma punkt c-h.",
     [lambda: RNG.choice(LASTNAMES).lower()]),
    ("Ich wiederhole die Adresse: {} {}, {}.",
     [DE_STREETS, de_int(1, 90), DE_TOWNS]),
    ("Die Kundennummer lautet: {}.", [lambda: de_digits(6)]),
    ("Die Strasse schreibt sich: {}.", [DE_STREETS]),
    ("Meine Postfachnummer ist {}.", [lambda: de_digits(4)]),
    ("Die Telefonnummer endet auf {}.", [lambda: de_digits(4)]),
    ("Ich buchstabiere die Gemeinde: {}.",
     [lambda: "-".join(RNG.choice(DE_TOWNS).upper())]),
    ("Die Rechnungsnummer ist CH {}.", [lambda: de_digits(10)]),
    ("Die Postleitzahl von {} ist {}.", [DE_TOWNS, de_plz]),
    ("Ich gebe Ihnen die Nummer noch einmal langsam durch: {}.",
     [lambda: de_digits(6)]),
    ("Die Kontonummer schliesst mit den Ziffern {}.", [lambda: de_digits(4)]),
], 400)

domain_total = write_script(
    Path("data/recording_script_domain.txt"),
    "# Recording script — domain set: voice AI agent for businesses (~5hrs)\n"
    "# STANDARD GERMAN prompts, formal Sie-register. Read each sentence aloud in\n"
    "# your natural Zurich dialect — say it the way you would actually say it on the\n"
    "# phone, don't translate word for word.\n"
    "# Numbers are mostly digits (what the LLM sends) with a minority spelled out.\n"
    "# Format: id|category|sentence",
    [(k, v) for k, v in domain_sections.items()],
)

print(f"base: {base_total} sentences -> data/recording_script_base.txt")
print(f"domain: {domain_total} sentences -> data/recording_script_domain.txt")
print(f"total: {base_total + domain_total} sentences, "
      f"~{(base_total + domain_total) * 4 / 3600:.1f}h at ~4s/sentence")
