import json
from pathlib import Path

from haru_s1.cards import CARD_FIELDS, merge_presets, render_card

CARD_DE = Path(__file__).parents[1] / "card_de.json"

# Copied from Haru assets/card_templates.json (templates.de) at commit 7fe6b76.
DE_TEMPLATE = {
    "lead": "Du bist die unten beschriebene Person und sprichst mit der anderen Person.",
    "headers": {
        "persona": "[Deine Persona]",
        "name": "[Dein Name]",
        "gender": "[Dein Geschlecht]",
        "backchannel": "[Deine kurzen Rückmeldungen]",
        "other_name": "[Name der anderen Person]",
        "relationship": "[Beziehung]",
        "situation": "[Situation]",
    },
    "gender": {"female": "weiblich", "male": "männlich"},
    "backchannel": {"low": "wenige", "mid": "mittel", "high": "häufig"},
}

# Session order from docs/spikes/s1-session-protocol.md: (preset id, model voice, speaker)
SESSIONS = [
    ("s1-1_speaker_a_hochdeutsch", "speaker_a", "speaker_b"),
    ("s1-2_speaker_b_hochdeutsch", "speaker_b", "speaker_a"),
    ("s1-3_speaker_a_zueritueuetsch", "speaker_a", "speaker_b"),
    ("s1-4_speaker_b_zueritueuetsch", "speaker_b", "speaker_a"),
]


def load():
    return json.loads(CARD_DE.read_text(encoding="utf-8"))


def test_one_preset_per_session_in_protocol_order():
    assert list(load()) == [sid for sid, _, _ in SESSIONS]


def test_every_preset_fills_every_field():
    for card in load().values():
        assert set(card) == set(CARD_FIELDS)
        assert all(str(card[k]).strip() for k in CARD_FIELDS)


def test_fields_match_protocol_table():
    cards = load()
    for sid, voice, speaker in SESSIONS:
        card = cards[sid]
        assert card["name"] == voice
        assert card["other_name"] == speaker
        assert card["gender"] == "male"
        assert card["backchannel"] == "mid"
        assert card["relationship"] == "Arbeitskollege"
        assert card["persona"] == "Arbeitskollege in einem Zürcher Team, locker, direkt"


def test_voices_differ_only_in_names():
    cards = load()
    for a, b in ((0, 1), (2, 3)):
        ca, cb = cards[SESSIONS[a][0]], cards[SESSIONS[b][0]]
        rest = [k for k in CARD_FIELDS if k not in ("name", "other_name")]
        assert {k: ca[k] for k in rest} == {k: cb[k] for k in rest}


def test_topics_per_language():
    cards = load()
    std = cards["s1-1_speaker_a_hochdeutsch"]["situation"]
    zh = cards["s1-3_speaker_a_zueritueuetsch"]["situation"]
    assert "Prioritäten" in std and "Hochdeutsch" in std
    assert "Wochenende" in zh and "Restaurant" in zh and "Zürichdeutsch" in zh


def test_renders_with_german_template():
    text = render_card(load()["s1-1_speaker_a_hochdeutsch"], DE_TEMPLATE)
    lines = text.split("\n")
    assert lines[0] == DE_TEMPLATE["lead"]
    assert lines[lines.index("[Dein Geschlecht]") + 1] == "männlich"
    assert lines[lines.index("[Deine kurzen Rückmeldungen]") + 1] == "mittel"
    assert lines[lines.index("[Dein Name]") + 1] == "speaker_a"
    assert lines[lines.index("[Name der anderen Person]") + 1] == "speaker_b"


def test_merge_keeps_upstream_presets_and_puts_ours_first():
    installed = {"chat": {"name": "Haru"}, "s1-1_speaker_a_hochdeutsch": {"name": "old"}}
    merged = merge_presets(installed, load())
    assert list(merged)[:4] == [sid for sid, _, _ in SESSIONS]
    assert merged["chat"] == {"name": "Haru"}
    assert merged["s1-1_speaker_a_hochdeutsch"]["name"] == "speaker_a"


def test_merge_is_idempotent():
    once = merge_presets({"chat": {"name": "Haru"}}, load())
    assert merge_presets(once, load()) == once
