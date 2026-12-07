import re
from pathlib import Path

SPIKE = Path(__file__).parents[3] / "docs" / "spikes" / "s1-haru-german.md"
DIMENSIONS = [
    "Standard German quality",
    "Understanding Zurich German",
    "Speaking Zurich German",
    "Turn-taking",
    "Voice match",
]


def session_tables(text):
    """Rows of each '### Session N' score table: {n: {dimension: [speaker_a]}}.

    Founder 2026-11-30: solo, speaker_b unavailable, so speaker_a is the only scorer.
    """
    tables = {}
    for m in re.finditer(r"^### Session (\d)\b(.*?)(?=^### |^## |\Z)", text, re.S | re.M):
        rows = {}
        for line in m.group(2).splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0] in DIMENSIONS:
                rows[cells[0]] = cells[1:]
        tables[int(m.group(1))] = rows
    return tables


def test_anchors_at_the_top_for_every_dimension():
    text = SPIKE.read_text()
    anchors = text.split("### Session 1")[0]
    for d in DIMENSIONS:
        assert f"| {d} |" in anchors


def test_four_sessions_with_one_scorer_and_4_na():
    tables = session_tables(SPIKE.read_text())
    assert sorted(tables) == [1, 2, 3, 4]
    na = 0
    for n, rows in tables.items():
        assert list(rows) == DIMENSIONS, n
        for d, cells in rows.items():
            assert len(cells) == 1
            na += cells.count("n/a")
        skip = "Understanding Zurich German" if n in (1, 2) else "Standard German quality"
        assert rows[skip] == ["n/a"]
    assert na == 4


def test_every_scored_cell_holds_a_1_to_5_score_or_range():
    score = re.compile(r"^[1-5](-[1-5])?$")
    for n, rows in session_tables(SPIKE.read_text()).items():
        for d, cells in rows.items():
            for cell in cells:
                assert cell == "n/a" or score.match(cell), (n, d, cell)


def test_tallies_timing_cost_and_three_verdict_lines():
    text = SPIKE.read_text()
    for heading in ("## C3", "## C5", "## C1", "## C2", "## C7", "## Verdict"):
        assert heading in text
    verdict = text.split("## Verdict")[1]
    for label in ("(a)", "(b)", "(c)"):
        line = next(l for l in verdict.splitlines() if l.startswith(f"- {label}"))
        assert line.split(":", 1)[1].strip(), label
