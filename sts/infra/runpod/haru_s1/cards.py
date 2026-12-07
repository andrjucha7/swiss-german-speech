"""Install the S1 German character cards into Haru's preset list.

Haru's web client offers the presets in ``haru/assets/cards/<lang>.json``.
``merge_presets`` puts our four session cards first and keeps Haru's own.
``render_card`` mirrors ``haru.prompt.render_card`` (commit 7fe6b76) so the
card can be checked on the Mac without torch.

Usage on the pod:  python -m haru_s1.cards <installed de.json> <card_de.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

CARD_FIELDS = ("persona", "name", "gender", "backchannel", "other_name", "relationship", "situation")


def render_card(card: dict[str, Any], template: dict[str, Any]) -> str:
    lines = [template["lead"]]
    for key in CARD_FIELDS:
        value = str(card.get(key) or "").strip()
        if key in ("gender", "backchannel"):
            value = template[key].get(value, "")
        if value:
            lines += [template["headers"][key], value]
    return "\n".join(lines)


def merge_presets(installed: dict[str, Any], ours: dict[str, Any]) -> dict[str, Any]:
    merged = dict(ours)
    for key, card in installed.items():
        if key not in ours:
            merged[key] = card
    return merged


def main(argv: list[str]) -> int:
    installed_path, ours_path = Path(argv[0]), Path(argv[1])
    installed = json.loads(installed_path.read_text(encoding="utf-8"))
    ours = json.loads(ours_path.read_text(encoding="utf-8"))
    merged = merge_presets(installed, ours)
    installed_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"cards: {len(ours)} S1 presets installed in {installed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
