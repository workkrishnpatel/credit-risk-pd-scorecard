#!/usr/bin/env python3
"""
Verify zero hyphen characters in README prose and notebook markdown narrative.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_fences_and_inline_code(text: str) -> str:
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]+`", "", text)
    return text


def main() -> None:
    readme = strip_fences_and_inline_code((ROOT / "README.md").read_text(encoding="utf-8"))
    readme_hits = sum(1 for line in readme.splitlines() if "-" in line)

    nb_hits = 0
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        if path.name.startswith("_"):
            continue
        nb = json.loads(path.read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            if cell.get("cell_type") != "markdown":
                continue
            src = "".join(cell.get("source", []))
            if "-" in src:
                nb_hits += 1

    print(f"README prose hyphen lines: {readme_hits}")
    print(f"Notebook markdown cells with hyphen: {nb_hits}")
    assert readme_hits == 0
    assert nb_hits == 0
    print("PASS")


if __name__ == "__main__":
    main()
