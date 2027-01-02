"""Check README addresses for PyPI, which shows the file without the repository."""

import re
from pathlib import Path

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_has_no_relative_pictures_or_links():
    """Relative addresses work on GitHub only, so PyPI would show broken pictures."""
    text = README.read_text(encoding="utf-8")
    found = re.findall(r'(?:src|srcset|href)="([^"]*)"|\]\(([^)\s]*)\)', text)
    addresses = [tag or link for tag, link in found]
    relative = [a for a in addresses if not a.startswith(("https://", "#"))]
    assert len(addresses) > 20
    assert relative == []
