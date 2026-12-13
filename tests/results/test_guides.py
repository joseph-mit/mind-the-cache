"""Verify the paths and section links a reader follows from the project guides."""

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("src/**/*.md")])


@pytest.mark.parametrize("guide", GUIDES, ids=[str(p.relative_to(ROOT)) for p in GUIDES])
def test_local_destinations(guide):
    text = guide.read_text(encoding="utf8")
    references = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'(?:href|src)="([^"]+)"', text)
    for ref in references:
        if ref.startswith(("http:", "https:", "mailto:")):
            continue
        name, _, fragment = ref.partition("#")
        destination = (guide.parent / name).resolve() if name else guide
        assert destination.is_relative_to(ROOT) and destination.exists(), ref
        if fragment and destination.suffix == ".md":
            headings = re.findall(r"^#+\s+(.+)", destination.read_text(encoding="utf8"), re.MULTILINE)
            ids = {re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-") for heading in headings}
            assert fragment in ids, ref
