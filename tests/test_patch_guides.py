"""Check patch documentation without loading compilers or running device tests."""

import re
from pathlib import Path

from tt_trace.artifacts import WORKSPACE

PATCHES = WORKSPACE / "patches"


def test_patch_guides():
    for path in PATCHES.rglob("*.patch"):
        category = path.relative_to(PATCHES).parts[0]
        folder = path.parent if category == "fixes" else path.parent.parent
        guide = folder / "README.md"
        text = guide.read_text()
        sections = set(re.findall(r"^## (.+)$", text, re.MULTILINE))
        required = {"Problem", "Solution", "Performance", "Validation"}
        if category == "archive":
            required.add("Retirement decision")
        if category == "fixes":
            required.add("Upstream status")
        assert not required - sections, (guide, required - sections)
        assert f"]({path.relative_to(folder)})" in text, path


def anchors(file: Path):
    for title in re.findall(r"^#+ (.+)$", file.read_text(), re.MULTILINE):
        yield re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


def test_patch_guide_links():
    for guide in PATCHES.rglob("README.md"):
        text = guide.read_text()
        assert not re.search(r"\b(?:formerly|formally|tested as)\s+`", text, re.IGNORECASE), guide
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("https://", "http://")):
                continue
            relative, _, anchor = link.partition("#")
            target = (guide.parent / relative).resolve() if relative else guide
            assert target.exists(), (guide, link)
            if anchor and target.suffix == ".md":
                assert anchor in anchors(target), (guide, link)
