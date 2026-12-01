"""Run every Python example in README.md and docs/, so the docs can't
silently go stale.

Each fenced ```python block runs on its own, in a fresh namespace and a
temporary working directory, against the `mock_llm` endpoint (see
conftest.py). A block fails the test if it raises, so examples should
assert what they show. A block is skipped when the line just before it is

    <!-- docs-test: skip -->

(the same marker as our other repositories' doc runners).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
FENCE = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
SKIP = "<!-- docs-test: skip -->"


def _python_blocks() -> list[tuple[str, str]]:
    blocks = []
    for page in PAGES:
        if page.is_symlink():
            continue
        text = page.read_text(encoding="utf-8")
        for match in FENCE.finditer(text):
            if match.group(1) != "python":
                continue
            before = text[: match.start()].rstrip().rsplit("\n", 1)[-1].strip()
            if before == SKIP:
                continue
            line = text[: match.start()].count("\n") + 1
            blocks.append((f"{page.relative_to(ROOT)}:{line}", match.group(2)))
    return blocks


BLOCKS = _python_blocks()


def test_the_docs_have_python_examples():
    assert len(BLOCKS) >= 6


@pytest.mark.usefixtures("mock_llm", "isolated_logging")
@pytest.mark.parametrize(("where", "code"), BLOCKS, ids=[where for where, _ in BLOCKS])
def test_doc_example_runs(where, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # dont_inherit: run the example with its own __future__ imports, not this
    # file's (deferred annotations would leave pydantic unable to resolve
    # the example's types, which live in this namespace, not in __main__)
    exec(compile(code, where, "exec", dont_inherit=True), {"__name__": "__main__"})
