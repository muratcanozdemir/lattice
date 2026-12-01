"""Run every Python example in README.md, so the docs can't silently go stale.

Each fenced ```python block runs on its own, in a fresh namespace and a
temporary working directory, against a mocked OpenAI-compatible endpoint:
any POST to .../v1/chat/completions is answered, with JSON that fits the
requested schema when the request carries a json_schema response_format.
A block fails the test if it raises, so examples should assert what they
show. A block is skipped when the line just before it is

    <!-- docs-test: skip -->

(the same marker as our other repositories' doc runners).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

README = Path(__file__).resolve().parent.parent / "README.md"
FENCE = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
SKIP = "<!-- docs-test: skip -->"


def _python_blocks() -> list[tuple[int, str]]:
    text = README.read_text(encoding="utf-8")
    blocks = []
    for match in FENCE.finditer(text):
        if match.group(1) != "python":
            continue
        before = text[: match.start()].rstrip().rsplit("\n", 1)[-1].strip()
        if before == SKIP:
            continue
        line = text[: match.start()].count("\n") + 1
        blocks.append((line, match.group(2)))
    return blocks


def _example(schema: dict[str, Any]) -> Any:
    """A value that validates against a (flat) JSON schema."""
    if "anyOf" in schema:
        options = [s for s in schema["anyOf"] if s.get("type") != "null"]
        return _example(options[0]) if options else None
    kind = schema.get("type", "")
    if kind == "object":
        return {name: _example(prop) for name, prop in schema["properties"].items()}
    return {
        "string": "example",
        "number": 0.9,
        "integer": 1,
        "boolean": True,
        "array": [],
    }.get(kind)


def _answer(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema":
        content = json.dumps(_example(response_format["json_schema"]["schema"]))
    else:
        content = "A quick brown fox jumps over a lazy dog."
    return httpx.Response(
        200,
        json={
            "model": body.get("model", ""),
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
    )


@pytest.fixture
def isolated_logging():
    """Examples may configure logging; put it back afterwards."""
    root = logging.getLogger()
    lattice = logging.getLogger("lattice")
    saved = (root.level, list(root.handlers), lattice.level)
    yield
    root.setLevel(saved[0])
    root.handlers[:] = saved[1]
    lattice.setLevel(saved[2])


BLOCKS = _python_blocks()


def test_the_readme_has_python_examples():
    assert len(BLOCKS) >= 6


@pytest.mark.usefixtures("isolated_logging")
@pytest.mark.parametrize(
    ("line", "code"), BLOCKS, ids=[f"README.md:{line}" for line, _ in BLOCKS]
)
def test_readme_example_runs(line, code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with respx.mock(assert_all_called=False) as mock:
        mock.post(url__regex=r"/v1/chat/completions$").mock(side_effect=_answer)
        exec(compile(code, f"README.md:{line}", "exec"), {"__name__": "__main__"})
