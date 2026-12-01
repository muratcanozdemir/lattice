"""Shared fixtures."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx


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
def mock_llm() -> Iterator[respx.MockRouter]:
    """Any OpenAI-compatible endpoint, on any host: every POST to
    .../v1/chat/completions is answered, with JSON that fits the requested
    schema when the request carries a json_schema response_format."""
    with respx.mock(assert_all_called=False) as mock:
        mock.post(url__regex=r"/v1/chat/completions$").mock(side_effect=_answer)
        yield mock


@pytest.fixture
def isolated_logging() -> Iterator[None]:
    """Code under test may configure logging; put it back afterwards."""
    root = logging.getLogger()
    lattice = logging.getLogger("lattice")
    saved = (root.level, list(root.handlers), lattice.level)
    yield
    root.setLevel(saved[0])
    root.handlers[:] = saved[1]
    lattice.setLevel(saved[2])
