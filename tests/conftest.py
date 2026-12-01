"""Shared fixtures."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx


def _example(schema: dict[str, Any], defs: dict[str, Any] | None = None) -> Any:
    """A value that validates against a JSON schema as Pydantic writes them:
    objects, arrays, $ref into $defs, enums and consts, anyOf with null."""
    defs = {**(defs or {}), **schema.get("$defs", {})}
    if "$ref" in schema:
        return _example(defs[schema["$ref"].rsplit("/", 1)[-1]], defs)
    if "anyOf" in schema:
        options = [s for s in schema["anyOf"] if s.get("type") != "null"]
        return _example(options[0], defs) if options else None
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type", "")
    if kind == "object":
        return {
            name: _example(prop, defs)
            for name, prop in schema.get("properties", {}).items()
        }
    if kind == "array":
        return [_example(schema.get("items", {}), defs)]
    return {
        "string": "example",
        "number": 0.9,
        "integer": 1,
        "boolean": True,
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


def _embedding(text: str) -> list[float]:
    """A stand-in embedding: texts sharing words get similar vectors."""
    vector = [0.0] * 16
    for word in text.lower().split():
        vector[sum(map(ord, word)) % 16] += 1.0
    return vector if any(vector) else [1.0] + [0.0] * 15


def _embed(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    texts = body["input"]
    return httpx.Response(
        200,
        json={
            "model": body.get("model", ""),
            "data": [
                {"index": i, "embedding": _embedding(t)} for i, t in enumerate(texts)
            ],
            "usage": {"prompt_tokens": 4 * len(texts), "total_tokens": 4 * len(texts)},
        },
    )


@pytest.fixture
def mock_llm() -> Iterator[respx.MockRouter]:
    """Any OpenAI-compatible endpoint, on any host: every POST to
    .../v1/chat/completions is answered, with JSON that fits the requested
    schema when the request carries a json_schema response_format, and
    every POST to .../v1/embeddings with one vector per input."""
    with respx.mock(assert_all_called=False) as mock:
        mock.post(url__regex=r"/v1/chat/completions$").mock(side_effect=_answer)
        mock.post(url__regex=r"/v1/embeddings$").mock(side_effect=_embed)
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
