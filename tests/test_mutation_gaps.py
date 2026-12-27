"""Behaviour that mutation testing showed no test would notice losing.

See docs/mutation-testing.md.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import polars as pl
import pytest
import respx
from pydantic import BaseModel

from lattice import (
    ClientConfig,
    ExtractionError,
    FailureMode,
    LLMClient,
    extract,
    semantic_embed,
    semantic_embed_async,
    semantic_extract,
    write_snapshot,
)
from lattice.client import _TokenBucket

BASE = "http://localhost:8080"


class Answer(BaseModel):
    word: str


def _config(**overrides) -> ClientConfig:
    settings = {"base_url": BASE, "model": "m", "max_retries": 0, "rpm": 10_000}
    return ClientConfig(**{**settings, **overrides})


def _chat(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}], "usage": {}},
    )


def _embeddings(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(
        200,
        json={
            "data": [{"index": i, "embedding": [1.0]} for i in range(len(texts))],
            "usage": {"prompt_tokens": 70, "total_tokens": 70},
        },
    )


def _sent(route: respx.Route) -> list[dict]:
    return [json.loads(call.request.content) for call in route.calls]


def _extract_frame(**options) -> pl.DataFrame:
    return semantic_extract(
        pl.DataFrame({"text": ["hello"]}),
        text_column="text",
        output_column="out",
        client=LLMClient(_config()),
        schema=Answer,
        prompt_template="{text}",
        **options,
    )


@respx.mock
def test_sync_semantic_extract_passes_its_options_on() -> None:
    route = respx.post(f"{BASE}/v1/chat/completions").mock(return_value=_chat("no"))
    out = _extract_frame(
        failure_mode=FailureMode.NONE,
        max_validation_retries=0,
        system_prompt="Be brief.",
    )
    assert out["out"].to_list() == [{"word": None}]
    [payload] = _sent(route)
    assert payload["messages"][0] == {"role": "system", "content": "Be brief."}


@respx.mock
def test_extraction_defaults_and_the_schema_is_strict() -> None:
    route = respx.post(f"{BASE}/v1/chat/completions").mock(return_value=_chat("no"))
    with pytest.raises(ExtractionError):
        _extract_frame(failure_mode=FailureMode.RAISE)
    payloads = _sent(route)
    assert len(payloads) == 3  # the first call and two validation retries
    assert payloads[0]["temperature"] == 0.0
    assert payloads[0]["response_format"]["json_schema"]["strict"] is True


@respx.mock
async def test_extract_defaults_to_temperature_zero_and_two_retries() -> None:
    route = respx.post(f"{BASE}/v1/chat/completions").mock(return_value=_chat("no"))
    async with LLMClient(_config()) as client:
        result = await extract(
            client, prompt="p", schema=Answer, failure_mode=FailureMode.NONE
        )
    assert result is None
    assert [p["temperature"] for p in _sent(route)] == [0.0] * 3


@pytest.mark.parametrize("sync", [True, False])
@respx.mock
def test_semantic_embed_passes_model_and_dimensions_on(sync: bool) -> None:
    route = respx.post(f"{BASE}/v1/embeddings").mock(side_effect=_embeddings)
    client = LLMClient(_config())
    frame = pl.DataFrame({"text": [str(n) for n in range(65)]})
    options: dict[str, Any] = {
        "text_column": "text",
        "output_column": "vector",
        "client": client,
        "model": "embedder",
        "dimensions": 1,  # the smallest allowed
        "batch_size": 40,
    }
    if sync:
        semantic_embed(frame, **options)
    else:
        asyncio.run(semantic_embed_async(frame, **options))
    payloads = _sent(route)
    assert sorted(len(p["input"]) for p in payloads) == [25, 40]
    assert {(p["model"], p["dimensions"]) for p in payloads} == {("embedder", 1)}


@respx.mock
async def test_requests_are_json_and_use_the_configured_timeout() -> None:
    route = respx.post(f"{BASE}/v1/chat/completions").mock(return_value=_chat("hi"))
    async with LLMClient(_config(timeout_seconds=7.0)) as client:
        await client.acomplete([{"role": "user", "content": "p"}])
    request = route.calls.last.request
    assert request.headers["content-type"] == "application/json"
    assert request.extensions["timeout"]["read"] == 7.0


async def test_the_bucket_waits_for_exactly_the_missing_capacity(monkeypatch) -> None:
    now = [0.0]
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("lattice.client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("lattice.client.asyncio.sleep", sleep)
    bucket = _TokenBucket(120.0)  # two a second
    await bucket.acquire(100)
    await bucket.acquire(60)  # 20 left, so 40 short
    assert waits == [pytest.approx(20.0)]


@respx.mock
async def test_the_token_limit_is_charged_what_the_server_reports(monkeypatch) -> None:
    respx.post(f"{BASE}/v1/embeddings").mock(side_effect=_embeddings)
    monkeypatch.setattr("lattice.client.time.monotonic", lambda: 0.0)  # no refill
    async with LLMClient(_config(tpm=1000)) as client:
        await client.aembed(["a"])  # reserves 1, the server reports 70
        assert client._tpm_bucket._tokens == 930


async def test_a_free_embedding_model_and_an_empty_input() -> None:
    client = LLMClient(_config(embedding_price_per_1k=0.0))
    result = await client.aembed([], model="embedder")
    usage = result.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        0,
        0,
        0,
    )
    assert (usage.cost_usd, result.model, result.raw) == (0.0, "embedder", {})


def test_the_default_snapshot_time_is_utc(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TZ", "Etc/GMT-14")  # far enough from UTC to show
    import time

    time.tzset()
    try:
        path = write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    finally:
        monkeypatch.undo()
        time.tzset()
    stamp = path.stem.removeprefix("t_")
    written = datetime.strptime(stamp[:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
    assert abs(datetime.now(UTC) - written) < timedelta(minutes=5)


async def test_without_an_embedding_price_there_is_no_cost() -> None:
    result = await LLMClient(_config()).aembed([])
    assert result.usage.cost_usd is None
