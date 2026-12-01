"""What lattice logs, at which level, under the `lattice.*` loggers."""

import dataclasses
import logging
from typing import Any

import httpx
import polars as pl
import pytest
import respx
from pydantic import BaseModel

from lattice import (
    ClientConfig,
    FailureMode,
    LLMClient,
    extract,
    semantic_extract_async,
)
from lattice.client import _TokenBucket

BASE = "http://localhost:8080"


class Item(BaseModel):
    name: str


def _chat(content: str) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _config(**overrides: Any) -> ClientConfig:
    # replace() builds a new ClientConfig, so its validation still runs
    return dataclasses.replace(
        ClientConfig(
            base_url=BASE,
            model="m",
            rpm=10_000,
            tpm=10_000_000,
            backoff_base_seconds=0.0,
        ),
        **overrides,
    )


def _records(caplog, logger: str, level: int) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == logger and r.levelno == level
    ]


def test_the_package_logger_only_has_a_null_handler():
    handlers = logging.getLogger("lattice").handlers
    assert [type(h) for h in handlers] == [logging.NullHandler]


@pytest.mark.asyncio
async def test_each_retry_is_a_warning_with_its_reason(caplog):
    caplog.set_level(logging.DEBUG, logger="lattice")
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.ConnectError("refused"),
                httpx.Response(200, json=_chat("ok")),
            ]
        )
        async with LLMClient(_config(max_retries=3)) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
    warnings = _records(caplog, "lattice.client", logging.WARNING)
    assert len(warnings) == 3
    assert warnings[0].startswith("attempt 1 of 4 failed (HTTP 503): retrying in")
    assert "(HTTP 429)" in warnings[1]
    assert warnings[1].endswith("as the server asked")
    assert "(ConnectError)" in warnings[2]


@pytest.mark.asyncio
async def test_a_successful_first_attempt_logs_nothing(caplog):
    caplog.set_level(logging.DEBUG, logger="lattice")
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat("ok"))
        )
        async with LLMClient(_config()) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
    assert [r for r in caplog.records if r.name.startswith("lattice")] == []


@pytest.mark.asyncio
async def test_a_request_larger_than_the_limit_is_warned_about(caplog):
    caplog.set_level(logging.WARNING, logger="lattice")
    bucket = _TokenBucket(100, name="tokens")
    await bucket.acquire(250)
    assert _records(caplog, "lattice.client", logging.WARNING) == [
        "request needs 250 tokens, more than the whole limit of 100 per minute: "
        "sending it without throttling"
    ]


@pytest.mark.asyncio
async def test_rate_limit_waits_are_debug(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG, logger="lattice")
    now = [0.0]

    async def fake_sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("lattice.client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    bucket = _TokenBucket(60, name="requests")
    await bucket.acquire(60)
    await bucket.acquire(6)
    assert _records(caplog, "lattice.client", logging.DEBUG) == [
        "rate limit: waiting 6.00s for requests capacity"
    ]


@pytest.mark.asyncio
async def test_validation_retries_are_debug_and_giving_up_is_info(caplog):
    caplog.set_level(logging.DEBUG, logger="lattice")
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat("not json"))
        )
        async with LLMClient(_config()) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Item,
                failure_mode=FailureMode.NONE,
                max_validation_retries=1,
            )
    assert result is None
    debug = _records(caplog, "lattice.extract", logging.DEBUG)
    assert len(debug) == 2
    assert debug[0].startswith("Item: response failed validation (attempt 1 of 2): ")
    assert _records(caplog, "lattice.extract", logging.INFO) == [
        "Item: no valid response after 2 attempts, returning None"
    ]


@pytest.mark.asyncio
async def test_raise_mode_does_not_log_what_it_raises(caplog):
    caplog.set_level(logging.INFO, logger="lattice")
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat("not json"))
        )
        async with LLMClient(_config()) as client:
            with pytest.raises(Exception, match="extraction failed"):
                await extract(
                    client,
                    prompt="x",
                    schema=Item,
                    failure_mode=FailureMode.RAISE,
                    max_validation_retries=0,
                )
    assert _records(caplog, "lattice.extract", logging.INFO) == []


@pytest.mark.asyncio
async def test_batch_summary_counts_extracted_null_and_failed_rows(caplog):
    caplog.set_level(logging.INFO, logger="lattice")

    def handler(request: httpx.Request) -> httpx.Response:
        if b"bad" in request.content:
            return httpx.Response(200, json=_chat("nope"))
        return httpx.Response(200, json=_chat('{"name": "n"}'))

    df = pl.DataFrame({"text": ["a", None, "bad", "b"]})
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        async with LLMClient(_config()) as client:
            await semantic_extract_async(
                df,
                text_column="text",
                output_column="items",
                client=client,
                schema=Item,
                prompt_template="{text}",
                failure_mode=FailureMode.NONE,
                max_validation_retries=0,
            )
    assert _records(caplog, "lattice.polars_ext", logging.INFO) == [
        "items: 4 rows (3 distinct texts), 2 extracted, 1 null input, "
        "1 without a valid response"
    ]


@pytest.mark.asyncio
async def test_stopping_a_batch_is_a_warning_with_rows_not_started(caplog):
    caplog.set_level(logging.WARNING, logger="lattice")
    df = pl.DataFrame({"text": ["bad", "a", "b", "c"]})
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat("nope"))
        )
        async with LLMClient(_config(max_concurrency=1)) as client:
            with pytest.raises(Exception, match="extraction failed"):
                await semantic_extract_async(
                    df,
                    text_column="text",
                    output_column="items",
                    client=client,
                    schema=Item,
                    prompt_template="{text}",
                    failure_mode=FailureMode.RAISE,
                    max_validation_retries=0,
                )
    assert _records(caplog, "lattice.polars_ext", logging.WARNING) == [
        "row 0 failed (ExtractionError): stopping, 3 of 4 distinct texts not started"
    ]
