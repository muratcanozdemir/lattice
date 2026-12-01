"""LLMClient.aembed and semantic_embed: POST /v1/embeddings."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging

import httpx
import polars as pl
import pytest
import respx

from lattice import (
    ClientConfig,
    LLMClient,
    LLMError,
    MetricsCollector,
    semantic_embed,
    semantic_embed_async,
    sim_join,
)

BASE = "http://localhost:8080"


def _config(**overrides) -> ClientConfig:
    base = ClientConfig(
        base_url=BASE, model="chat-model", max_retries=0, rpm=10_000, tpm=10_000_000
    )
    return dataclasses.replace(base, **overrides)


def _vector(text: str) -> list[float]:
    """A deterministic vector per text, so results can be traced back."""
    return [float(len(text)), float(sum(map(ord, text)) % 97), 1.0]


def _embeddings(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": body["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": _vector(t)}
                for i, t in enumerate(body["input"])
            ],
            "usage": {
                "prompt_tokens": 5 * len(body["input"]),
                "total_tokens": 5 * len(body["input"]),
            },
        },
    )


def _inputs(route) -> list[list[str]]:
    return [json.loads(c.request.content)["input"] for c in route.calls]


# --- aembed -------------------------------------------------------------


@pytest.mark.asyncio
async def test_aembed_returns_one_vector_per_text_in_order():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/embeddings").mock(side_effect=_embeddings)
        async with LLMClient(_config()) as client:
            result = await client.aembed(["cat", "rocket"])
    assert result.vectors == [_vector("cat"), _vector("rocket")]
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 0
    assert result.usage.cost_usd is None
    assert json.loads(route.calls[0].request.content) == {
        "model": "chat-model",
        "input": ["cat", "rocket"],
    }


@pytest.mark.asyncio
async def test_aembed_puts_out_of_order_items_back_by_index():
    def shuffled(request: httpx.Request) -> httpx.Response:
        body = json.loads(_embeddings(request).content)
        body["data"].reverse()
        return httpx.Response(200, json=body)

    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/embeddings").mock(side_effect=shuffled)
        async with LLMClient(_config()) as client:
            result = await client.aembed(["a", "bb", "ccc"])
    assert result.vectors == [_vector("a"), _vector("bb"), _vector("ccc")]


@pytest.mark.asyncio
async def test_aembed_without_indexes_keeps_the_order_given():
    def no_index(request: httpx.Request) -> httpx.Response:
        body = json.loads(_embeddings(request).content)
        for item in body["data"]:
            del item["index"]
        return httpx.Response(200, json=body)

    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/embeddings").mock(side_effect=no_index)
        async with LLMClient(_config()) as client:
            result = await client.aembed(["a", "bb"])
    assert result.vectors == [_vector("a"), _vector("bb")]


@pytest.mark.asyncio
async def test_aembed_model_dimensions_and_extra_body():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/embeddings").mock(side_effect=_embeddings)
        async with LLMClient(_config(embedding_model="embed-small")) as client:
            first = await client.aembed(["x"], dimensions=256)
            await client.aembed(["x"], model="embed-large", extra_body={"user": "u1"})
    bodies = [json.loads(c.request.content) for c in route.calls]
    assert bodies[0] == {"model": "embed-small", "input": ["x"], "dimensions": 256}
    assert bodies[1] == {"model": "embed-large", "input": ["x"], "user": "u1"}
    assert first.model == "embed-small"


@pytest.mark.asyncio
async def test_aembed_of_nothing_makes_no_request():
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/embeddings").mock(side_effect=_embeddings)
        async with LLMClient(_config(embedding_price_per_1k=0.02)) as client:
            result = await client.aembed([])
    assert result.vectors == []
    assert result.usage.cost_usd == 0.0
    assert route.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("texts", "error"),
    [("one string", TypeError), (["ok", 3], TypeError), (["ok", None], TypeError)],
)
async def test_aembed_rejects_inputs_that_are_not_strings(texts, error):
    async with LLMClient(_config()) as client:
        with pytest.raises(error):
            await client.aembed(texts)


@pytest.mark.asyncio
async def test_aembed_rejects_non_positive_dimensions():
    async with LLMClient(_config()) as client:
        with pytest.raises(ValueError, match="dimensions"):
            await client.aembed(["x"], dimensions=0)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"data": "nope"},
        {"data": [{"index": 0}]},
        {"data": [{"index": 0, "embedding": ["a", "b"]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [2.0]}]},
        {"data": [{"index": 0, "embedding": []}]},
    ],
    ids=[
        "no data",
        "data not a list",
        "no embedding",
        "not numbers",
        "too many",
        "empty vector",
    ],
)
@pytest.mark.asyncio
async def test_aembed_malformed_responses_raise_llm_error_and_count_as_failures(body):
    metrics = MetricsCollector()
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/embeddings").mock(return_value=httpx.Response(200, json=body))
        async with LLMClient(_config(tpm=1_000), metrics=metrics) as client:
            with pytest.raises(LLMError):
                await client.aembed(["x"])
            # the reservation was given back
            assert client._tpm_bucket._tokens == pytest.approx(1_000, abs=1)
    assert metrics.metrics.num_failed_calls == 1


@pytest.mark.asyncio
async def test_aembed_retries_like_acomplete_and_counts_usage_and_cost():
    metrics = MetricsCollector()
    with respx.mock(base_url=BASE) as mock:
        answers = iter([httpx.Response(503)])

        def unavailable_then_ok(request: httpx.Request) -> httpx.Response:
            return next(answers, None) or _embeddings(request)

        route = mock.post("/v1/embeddings").mock(side_effect=unavailable_then_ok)
        config = _config(
            max_retries=1, backoff_base_seconds=0, embedding_price_per_1k=0.1
        )
        async with LLMClient(config, metrics=metrics) as client:
            result = await client.aembed(["a", "b"])
    assert route.call_count == 2
    assert result.usage.cost_usd == pytest.approx(10 / 1000 * 0.1)
    totals = metrics.metrics
    assert (
        totals.num_calls,
        totals.total_prompt_tokens,
        totals.total_completion_tokens,
    ) == (1, 10, 0)
    assert totals.total_cost_usd == pytest.approx(0.001)


@pytest.mark.asyncio
async def test_aembed_missing_usage_counts_zero_tokens_and_keeps_the_reservation():
    def no_usage(request: httpx.Request) -> httpx.Response:
        body = json.loads(_embeddings(request).content)
        del body["usage"]
        return httpx.Response(200, json=body)

    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/embeddings").mock(side_effect=no_usage)
        async with LLMClient(_config(tpm=1_000)) as client:
            result = await client.aembed(["x" * 400])
            assert result.usage.total_tokens == 0
            assert client._tpm_bucket._tokens == pytest.approx(1_000 - 100, abs=1)


@pytest.mark.asyncio
async def test_cancelled_aembed_gives_its_reservation_back():
    started = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return _embeddings(request)

    # the call is cancelled inside the handler, so respx never records it
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.post("/v1/embeddings").mock(side_effect=slow)
        async with LLMClient(_config(tpm=1_000)) as client:
            task = asyncio.create_task(client.aembed(["x" * 400]))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert client._tpm_bucket._tokens == pytest.approx(1_000, abs=1)


def test_negative_embedding_price_is_refused():
    with pytest.raises(ValueError, match="embedding_price_per_1k"):
        _config(embedding_price_per_1k=-0.1)


# --- semantic_embed -----------------------------------------------------


async def _embed(df, **kwargs):
    kwargs.setdefault("text_column", "text")
    kwargs.setdefault("output_column", "vec")
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/embeddings").mock(side_effect=_embeddings)
        async with LLMClient(
            _config(max_concurrency=kwargs.pop("max_concurrency", 8))
        ) as client:
            result = await semantic_embed_async(df, client=client, **kwargs)
    return result, route


@pytest.mark.asyncio
async def test_semantic_embed_adds_a_vector_column_null_for_null_text():
    df = pl.DataFrame({"id": [1, 2, 3], "text": ["cat", None, "rocket"]})
    result, route = await _embed(df)
    assert result.columns == ["id", "text", "vec"]
    assert result.schema["vec"] == pl.List(pl.Float64)
    assert result["vec"].to_list() == [_vector("cat"), None, _vector("rocket")]
    assert _inputs(route) == [["cat", "rocket"]]


@pytest.mark.asyncio
async def test_semantic_embed_embeds_each_distinct_text_once_in_batches():
    texts = [f"t{i % 5}" for i in range(23)]  # 5 distinct texts
    result, route = await _embed(
        pl.DataFrame({"text": texts}), batch_size=2, max_concurrency=1
    )
    assert _inputs(route) == [["t0", "t1"], ["t2", "t3"], ["t4"]]
    assert result["vec"].to_list() == [_vector(t) for t in texts]


@pytest.mark.asyncio
async def test_semantic_embed_formats_non_string_values_with_str():
    result, route = await _embed(pl.DataFrame({"n": [10, 20, 10]}), text_column="n")
    assert _inputs(route) == [["10", "20"]]
    assert result["vec"].to_list() == [_vector("10"), _vector("20"), _vector("10")]


@pytest.mark.asyncio
async def test_semantic_embed_of_an_empty_frame_is_a_typed_empty_column():
    result, route = await _embed(pl.DataFrame({"text": []}, schema={"text": pl.Utf8}))
    assert result.schema["vec"] == pl.List(pl.Float64)
    assert result.height == 0
    assert route.call_count == 0


@pytest.mark.asyncio
async def test_semantic_embed_rejects_a_batch_size_below_one():
    with pytest.raises(ValueError, match="batch_size"):
        await _embed(pl.DataFrame({"text": ["x"]}), batch_size=0)


@pytest.mark.asyncio
async def test_semantic_embed_stops_starting_requests_after_a_failure(caplog):
    caplog.set_level(logging.WARNING, logger="lattice")

    def fail_first(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["input"] == ["a"]:
            return httpx.Response(400)
        return _embeddings(request)

    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/embeddings").mock(side_effect=fail_first)
        async with LLMClient(_config(max_concurrency=1)) as client:
            with pytest.raises(LLMError):
                await semantic_embed_async(
                    pl.DataFrame({"text": ["a", "b", "c"]}),
                    text_column="text",
                    output_column="vec",
                    client=client,
                    batch_size=1,
                )
    assert _inputs(route) == [["a"]]
    assert (
        "embedding request 1 of 3 failed (LLMError): stopping, 2 of 3 requests"
        in caplog.text
    )


def test_semantic_embed_sync_runs_its_own_loop_and_feeds_sim_join():
    client = LLMClient(_config())
    docs = pl.DataFrame({"doc": ["cat", "rocket", "cats"]})
    queries = pl.DataFrame({"q": ["cat"]})
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/embeddings").mock(side_effect=_embeddings)
        docs = semantic_embed(docs, text_column="doc", output_column="e", client=client)
        queries = semantic_embed(
            queries, text_column="q", output_column="e", client=client
        )
    assert client._http is None  # each call released its connections
    matches = sim_join(
        queries, docs, left_embedding_col="e", right_embedding_col="e", k=1
    )
    assert matches["right_doc"].to_list() == ["cat"]
