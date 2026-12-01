import asyncio

import httpx
import pytest
import respx

from lattice import (
    ClientConfig,
    LLMClient,
    LLMError,
    MetricsCollector,
    PipelineMetrics,
)


def _chat_response(total: int = 30) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": "hi"}}],
        "usage": {
            "prompt_tokens": total - 10,
            "completion_tokens": 10,
            "total_tokens": total,
        },
    }


@pytest.mark.asyncio
async def test_metrics_accumulate_across_calls():
    collector = MetricsCollector()
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response(total=30))
        )
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            price_per_1k=(0.01, 0.03),
        )
        async with LLMClient(config, metrics=collector) as client:
            for _ in range(3):
                await client.acomplete([{"role": "user", "content": "hi"}])

    m = collector.metrics
    assert m.num_calls == 3
    assert m.num_failed_calls == 0
    assert m.total_tokens == 90
    assert m.cost_complete is True
    assert m.total_cost_usd > 0


@pytest.mark.asyncio
async def test_metrics_without_pricing_marks_cost_incomplete():
    collector = MetricsCollector()
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response())
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config, metrics=collector) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])

    assert collector.metrics.cost_complete is False
    assert collector.metrics.total_cost_usd == 0.0


@pytest.mark.asyncio
async def test_metrics_records_failures_separately():
    collector = MetricsCollector()
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(503, json={"error": "down"})
        )
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_retries=0,
            backoff_base_seconds=0.01,
        )
        async with LLMClient(config, metrics=collector) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "hi"}])

    m = collector.metrics
    assert m.num_calls == 1
    assert m.num_failed_calls == 1
    assert m.total_tokens == 0


@pytest.mark.asyncio
async def test_metrics_str_reflects_state():
    collector = MetricsCollector()
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response())
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config, metrics=collector) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
    text = str(collector.metrics)
    assert "calls=1" in text
    assert "incomplete" in text


# --- edge cases ---------------------------------------------------------


def test_fresh_collector_is_all_zero_and_cost_complete():
    metrics = MetricsCollector().metrics
    assert metrics == PipelineMetrics()
    assert metrics.cost_complete is True
    assert "calls=0" in str(metrics)
    assert "incomplete" not in str(metrics)


@pytest.mark.asyncio
async def test_concurrent_records_from_many_tasks_all_count():
    collector = MetricsCollector()

    async def success(i: int) -> None:
        await collector.record_success(
            prompt_tokens=i, completion_tokens=1, total_tokens=i + 1, cost_usd=0.5
        )

    await asyncio.gather(
        *(success(i) for i in range(200)),
        *(collector.record_failure() for _ in range(50)),
    )
    metrics = collector.metrics
    assert metrics.num_calls == 250
    assert metrics.num_failed_calls == 50
    assert metrics.total_prompt_tokens == sum(range(200))
    assert metrics.total_completion_tokens == 200
    assert metrics.total_tokens == sum(range(200)) + 200
    assert metrics.total_cost_usd == pytest.approx(100.0)
    assert metrics.cost_complete is True


@pytest.mark.asyncio
async def test_snapshot_is_a_copy_not_a_live_view():
    collector = MetricsCollector()
    before = collector.metrics
    before.num_calls = 99
    await collector.record_failure()
    assert collector.metrics.num_calls == 1
    assert before.num_calls == 99


@pytest.mark.asyncio
async def test_one_unpriced_call_makes_cost_incomplete_for_good():
    collector = MetricsCollector()
    await collector.record_success(
        prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=1.0
    )
    await collector.record_success(
        prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=None
    )
    await collector.record_success(
        prompt_tokens=1, completion_tokens=1, total_tokens=2, cost_usd=2.0
    )
    metrics = collector.metrics
    assert metrics.cost_complete is False
    assert metrics.total_cost_usd == pytest.approx(3.0)
    assert "incomplete" in str(metrics)


@pytest.mark.asyncio
async def test_zero_cost_calls_keep_cost_complete():
    collector = MetricsCollector()
    await collector.record_success(
        prompt_tokens=0, completion_tokens=0, total_tokens=0, cost_usd=0.0
    )
    assert collector.metrics.cost_complete is True


@pytest.mark.asyncio
async def test_failures_do_not_touch_tokens_cost_or_completeness():
    collector = MetricsCollector()
    for _ in range(3):
        await collector.record_failure()
    metrics = collector.metrics
    assert (metrics.num_calls, metrics.num_failed_calls) == (3, 3)
    assert metrics.total_tokens == 0
    assert metrics.total_cost_usd == 0.0
    assert metrics.cost_complete is True


@pytest.mark.asyncio
async def test_one_collector_shared_by_two_clients_sums_both():
    collector = MetricsCollector()
    with respx.mock() as mock:
        mock.post("http://a/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response(total=30))
        )
        mock.post("http://b/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response(total=50))
        )
        async with (
            LLMClient(ClientConfig(base_url="http://a"), metrics=collector) as a,
            LLMClient(ClientConfig(base_url="http://b"), metrics=collector) as b,
        ):
            await a.acomplete([{"role": "user", "content": "x"}])
            await b.acomplete([{"role": "user", "content": "x"}])
    assert collector.metrics.num_calls == 2
    assert collector.metrics.total_tokens == 80


@pytest.mark.asyncio
async def test_malformed_response_is_recorded_as_a_failure_not_a_success():
    collector = MetricsCollector()
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"usage": {"total_tokens": 5}})
        )
        config = ClientConfig(base_url="http://localhost:8080", max_retries=0)
        async with LLMClient(config, metrics=collector) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "x"}])
    metrics = collector.metrics
    assert (metrics.num_calls, metrics.num_failed_calls) == (1, 1)
    assert metrics.total_tokens == 0
