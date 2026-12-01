import asyncio
import dataclasses
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest
import respx

from lattice import ChatResult, ClientConfig, LLMClient, LLMError, MetricsCollector
from lattice.client import _estimate_tokens, _TokenBucket


def _completion_response(content: str = "hello", total: int = 30) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": total - 10,
            "completion_tokens": 10,
            "total_tokens": total,
        },
    }


@pytest.mark.asyncio
async def test_basic_completion():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == "hello"
            assert result.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_retries_on_429_then_succeeds():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = [
            httpx.Response(429, json={"error": "rate limited"}),
            httpx.Response(200, json=_completion_response()),
        ]
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_retries=2,
            backoff_base_seconds=0.01,
        )
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == "hello"
            assert route.call_count == 2


@pytest.mark.asyncio
async def test_exhausts_retries_and_raises():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(503, json={"error": "unavailable"})
        )
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_retries=1,
            backoff_base_seconds=0.01,
        )
        async with LLMClient(config) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_non_retryable_status_raises_immediately():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": "bad request"})
        )
        config = ClientConfig(
            base_url="http://localhost:8080", model="test-model", max_retries=3
        )
        async with LLMClient(config) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "hi"}])
            assert route.call_count == 1


@pytest.mark.asyncio
async def test_cost_tracking_when_price_set():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response(total=2000))
        )
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            price_per_1k=(0.01, 0.03),
        )
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            # prompt=1990, completion=10
            expected = (1990 / 1000 * 0.01) + (10 / 1000 * 0.03)
            assert result.usage.cost_usd == pytest.approx(expected)


@pytest.mark.asyncio
async def test_handles_null_usage_in_response():
    with respx.mock(base_url="http://localhost:8080") as mock:
        response = _completion_response()
        response["usage"] = None
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == "hello"
            assert result.usage.total_tokens == 0


@pytest.mark.asyncio
async def test_handles_null_content_in_response():
    with respx.mock(base_url="http://localhost:8080") as mock:
        response = _completion_response()
        response["choices"][0]["message"]["content"] = None
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == ""


@pytest.mark.asyncio
async def test_handles_none_content_in_input_message():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await client.acomplete(
                [
                    {"role": "assistant", "content": None},
                    {"role": "user", "content": "hi"},
                ]
            )
            assert result.text == "hello"


@pytest.mark.asyncio
async def test_sends_authorization_header_when_api_key_set():
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.headers.get("Authorization", ""))
        return httpx.Response(200, json=_completion_response())

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(
            base_url="http://localhost:8080", model="test-model", api_key="sk-test"
        )
        async with LLMClient(config) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])

    assert captured == ["Bearer sk-test"]


@pytest.mark.asyncio
async def test_sends_max_tokens_and_extra_body_in_payload():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.append(_json.loads(request.content))
        return httpx.Response(200, json=_completion_response())

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            await client.acomplete(
                [{"role": "user", "content": "hi"}],
                max_tokens=128,
                extra_body={"seed": 42},
            )

    sent = captured[0]
    assert sent["max_tokens"] == 128
    assert sent["seed"] == 42


@pytest.mark.asyncio
async def test_retries_on_transport_error_then_succeeds():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = [
            httpx.ConnectError("connection refused"),
            httpx.Response(200, json=_completion_response()),
        ]
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_retries=2,
            backoff_base_seconds=0.01,
        )
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == "hello"
            assert route.call_count == 2


@pytest.mark.asyncio
async def test_rate_limit_bucket_blocks_when_capacity_exhausted():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        # rpm=1 -> capacity 1 request per 60s; second call must wait for refill.
        config = ClientConfig(
            base_url="http://localhost:8080", model="test-model", rpm=1
        )
        async with LLMClient(config) as client:
            import asyncio
            import time

            await client.acomplete([{"role": "user", "content": "hi"}])
            start = time.monotonic()
            wait_task = asyncio.ensure_future(
                client.acomplete([{"role": "user", "content": "hi"}])
            )
            await asyncio.sleep(0.05)
            assert not wait_task.done()
            wait_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_task
            assert time.monotonic() - start >= 0.05


@pytest.mark.asyncio
async def test_single_request_exceeding_bucket_capacity_is_let_through():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        # tpm smaller than a single request's reserved estimate must not deadlock.
        config = ClientConfig(
            base_url="http://localhost:8080", model="test-model", tpm=1
        )
        async with LLMClient(config) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
            assert result.text == "hello"


@pytest.mark.asyncio
async def test_concurrency_bound_is_respected():
    in_flight = 0
    max_seen = 0

    async def handler(request):
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        import asyncio

        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(200, json=_completion_response())

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_concurrency=2,
            rpm=10_000,
            tpm=10_000_000,
        )
        async with LLMClient(config) as client:
            import asyncio

            await asyncio.gather(
                *[
                    client.acomplete([{"role": "user", "content": "hi"}])
                    for _ in range(6)
                ]
            )
        assert max_seen <= 2


# --- edge cases ---------------------------------------------------------

BASE = "http://localhost:8080"


def _config(**overrides: Any) -> ClientConfig:
    # replace() builds a new ClientConfig, so its validation still runs
    return dataclasses.replace(
        ClientConfig(
            base_url=BASE,
            model="test-model",
            rpm=10_000,
            tpm=10_000_000,
            backoff_base_seconds=0.0,
        ),
        **overrides,
    )


async def _complete_once(response: httpx.Response, **config_overrides):
    """One call against a mocked endpoint. Returns (result or exception,
    metrics snapshot, route)."""
    metrics = MetricsCollector()
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(return_value=response)
        async with LLMClient(_config(**config_overrides), metrics=metrics) as client:
            outcome: ChatResult | Exception
            try:
                outcome = await client.acomplete([{"role": "user", "content": "hi"}])
            except Exception as exc:
                outcome = exc
    return outcome, metrics.metrics, route


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_retries_every_retryable_5xx(status):
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(status, json={"error": "boom"}),
                httpx.Response(200, json=_completion_response()),
            ]
        )
        async with LLMClient(_config()) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
    assert result.text == "hello"
    assert route.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422, 501])
async def test_non_retryable_statuses_fail_after_one_attempt(status):
    outcome, metrics, route = await _complete_once(
        httpx.Response(status, json={"error": "nope"}), max_retries=5
    )
    assert isinstance(outcome, LLMError)
    assert str(status) in str(outcome)
    assert route.call_count == 1
    assert (metrics.num_calls, metrics.num_failed_calls) == (1, 1)


@pytest.mark.asyncio
async def test_max_retries_zero_makes_exactly_one_attempt():
    outcome, metrics, route = await _complete_once(
        httpx.Response(503, json={}), max_retries=0
    )
    assert isinstance(outcome, LLMError)
    assert "after 1 attempts" in str(outcome)
    assert route.call_count == 1
    assert metrics.num_failed_calls == 1


@pytest.mark.asyncio
async def test_backoff_doubles_each_attempt_with_bounded_jitter(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    outcome, _, route = await _complete_once(
        httpx.Response(429, json={}), max_retries=3, backoff_base_seconds=0.5
    )
    assert isinstance(outcome, LLMError)
    assert route.call_count == 4
    # no sleep after the last attempt
    assert len(sleeps) == 3
    for attempt, slept in enumerate(sleeps):
        base = 0.5 * 2**attempt
        assert base <= slept <= base * 1.1


@pytest.mark.asyncio
async def test_retries_on_timeout_then_succeeds():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            side_effect=[
                httpx.ReadTimeout("slow"),
                httpx.Response(200, json=_completion_response()),
            ]
        )
        async with LLMClient(_config()) as client:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
    assert result.text == "hello"
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_exhausted_transport_errors_raise_llm_error_with_cause():
    metrics = MetricsCollector()
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            side_effect=httpx.ConnectError("refused")
        )
        async with LLMClient(_config(max_retries=2), metrics=metrics) as client:
            with pytest.raises(LLMError, match="after 3 attempts") as info:
                await client.acomplete([{"role": "user", "content": "hi"}])
    assert isinstance(info.value.__cause__, httpx.ConnectError)
    assert metrics.metrics.num_failed_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        pytest.param(httpx.Response(200, content=b"<html>oops</html>"), id="html"),
        pytest.param(httpx.Response(200, content=b""), id="empty-body"),
        pytest.param(httpx.Response(200, json=[1, 2]), id="json-array"),
        pytest.param(httpx.Response(200, json="text"), id="json-string"),
        pytest.param(httpx.Response(200, json={}), id="no-choices"),
        pytest.param(httpx.Response(200, json={"choices": []}), id="empty-choices"),
        pytest.param(httpx.Response(200, json={"choices": None}), id="null-choices"),
        pytest.param(httpx.Response(200, json={"choices": [{}]}), id="no-message"),
        pytest.param(
            httpx.Response(200, json={"choices": [{"message": None}]}),
            id="null-message",
        ),
        pytest.param(
            httpx.Response(200, json={"choices": [{"message": {"content": 42}}]}),
            id="non-string-content",
        ),
    ],
)
async def test_malformed_success_response_is_a_failed_call(response):
    outcome, metrics, route = await _complete_once(response, max_retries=3)
    assert isinstance(outcome, LLMError)
    assert route.call_count == 1  # malformed, not transient: no retry
    assert (metrics.num_calls, metrics.num_failed_calls) == (1, 1)
    assert metrics.total_tokens == 0


@pytest.mark.asyncio
async def test_missing_usage_counts_as_zero_tokens():
    body = _completion_response()
    del body["usage"]
    outcome, metrics, _ = await _complete_once(
        httpx.Response(200, json=body), price_per_1k=(1.0, 2.0)
    )
    assert outcome.usage.total_tokens == 0
    assert outcome.usage.cost_usd == 0.0
    assert (metrics.num_calls, metrics.num_failed_calls) == (1, 0)


@pytest.mark.asyncio
async def test_null_usage_counts_are_zero_and_cost_still_computes():
    body = _completion_response()
    body["usage"] = {
        "prompt_tokens": None,
        "completion_tokens": 7,
        "total_tokens": None,
    }
    outcome, metrics, _ = await _complete_once(
        httpx.Response(200, json=body), price_per_1k=(1.0, 2.0)
    )
    assert outcome.usage.prompt_tokens == 0
    assert outcome.usage.completion_tokens == 7
    assert outcome.usage.total_tokens == 0
    assert outcome.usage.cost_usd == pytest.approx(7 / 1000 * 2.0)
    assert metrics.total_completion_tokens == 7


@pytest.mark.asyncio
async def test_partial_usage_keeps_the_fields_present():
    body = _completion_response()
    body["usage"] = {"total_tokens": 99}
    outcome, _, _ = await _complete_once(httpx.Response(200, json=body))
    assert (outcome.usage.prompt_tokens, outcome.usage.total_tokens) == (0, 99)


@pytest.mark.asyncio
async def test_no_cost_without_pricing():
    outcome, metrics, _ = await _complete_once(
        httpx.Response(200, json=_completion_response())
    )
    assert outcome.usage.cost_usd is None
    assert metrics.cost_complete is False


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, ""])
async def test_missing_or_empty_response_model_falls_back_to_config(model):
    body = _completion_response()
    if model is None:
        del body["model"]
    else:
        body["model"] = model
    outcome, _, _ = await _complete_once(
        httpx.Response(200, json=body), model="configured"
    )
    assert outcome.model == "configured"


@pytest.mark.asyncio
async def test_response_model_is_reported_when_present():
    body = _completion_response()
    body["model"] = "served-model-v2"
    outcome, _, _ = await _complete_once(httpx.Response(200, json=body))
    assert outcome.model == "served-model-v2"
    assert outcome.raw == body


@pytest.mark.asyncio
async def test_empty_content_is_returned_as_empty_text():
    outcome, _, _ = await _complete_once(
        httpx.Response(200, json=_completion_response(content=""))
    )
    assert outcome.text == ""


@pytest.mark.asyncio
async def test_trailing_slash_in_base_url_is_ignored():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config(base_url=BASE + "///")) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
    assert route.call_count == 1
    assert route.calls.last.request.url.path == "/v1/chat/completions"


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, ""])
async def test_no_authorization_header_without_api_key(api_key):
    _, _, route = await _complete_once(
        httpx.Response(200, json=_completion_response()), api_key=api_key
    )
    assert "authorization" not in route.calls.last.request.headers


@pytest.mark.asyncio
async def test_default_payload_shape():
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            await client.acomplete(messages)
    sent = json.loads(route.calls.last.request.content)
    assert sent == {"model": "test-model", "messages": messages, "temperature": 0.0}


@pytest.mark.asyncio
async def test_payload_carries_temperature_and_response_format():
    fmt = {"type": "json_object"}
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            await client.acomplete(
                [{"role": "user", "content": "hi"}],
                temperature=0.7,
                response_format=fmt,
            )
    sent = json.loads(route.calls.last.request.content)
    assert sent["temperature"] == 0.7
    assert sent["response_format"] == fmt


@pytest.mark.asyncio
async def test_extra_body_overrides_top_level_payload_keys():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            await client.acomplete(
                [{"role": "user", "content": "hi"}],
                temperature=0.1,
                extra_body={"model": "override", "temperature": 1.0},
            )
    sent = json.loads(route.calls.last.request.content)
    assert (sent["model"], sent["temperature"]) == ("override", 1.0)


@pytest.mark.asyncio
async def test_empty_extra_body_changes_nothing():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            await client.acomplete([{"role": "user", "content": "hi"}], extra_body={})
    assert set(json.loads(route.calls.last.request.content)) == {
        "model",
        "messages",
        "temperature",
    }


@pytest.mark.asyncio
async def test_empty_message_list_is_sent_as_is():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            await client.acomplete([])
    assert json.loads(route.calls.last.request.content)["messages"] == []


@pytest.mark.asyncio
async def test_context_manager_closes_the_connections_and_the_client_reconnects():
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        client = LLMClient(_config())
        assert client._http is None  # nothing opened until the first call
        async with client:
            await client.acomplete([{"role": "user", "content": "hi"}])
            pool = client._http
            assert pool is not None
            assert not pool.is_closed
        assert pool.is_closed
        assert client._http is None
        # still usable: the next call opens new connections
        result = await client.acomplete([{"role": "user", "content": "again"}])
        assert result.text == "hello"
        await client.aclose()
        await client.aclose()  # closing twice is fine
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_tpm_reservation_is_refunded_when_actual_usage_is_lower():
    # reserves len("x"*400)//4 + 512 = 612 tokens, then the response says 30
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response(total=30))
        )
        async with LLMClient(_config(tpm=1_000)) as client:
            await client.acomplete([{"role": "user", "content": "x" * 400}])
            assert client._tpm_bucket._tokens == pytest.approx(1_000 - 30, abs=1)


@pytest.mark.asyncio
async def test_tpm_reservation_is_kept_when_usage_is_unreported():
    body = _completion_response()
    body["usage"] = None
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=body)
        )
        async with LLMClient(_config(tpm=1_000)) as client:
            await client.acomplete(
                [{"role": "user", "content": "x" * 400}], max_tokens=100
            )
            # 400 chars // 4 = 100 prompt tokens + 100 max_tokens
            assert client._tpm_bucket._tokens == pytest.approx(1_000 - 200, abs=1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 1), ("abc", 1), ("abcd", 1), ("a" * 8, 2), ("a" * 4001, 1001)],
)
def test_estimate_tokens_is_chars_over_four_rounded_up_with_a_floor_of_one(
    text, expected
):
    assert _estimate_tokens(text) == expected


@pytest.mark.asyncio
async def test_token_bucket_grants_exactly_its_capacity_without_waiting(monkeypatch):
    async def no_sleep(seconds: float) -> None:
        raise AssertionError(f"should not wait, asked to sleep {seconds}")

    monkeypatch.setattr("lattice.client.asyncio.sleep", no_sleep)
    bucket = _TokenBucket(100)
    await bucket.acquire(100)
    assert bucket._tokens == pytest.approx(0, abs=0.1)


@pytest.mark.asyncio
async def test_token_bucket_waits_for_exactly_the_deficit(monkeypatch):
    now = [1_000.0]
    sleeps: list[float] = []
    monkeypatch.setattr("lattice.client.time.monotonic", lambda: now[0])

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    bucket = _TokenBucket(60)  # refills 1 token per second
    await bucket.acquire(60)
    await bucket.acquire(15)
    assert sleeps == [pytest.approx(15.0)]


def test_token_bucket_adjust_is_clamped_to_zero_and_capacity():
    bucket = _TokenBucket(100)
    bucket.adjust(-50)  # refund beyond a full bucket
    assert bucket._tokens == 100
    bucket.adjust(250)  # consume more than is there
    assert bucket._tokens == 0


def test_token_bucket_refill_never_exceeds_capacity(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("lattice.client.time.monotonic", lambda: now[0])
    bucket = _TokenBucket(60)
    bucket._tokens = 0
    now[0] = 30.0
    bucket._refill()
    assert bucket._tokens == pytest.approx(30)
    now[0] = 10_000.0
    bucket._refill()
    assert bucket._tokens == 60


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (dict(base_url=""), "base_url"),
        (dict(rpm=0), "rpm"),
        (dict(rpm=-1), "rpm"),
        (dict(rpm=float("nan")), "rpm"),
        (dict(tpm=0), "tpm"),
        (dict(timeout_seconds=0), "timeout_seconds"),
        (dict(timeout_seconds=-5), "timeout_seconds"),
        (dict(max_concurrency=0), "max_concurrency"),
        (dict(max_retries=-1), "max_retries"),
        (dict(backoff_base_seconds=-0.1), "backoff_base_seconds"),
        (dict(price_per_1k=(-1.0, 1.0)), "price_per_1k"),
        (dict(price_per_1k=(1.0, -1.0)), "price_per_1k"),
    ],
)
def test_config_rejects_settings_that_would_misbehave(overrides, match):
    with pytest.raises(ValueError, match=match):
        _config(**overrides)


def test_config_accepts_the_boundaries():
    config = _config(
        max_retries=0,
        max_concurrency=1,
        backoff_base_seconds=0.0,
        price_per_1k=(0.0, 0.0),
        rpm=0.5,
    )
    assert config.max_concurrency == 1


@pytest.mark.asyncio
async def test_malformed_response_without_metrics_still_raises_llm_error():
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"choices": []})
        )
        async with LLMClient(_config()) as client:
            with pytest.raises(LLMError, match="malformed"):
                await client.acomplete([{"role": "user", "content": "hi"}])


# --- Retry-After --------------------------------------------------------


async def _sleeps_for(responses, monkeypatch, **config_overrides):
    """Run one call against `responses`, recording every backoff sleep.
    Returns (result or exception, sleeps, route)."""
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=responses)
        async with LLMClient(_config(**config_overrides)) as client:
            outcome: ChatResult | Exception
            try:
                outcome = await client.acomplete([{"role": "user", "content": "hi"}])
            except Exception as exc:
                outcome = exc
    return outcome, sleeps, route


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_retry_after_seconds_is_waited_before_retrying(monkeypatch, status):
    outcome, sleeps, route = await _sleeps_for(
        [
            httpx.Response(status, headers={"Retry-After": "7"}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
    )
    assert outcome.text == "hello"
    assert sleeps == [7.0]
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_retry_after_http_date_is_waited(monkeypatch):
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    outcome, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": when}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
    )
    assert outcome.text == "hello"
    assert 28 <= sleeps[0] <= 30


@pytest.mark.asyncio
async def test_retry_after_shorter_than_backoff_does_not_shorten_it(monkeypatch):
    _, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": "0"}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
        backoff_base_seconds=2.0,
    )
    assert 2.0 <= sleeps[0] <= 2.2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header",
    ["soon", "", "-5", "nan", "Mon, 01 Jan 2001 00:00:00 GMT"],
    ids=["garbage", "empty", "negative", "nan", "past-date"],
)
async def test_unusable_or_past_retry_after_falls_back_to_backoff(monkeypatch, header):
    outcome, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": header}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
        backoff_base_seconds=1.0,
    )
    assert outcome.text == "hello"
    assert 1.0 <= sleeps[0] <= 1.1


@pytest.mark.asyncio
async def test_retry_after_beyond_the_cap_fails_without_waiting(monkeypatch):
    outcome, sleeps, route = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": "3600"}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
        max_retry_after_seconds=60,
    )
    assert isinstance(outcome, LLMError)
    assert "3600" in str(outcome)
    assert "max_retry_after_seconds=60" in str(outcome)
    assert sleeps == []
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_retry_after_exactly_at_the_cap_is_waited(monkeypatch):
    outcome, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": "60"}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
        max_retry_after_seconds=60,
    )
    assert outcome.text == "hello"
    assert sleeps == [60.0]


@pytest.mark.asyncio
async def test_retry_after_on_the_last_attempt_is_not_waited(monkeypatch):
    outcome, sleeps, route = await _sleeps_for(
        [httpx.Response(429, headers={"Retry-After": "5"})] * 2,
        monkeypatch,
        max_retries=1,
    )
    assert isinstance(outcome, LLMError)
    assert "after 2 attempts" in str(outcome)
    assert sleeps == [5.0]
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_retry_after_applies_per_attempt(monkeypatch):
    _, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(503, headers={"Retry-After": "9"}),
            httpx.Response(503),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
        backoff_base_seconds=0.5,
    )
    assert sleeps[0] == 9.0
    assert 1.0 <= sleeps[1] <= 1.1  # second attempt: plain backoff 0.5 * 2


@pytest.mark.asyncio
async def test_retry_after_over_the_cap_counts_as_a_failed_call(monkeypatch):
    metrics = MetricsCollector()

    async def fake_sleep(seconds: float) -> None:
        raise AssertionError("should not sleep")

    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "120"})
        )
        async with LLMClient(_config(), metrics=metrics) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "hi"}])
    assert metrics.metrics.num_failed_calls == 1


def test_config_rejects_a_negative_retry_after_cap():
    with pytest.raises(ValueError, match="max_retry_after_seconds"):
        _config(max_retry_after_seconds=-1)


@pytest.mark.asyncio
async def test_retry_after_date_without_a_timezone_is_read_as_utc(monkeypatch):
    # "-0000" makes parsedate_to_datetime return a naive datetime
    when = (datetime.now(UTC) + timedelta(seconds=20)).strftime(
        "%a, %d %b %Y %H:%M:%S -0000"
    )
    _, sleeps, _ = await _sleeps_for(
        [
            httpx.Response(429, headers={"Retry-After": when}),
            httpx.Response(200, json=_completion_response()),
        ],
        monkeypatch,
    )
    assert 18 <= sleeps[0] <= 20


# --- rate limits across retries -------------------------------------------


@pytest.fixture
def frozen_clock(monkeypatch):
    """A monotonic clock that only moves when the client sleeps, so bucket
    levels and waits are exact."""
    now = [1_000.0]
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("lattice.client.time.monotonic", lambda: now[0])
    monkeypatch.setattr("lattice.client.asyncio.sleep", fake_sleep)
    return sleeps


@pytest.mark.asyncio
async def test_every_retry_takes_a_request_from_the_rpm_bucket(frozen_clock):
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(503),
                httpx.Response(200, json=_completion_response()),
            ]
        )
        async with LLMClient(_config(rpm=10, backoff_base_seconds=0.0)) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
            assert client._rpm_bucket._tokens == pytest.approx(7)


@pytest.mark.asyncio
async def test_retries_wait_for_the_rpm_bucket(frozen_clock):
    # rpm=2: one request every 30s once the two-request burst is spent
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(503),
                httpx.Response(503),
                httpx.Response(200, json=_completion_response()),
            ]
        )
        async with LLMClient(_config(rpm=2, backoff_base_seconds=0.0)) as client:
            await client.acomplete([{"role": "user", "content": "hi"}])
    assert route.call_count == 3
    # two zero-length backoffs, then the third attempt waits for a token
    assert sum(frozen_clock) == pytest.approx(30.0)


@pytest.mark.asyncio
async def test_failed_call_refunds_its_tpm_reservation(frozen_clock):
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=httpx.Response(400))
        async with LLMClient(_config(tpm=1_000)) as client:
            with pytest.raises(LLMError):
                await client.acomplete(
                    [{"role": "user", "content": "x" * 400}], max_tokens=100
                )
            assert client._tpm_bucket._tokens == pytest.approx(1_000)


@pytest.mark.asyncio
async def test_exhausted_retries_refund_the_tpm_reservation(frozen_clock):
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=httpx.Response(503))
        async with LLMClient(
            _config(tpm=1_000, max_retries=2, backoff_base_seconds=0.0)
        ) as client:
            with pytest.raises(LLMError):
                await client.acomplete([{"role": "user", "content": "hi"}])
            assert client._tpm_bucket._tokens == pytest.approx(1_000)
            assert client._rpm_bucket._tokens == pytest.approx(10_000 - 3)


@pytest.mark.asyncio
async def test_malformed_completion_keeps_its_tpm_reservation(frozen_clock):
    # the provider answered, so it may well have counted the tokens
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json={"choices": []})
        )
        async with LLMClient(_config(tpm=1_000)) as client:
            with pytest.raises(LLMError):
                await client.acomplete(
                    [{"role": "user", "content": "x" * 400}], max_tokens=100
                )
            assert client._tpm_bucket._tokens == pytest.approx(1_000 - 200)


# --- cancellation and message shapes ------------------------------------


@pytest.mark.asyncio
async def test_cancelled_request_refunds_its_tpm_reservation():
    started = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(10)
        return httpx.Response(200, json=_completion_response())

    metrics = MetricsCollector()
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        mock.post("/v1/chat/completions").mock(side_effect=slow)
        async with LLMClient(_config(tpm=1_000), metrics=metrics) as client:
            task = asyncio.create_task(
                client.acomplete(
                    [{"role": "user", "content": "x" * 400}], max_tokens=100
                )
            )
            await started.wait()
            assert client._tpm_bucket._tokens < 1_000
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert client._tpm_bucket._tokens == pytest.approx(1_000, abs=1)
    # a cancellation is not a failed call
    assert metrics.metrics.num_calls == 0


@pytest.mark.asyncio
async def test_cancelled_while_waiting_for_a_slot_refunds_too():
    release = asyncio.Event()

    async def held(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, json=_completion_response())

    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(side_effect=held)
        async with LLMClient(_config(tpm=10_000, max_concurrency=1)) as client:
            first = asyncio.create_task(
                client.acomplete([{"role": "user", "content": "a"}], max_tokens=1_000)
            )
            await asyncio.sleep(0.01)
            waiting = asyncio.create_task(
                client.acomplete([{"role": "user", "content": "b"}], max_tokens=2_000)
            )
            await asyncio.sleep(0.01)
            before_cancel = client._tpm_bucket._tokens
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert client._tpm_bucket._tokens == pytest.approx(
                before_cancel + 2_001, abs=1
            )
            release.set()
            await first


@pytest.mark.asyncio
async def test_messages_may_be_any_sequence_of_mappings():
    from collections import OrderedDict
    from types import MappingProxyType

    messages = (
        MappingProxyType({"role": "system", "content": "be brief"}),
        OrderedDict(role="assistant", content=None),
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    )
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion_response())
        )
        async with LLMClient(_config()) as client:
            result = await client.acomplete(messages)
    assert result.text == "hello"
    assert json.loads(route.calls.last.request.content)["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "assistant", "content": None},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    ]


# --- the token estimate learns from reported usage ----------------------


def _usage_response(prompt_tokens: int) -> httpx.Response:
    body = _completion_response(total=prompt_tokens + 5)
    body["usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 5,
        "total_tokens": prompt_tokens + 5,
    }
    return httpx.Response(200, json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chars", "prompt_tokens", "settles_near"),
    [
        (400, 200, 2.0),  # code or JSON: 2 chars a token
        (400, 50, 8.0),  # long words: 8
        (400, 4000, 0.5),  # implausible counts are clamped
        (400, 1, 10.0),
    ],
)
async def test_chars_per_token_converges_on_the_reported_ratio(
    chars, prompt_tokens, settles_near
):
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=_usage_response(prompt_tokens)
        )
        async with LLMClient(_config()) as client:
            assert client._chars_per_token == 4.0
            for _ in range(20):
                await client.acomplete([{"role": "user", "content": "x" * chars}])
            assert client._chars_per_token == pytest.approx(settles_near, rel=0.01)


@pytest.mark.asyncio
async def test_one_response_moves_the_estimate_only_part_of_the_way():
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=_usage_response(200))
        async with LLMClient(_config()) as client:
            await client.acomplete([{"role": "user", "content": "x" * 400}])
            # from 4.0 towards 2.0, by 30%
            assert client._chars_per_token == pytest.approx(3.4)


@pytest.mark.asyncio
async def test_short_prompts_dominated_by_the_chat_template_teach_nothing():
    # a 7-character prompt that costs 32 tokens is mostly template overhead
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=_usage_response(32))
        async with LLMClient(_config()) as client:
            for _ in range(10):
                await client.acomplete([{"role": "user", "content": "Say hi."}])
                await client.acomplete([{"role": "user", "content": "x" * 399}])
            assert client._chars_per_token == 4.0


@pytest.mark.asyncio
async def test_missing_prompt_token_counts_leave_the_estimate_alone():
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=_usage_response(0))
        async with LLMClient(_config()) as client:
            await client.acomplete([{"role": "user", "content": "x" * 400}])
            await client.acomplete([{"role": "user", "content": ""}])
            assert client._chars_per_token == 4.0


@pytest.mark.asyncio
async def test_a_learned_ratio_changes_what_is_reserved():
    seen: list[float] = []
    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(return_value=_usage_response(50))
        async with LLMClient(_config(tpm=100_000)) as client:
            real_acquire = client._tpm_bucket.acquire

            async def recording_acquire(amount: float) -> None:
                seen.append(amount)
                await real_acquire(amount)

            client._tpm_bucket.acquire = recording_acquire  # type: ignore[method-assign]
            for _ in range(10):
                await client.acomplete(
                    [{"role": "user", "content": "x" * 400}], max_tokens=0
                )
    # 400 chars: 100 tokens reserved at first, about 50 once 8 chars a token is learned
    assert seen[0] == 100 + 512  # max_tokens=0 falls back to 512, as before
    assert seen[-1] < seen[0] - 40
