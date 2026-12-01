import json

import httpx
import pytest
import respx
from pydantic import BaseModel

from lattice import (
    ClientConfig,
    ExtractionError,
    FailureMode,
    LLMClient,
    LLMError,
    extract,
)
from lattice.extract import _parse_and_validate


class Preference(BaseModel):
    category: str
    value: str


def _chat_response(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@pytest.mark.asyncio
async def test_extract_succeeds_on_first_valid_response():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_response('{"category": "diet", "value": "vegetarian"}'),
            )
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="extract preference from: I'm vegetarian",
                schema=Preference,
                failure_mode=FailureMode.RAISE,
            )
            assert result == Preference(category="diet", value="vegetarian")


@pytest.mark.asyncio
async def test_extract_strips_markdown_fences():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=_chat_response(
                    '```json\n{"category": "diet", "value": "vegan"}\n```'
                ),
            )
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.RAISE,
            )
            assert result == Preference(category="diet", value="vegan")


@pytest.mark.asyncio
async def test_extract_retries_on_invalid_json_then_succeeds():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = [
            httpx.Response(200, json=_chat_response("not json at all")),
            httpx.Response(
                200,
                json=_chat_response('{"category": "diet", "value": "vegan"}'),
            ),
        ]
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.RAISE,
                max_validation_retries=2,
            )
            assert result == Preference(category="diet", value="vegan")
            assert route.call_count == 2


@pytest.mark.asyncio
async def test_extract_retries_on_schema_mismatch_then_succeeds():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = [
            # valid JSON, wrong shape - missing required field
            httpx.Response(200, json=_chat_response('{"category": "diet"}')),
            httpx.Response(
                200,
                json=_chat_response('{"category": "diet", "value": "vegan"}'),
            ),
        ]
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.RAISE,
                max_validation_retries=2,
            )
            assert result == Preference(category="diet", value="vegan")
            assert route.call_count == 2


@pytest.mark.asyncio
async def test_extract_fail_closed_raises_after_exhausting_retries():
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response("still not json"))
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            with pytest.raises(ExtractionError) as exc_info:
                await extract(
                    client,
                    prompt="x",
                    schema=Preference,
                    failure_mode=FailureMode.RAISE,
                    max_validation_retries=1,
                )
            assert route.call_count == 2  # initial + 1 retry
            assert exc_info.value.last_response == "still not json"


@pytest.mark.asyncio
async def test_extract_graceful_degradation_returns_none():
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response("still not json"))
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.NONE,
                max_validation_retries=1,
            )
            assert result is None


@pytest.mark.asyncio
async def test_extract_treats_null_content_as_a_validation_failure():
    with respx.mock(base_url="http://localhost:8080") as mock:
        response = _chat_response("")
        response["choices"][0]["message"]["content"] = None
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.NONE,
                max_validation_retries=1,
            )
            assert result is None
            assert route.call_count == 2


@pytest.mark.asyncio
async def test_extract_includes_system_prompt_as_first_message():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.append(_json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_response('{"category": "diet", "value": "vegan"}'),
        )

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            await extract(
                client,
                prompt="x",
                schema=Preference,
                failure_mode=FailureMode.RAISE,
                system_prompt="Extract preferences precisely.",
            )

    sent_messages = captured[0]["messages"]
    assert sent_messages[0] == {
        "role": "system",
        "content": "Extract preferences precisely.",
    }


@pytest.mark.asyncio
async def test_extract_sends_json_schema_response_format():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        captured.append(_json.loads(request.content))
        return httpx.Response(
            200,
            json=_chat_response('{"category": "diet", "value": "vegan"}'),
        )

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            await extract(
                client, prompt="x", schema=Preference, failure_mode=FailureMode.RAISE
            )

    sent = captured[0]
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["name"] == "Preference"


# --- edge cases ---------------------------------------------------------

BASE = "http://localhost:8080"
VALID = '{"category": "diet", "value": "vegan"}'
VEGAN = Preference(category="diet", value="vegan")


def _config() -> ClientConfig:
    return ClientConfig(
        base_url=BASE, model="test-model", max_retries=0, rpm=10_000, tpm=10_000_000
    )


async def _extract(responses, **kwargs):
    """Run extract() against a mocked endpoint returning `responses` in order.
    Returns (result or exception, route)."""
    kwargs.setdefault("failure_mode", FailureMode.RAISE)
    with respx.mock(base_url=BASE) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=responses)
        async with LLMClient(_config()) as client:
            outcome: Preference | Exception | None
            try:
                outcome = await extract(
                    client, prompt="the prompt", schema=Preference, **kwargs
                )
            except Exception as exc:
                outcome = exc
    return outcome, route


def _sent_messages(route, call: int) -> list[dict]:
    return json.loads(route.calls[call].request.content)["messages"]


@pytest.mark.parametrize(
    "text",
    [
        VALID,
        f"  \n{VALID}\n\t ",
        f"```json\n{VALID}\n```",
        f"```JSON\n{VALID}\n```",
        f"```Json\n{VALID}\n```",
        f"```\n{VALID}\n```",
        f"```json{VALID}```",
        f"\n```json\n{VALID}\n```\n",
    ],
    ids=[
        "bare",
        "whitespace",
        "fence-json",
        "fence-JSON",
        "fence-Json",
        "fence-no-tag",
        "fence-one-line",
        "fence-padded",
    ],
)
def test_parse_accepts_bare_and_fenced_json(text):
    assert _parse_and_validate(text, Preference) == VEGAN


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", json.JSONDecodeError),
        ("```json\n```", json.JSONDecodeError),
        ("Sure! Here it is: " + VALID, json.JSONDecodeError),
        ("[" + VALID + "]", Exception),
        ('"vegan"', Exception),
        ("null", Exception),
        ('{"category": "diet"}', Exception),
        ('{"category": "diet", "value": null}', Exception),
    ],
    ids=[
        "empty",
        "empty-fence",
        "prose-prefix",
        "array",
        "string",
        "null",
        "missing-field",
        "null-field",
    ],
)
def test_parse_rejects_non_matching_output(text, error):
    with pytest.raises(error):
        _parse_and_validate(text, Preference)


def test_parse_ignores_extra_fields():
    text = '{"category": "diet", "value": "vegan", "confidence": 0.9}'
    assert _parse_and_validate(text, Preference) == VEGAN


@pytest.mark.asyncio
async def test_max_validation_retries_zero_means_one_attempt():
    outcome, route = await _extract(
        [httpx.Response(200, json=_chat_response("nope"))], max_validation_retries=0
    )
    assert isinstance(outcome, ExtractionError)
    assert "after 1 attempts" in str(outcome)
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_extraction_error_carries_the_last_response_and_error():
    outcome, route = await _extract(
        [
            httpx.Response(200, json=_chat_response("first bad")),
            httpx.Response(200, json=_chat_response('{"category": "diet"}')),
        ],
        max_validation_retries=1,
    )
    assert isinstance(outcome, ExtractionError)
    assert outcome.last_response == '{"category": "diet"}'
    assert "value" in outcome.last_error
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_retry_conversation_grows_by_the_bad_answer_and_its_error():
    outcome, route = await _extract(
        [
            httpx.Response(200, json=_chat_response("not json")),
            httpx.Response(200, json=_chat_response('{"category": 1}')),
            httpx.Response(200, json=_chat_response(VALID)),
        ],
        max_validation_retries=2,
        system_prompt="system",
    )
    assert outcome == VEGAN
    first, second, third = (_sent_messages(route, i) for i in range(3))
    assert first == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "the prompt"},
    ]
    assert second[:2] == first
    assert second[2] == {"role": "assistant", "content": "not json"}
    assert second[3]["role"] == "user"
    assert "not json" in second[3]["content"]
    assert "Expecting value" in second[3]["content"]
    assert third[:4] == second
    assert third[4] == {"role": "assistant", "content": '{"category": 1}'}
    assert "value" in third[5]["content"]
    assert len(third) == 6


@pytest.mark.asyncio
async def test_temperature_and_schema_are_sent_on_every_attempt():
    outcome, route = await _extract(
        [
            httpx.Response(200, json=_chat_response("bad")),
            httpx.Response(200, json=_chat_response(VALID)),
        ],
        temperature=0.4,
    )
    assert outcome == VEGAN
    for call in route.calls:
        body = json.loads(call.request.content)
        assert body["temperature"] == 0.4
        assert body["response_format"]["json_schema"]["name"] == "Preference"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [FailureMode.RAISE, FailureMode.NONE])
async def test_transport_errors_propagate_without_validation_retries(mode):
    outcome, route = await _extract(
        [httpx.Response(400, json={"error": "bad request"})],
        failure_mode=mode,
        max_validation_retries=5,
    )
    # FailureMode only governs validation failures; an LLMError is never
    # turned into None.
    assert isinstance(outcome, LLMError)
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_transport_error_on_a_retry_attempt_propagates():
    outcome, route = await _extract(
        [
            httpx.Response(200, json=_chat_response("bad")),
            httpx.Response(500, json={}),
        ],
        failure_mode=FailureMode.NONE,
    )
    assert isinstance(outcome, LLMError)
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_empty_response_is_a_validation_failure_not_a_crash():
    outcome, route = await _extract(
        [httpx.Response(200, json=_chat_response(""))] * 2,
        failure_mode=FailureMode.NONE,
        max_validation_retries=1,
    )
    assert outcome is None
    assert route.call_count == 2


@pytest.mark.asyncio
async def test_lax_coercion_follows_pydantic():
    class Count(BaseModel):
        n: int

    with respx.mock(base_url=BASE) as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response('{"n": "3"}'))
        )
        async with LLMClient(_config()) as client:
            result = await extract(
                client, prompt="x", schema=Count, failure_mode=FailureMode.RAISE
            )
    assert result == Count(n=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [FailureMode.RAISE, FailureMode.NONE])
async def test_negative_validation_retries_are_rejected_before_any_call(mode):
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_chat_response(VALID))
        )
        async with LLMClient(_config()) as client:
            with pytest.raises(ValueError, match="max_validation_retries"):
                await extract(
                    client,
                    prompt="x",
                    schema=Preference,
                    failure_mode=mode,
                    max_validation_retries=-1,
                )
    assert route.call_count == 0
