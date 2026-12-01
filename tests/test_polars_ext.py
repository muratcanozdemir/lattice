from __future__ import annotations

import asyncio
import enum
import json
import logging
from typing import Annotated, Literal

import httpx
import polars as pl
import pytest
import respx
from pydantic import BaseModel, Field

from lattice import ClientConfig, ExtractionError, FailureMode, LLMClient, LLMError
from lattice.polars_ext import semantic_extract, semantic_extract_async


class Sentiment(BaseModel):
    label: str
    confidence: float


class OptionalField(BaseModel):
    label: str
    note: str | None


def _chat_response(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@pytest.mark.asyncio
async def test_semantic_extract_async_adds_struct_column():
    df = pl.DataFrame({"text": ["great product", "terrible experience"]})

    responses = [
        httpx.Response(
            200, json=_chat_response('{"label": "positive", "confidence": 0.9}')
        ),
        httpx.Response(
            200, json=_chat_response('{"label": "negative", "confidence": 0.8}')
        ),
    ]

    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = responses
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await semantic_extract_async(
                df,
                text_column="text",
                output_column="sentiment",
                client=client,
                schema=Sentiment,
                prompt_template="Classify sentiment: {text}",
                failure_mode=FailureMode.RAISE,
            )

    assert result.columns == ["text", "sentiment"]
    unpacked = result.unnest("sentiment")
    assert unpacked["label"].to_list() == ["positive", "negative"]
    assert unpacked["confidence"].to_list() == pytest.approx([0.9, 0.8])


@pytest.mark.asyncio
async def test_semantic_extract_optional_field_round_trips():
    df = pl.DataFrame({"text": ["x"]})
    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(
            return_value=httpx.Response(
                200, json=_chat_response('{"label": "a", "note": null}')
            )
        )
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await semantic_extract_async(
                df,
                text_column="text",
                output_column="out",
                client=client,
                schema=OptionalField,
                prompt_template="{text}",
                failure_mode=FailureMode.RAISE,
            )
    unpacked = result.unnest("out")
    assert unpacked["label"].to_list() == ["a"]
    assert unpacked["note"].to_list() == [None]


@pytest.mark.asyncio
async def test_semantic_extract_graceful_degradation_produces_null_struct_row():
    df = pl.DataFrame({"text": ["good", "unparseable"]})
    with respx.mock(base_url="http://localhost:8080") as mock:
        route = mock.post("/v1/chat/completions")
        route.side_effect = [
            httpx.Response(
                200, json=_chat_response('{"label": "positive", "confidence": 0.9}')
            ),
            httpx.Response(200, json=_chat_response("not json")),
        ]
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            result = await semantic_extract_async(
                df,
                text_column="text",
                output_column="sentiment",
                client=client,
                schema=Sentiment,
                prompt_template="{text}",
                failure_mode=FailureMode.NONE,
                max_validation_retries=0,
            )
    unpacked = result.unnest("sentiment")
    assert unpacked["label"].to_list() == ["positive", None]
    assert unpacked["confidence"].to_list()[1] is None


@pytest.mark.asyncio
async def test_semantic_extract_raise_mode_lets_all_rows_finish_before_raising():
    """Under FailureMode.RAISE, one bad row must still surface as
    ExtractionError - and every other in-flight row's request should be
    allowed to complete rather than abandoned mid-flight."""
    df = pl.DataFrame({"text": ["good", "bad", "also good"]})
    call_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.01)
        body = request.content.decode()
        if "bad" in body:
            return httpx.Response(200, json=_chat_response("not json"))
        return httpx.Response(
            200, json=_chat_response('{"label": "x", "confidence": 0.5}')
        )

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            with pytest.raises(ExtractionError):
                await semantic_extract_async(
                    df,
                    text_column="text",
                    output_column="out",
                    client=client,
                    schema=Sentiment,
                    prompt_template="{text}",
                    failure_mode=FailureMode.RAISE,
                    max_validation_retries=0,
                )
    assert call_count == 3


@pytest.mark.asyncio
async def test_semantic_extract_runs_rows_concurrently():
    """Cross-row concurrency comes from the worker pool + the client's own
    semaphore, not from anything Polars-specific - this just confirms the
    bridge doesn't accidentally serialize rows."""
    df = pl.DataFrame({"text": [f"row{i}" for i in range(5)]})
    in_flight = 0
    max_seen = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(
            200, json=_chat_response('{"label": "x", "confidence": 0.5}')
        )

    with respx.mock(base_url="http://localhost:8080") as mock:
        mock.post("/v1/chat/completions").mock(side_effect=handler)
        config = ClientConfig(
            base_url="http://localhost:8080",
            model="test-model",
            max_concurrency=5,
            rpm=10_000,
            tpm=10_000_000,
        )
        async with LLMClient(config) as client:
            await semantic_extract_async(
                df,
                text_column="text",
                output_column="out",
                client=client,
                schema=Sentiment,
                prompt_template="{text}",
                failure_mode=FailureMode.RAISE,
            )
    assert max_seen > 1


@pytest.mark.filterwarnings("ignore:coroutine .* was never awaited:RuntimeWarning")
def test_semantic_extract_raises_when_called_from_running_loop():
    """The sync wrapper calls asyncio.run() and cannot be used from inside
    an already-running loop - semantic_extract_async() is the escape hatch.

    Note: asyncio.run() constructs the coroutine before checking for a
    running loop, so the RuntimeError fires before anything awaits it -
    that produces an expected, harmless "never awaited" warning, silenced
    above rather than left to mask a real one later.
    """

    async def _inner() -> None:
        df = pl.DataFrame({"text": ["x"]})
        config = ClientConfig(base_url="http://localhost:8080", model="test-model")
        async with LLMClient(config) as client:
            with pytest.raises(RuntimeError):
                semantic_extract(
                    df,
                    text_column="text",
                    output_column="out",
                    client=client,
                    schema=Sentiment,
                    prompt_template="{text}",
                    failure_mode=FailureMode.RAISE,
                )

    asyncio.run(_inner())


def test_unsupported_field_type_raises_not_implemented() -> None:
    class Nested(BaseModel):
        inner: dict[str, str]

    from lattice.polars_ext import _struct_dtype

    with pytest.raises(NotImplementedError):
        _struct_dtype(Nested)


# --- edge cases ---------------------------------------------------------

BASE = "http://localhost:8080"
OK = '{"label": "pos", "confidence": 0.5}'


def _config() -> ClientConfig:
    return ClientConfig(
        base_url=BASE, model="test-model", max_retries=0, rpm=10_000, tpm=10_000_000
    )


def _prompt_of(request: httpx.Request) -> str:
    return json.loads(request.content)["messages"][-1]["content"]


def _echo_handler(request: httpx.Request) -> httpx.Response:
    """Answers with the prompt as the label, so each row's output can be
    traced back to its input."""
    label = _prompt_of(request)
    return httpx.Response(
        200, json=_chat_response(json.dumps({"label": label, "confidence": 1.0}))
    )


async def _run(df, handler=_echo_handler, **kwargs):
    kwargs.setdefault("text_column", "text")
    kwargs.setdefault("output_column", "out")
    kwargs.setdefault("schema", Sentiment)
    kwargs.setdefault("prompt_template", "{text}")
    kwargs.setdefault("failure_mode", FailureMode.RAISE)
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=handler)
        async with LLMClient(_config()) as client:
            result = await semantic_extract_async(df, client=client, **kwargs)
    return result, route


@pytest.mark.asyncio
async def test_empty_frame_gets_an_empty_typed_column_and_no_calls():
    df = pl.DataFrame({"text": []}, schema={"text": pl.Utf8})
    result, route = await _run(df)
    assert result.height == 0
    assert result.schema["out"] == pl.Struct(
        {"label": pl.Utf8, "confidence": pl.Float64}
    )
    assert route.call_count == 0


@pytest.mark.asyncio
async def test_null_text_rows_get_null_output_without_a_call():
    df = pl.DataFrame({"text": ["a", None, "b", None]})
    result, route = await _run(df)
    assert route.call_count == 2
    assert sorted(_prompt_of(c.request) for c in route.calls) == ["a", "b"]
    labels = result["out"].struct.field("label").to_list()
    assert labels == ["a", None, "b", None]


@pytest.mark.asyncio
async def test_all_null_text_column_makes_no_calls():
    df = pl.DataFrame({"text": [None, None]}, schema={"text": pl.Utf8})
    result, route = await _run(df)
    assert route.call_count == 0
    assert result["out"].struct.field("label").to_list() == [None, None]


@pytest.mark.asyncio
async def test_results_stay_in_row_order_when_responses_arrive_out_of_order():
    df = pl.DataFrame({"text": [f"row{i}" for i in range(8)]})

    async def reversed_latency(request: httpx.Request) -> httpx.Response:
        row = int(_prompt_of(request).removeprefix("row"))
        await asyncio.sleep(0.005 * (8 - row))  # first row answers last
        return _echo_handler(request)

    result, _ = await _run(df, handler=reversed_latency)
    labels = result["out"].struct.field("label").to_list()
    assert labels == [f"row{i}" for i in range(8)]


@pytest.mark.asyncio
async def test_other_columns_are_preserved_untouched():
    df = pl.DataFrame(
        {"id": [3, 1, 2], "text": ["x", "y", "z"], "flag": [True, None, False]}
    )
    result, _ = await _run(df)
    assert result.columns == ["id", "text", "flag", "out"]
    assert result.select("id", "text", "flag").equals(df)


@pytest.mark.asyncio
async def test_output_column_with_an_existing_name_replaces_it():
    df = pl.DataFrame({"text": ["a"], "out": [123]})
    result, _ = await _run(df)
    assert result.columns == ["text", "out"]
    assert result["out"].struct.field("label").to_list() == ["a"]


@pytest.mark.asyncio
async def test_output_can_overwrite_the_text_column_itself():
    df = pl.DataFrame({"text": ["a", "b"]})
    result, _ = await _run(df, output_column="text")
    assert result.columns == ["text"]
    assert result["text"].struct.field("label").to_list() == ["a", "b"]


@pytest.mark.asyncio
async def test_missing_text_column_raises_before_any_call():
    df = pl.DataFrame({"body": ["a"]})
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        await _run(df)


@pytest.mark.asyncio
async def test_non_string_text_is_formatted_with_str():
    df = pl.DataFrame({"text": [1, 22]})
    result, _ = await _run(df, prompt_template="n={text}")
    assert result["out"].struct.field("label").to_list() == ["n=1", "n=22"]


@pytest.mark.asyncio
async def test_braces_in_the_row_text_are_sent_literally():
    df = pl.DataFrame({"text": ['{"a": {text}} {0}']})
    result, _ = await _run(df)
    assert result["out"].struct.field("label").to_list() == ['{"a": {text}} {0}']


@pytest.mark.asyncio
async def test_doubled_braces_in_the_template_are_literal():
    df = pl.DataFrame({"text": ["hi"]})
    result, _ = await _run(df, prompt_template='Reply like {{"label": ...}}: {text}')
    assert result["out"].struct.field("label").to_list() == [
        'Reply like {"label": ...}: hi'
    ]


@pytest.mark.asyncio
async def test_text_can_appear_more_than_once_in_the_template():
    df = pl.DataFrame({"text": ["x"]})
    result, _ = await _run(df, prompt_template="{text}/{text}")
    assert result["out"].struct.field("label").to_list() == ["x/x"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "no placeholder",
        "{text} and {other}",
        "{0}",
        "{}",
        '{"label": "x"} {text}',
        "{text",
        "text}",
        "{text.upper}",
    ],
)
async def test_bad_templates_are_rejected_before_any_call(template):
    df = pl.DataFrame({"text": ["a", "b"]})
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=_echo_handler)
        async with LLMClient(_config()) as client:
            with pytest.raises(ValueError, match="prompt_template"):
                await semantic_extract_async(
                    df,
                    text_column="text",
                    output_column="out",
                    client=client,
                    schema=Sentiment,
                    prompt_template=template,
                    failure_mode=FailureMode.RAISE,
                )
    assert route.call_count == 0


@pytest.mark.asyncio
async def test_system_prompt_is_sent_with_every_row():
    df = pl.DataFrame({"text": ["a", "b"]})
    _, route = await _run(df, system_prompt="classify")
    for call in route.calls:
        messages = json.loads(call.request.content)["messages"]
        assert messages[0] == {"role": "system", "content": "classify"}


@pytest.mark.asyncio
async def test_mixed_success_and_degraded_rows_under_none_mode():
    df = pl.DataFrame({"text": ["good", "bad", "good"]})

    def handler(request: httpx.Request) -> httpx.Response:
        if _prompt_of(request) == "bad":
            return httpx.Response(200, json=_chat_response("garbage"))
        return httpx.Response(200, json=_chat_response(OK))

    result, _ = await _run(
        df, handler=handler, failure_mode=FailureMode.NONE, max_validation_retries=0
    )
    assert result["out"].struct.field("label").to_list() == ["pos", None, "pos"]


@pytest.mark.asyncio
async def test_raise_mode_surfaces_an_llm_error_from_any_row():
    df = pl.DataFrame({"text": ["a", "b"]})

    def handler(request: httpx.Request) -> httpx.Response:
        if _prompt_of(request) == "b":
            return httpx.Response(400, json={})
        return _echo_handler(request)

    with pytest.raises(LLMError):
        await _run(df, handler=handler)


class AllTypes(BaseModel):
    s: str
    i: int
    f: float
    b: bool
    oi: int | None
    of: float | None


def test_struct_dtype_maps_every_supported_type():
    from lattice.polars_ext import _struct_dtype

    assert _struct_dtype(AllTypes) == pl.Struct(
        {
            "s": pl.Utf8,
            "i": pl.Int64,
            "f": pl.Float64,
            "b": pl.Boolean,
            "oi": pl.Int64,
            "of": pl.Float64,
        }
    )


@pytest.mark.asyncio
async def test_all_supported_types_round_trip_including_nulls():
    df = pl.DataFrame({"text": ["x"]})
    payload = {"s": "a", "i": 2, "f": 0.5, "b": False, "oi": None, "of": None}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response(json.dumps(payload)))

    result, _ = await _run(df, handler=handler, schema=AllTypes)
    assert result["out"].to_list() == [payload]


class WithUnion(BaseModel):
    v: int | str


@pytest.mark.asyncio
async def test_unsupported_schema_fails_before_any_call():
    df = pl.DataFrame({"text": ["x"]})
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=_echo_handler)
        async with LLMClient(_config()) as client:
            with pytest.raises(NotImplementedError, match="unions of several types"):
                await semantic_extract_async(
                    df,
                    text_column="text",
                    output_column="out",
                    client=client,
                    schema=WithUnion,
                    prompt_template="{text}",
                    failure_mode=FailureMode.RAISE,
                )
    assert route.call_count == 0


# --- bounded workers ----------------------------------------------------


def _config_with(max_concurrency: int) -> ClientConfig:
    return ClientConfig(
        base_url=BASE,
        model="test-model",
        max_retries=0,
        rpm=10_000,
        tpm=10_000_000,
        max_concurrency=max_concurrency,
    )


async def _run_with(df, handler, *, max_concurrency, **kwargs):
    kwargs.setdefault("failure_mode", FailureMode.RAISE)
    kwargs.setdefault("max_validation_retries", 0)
    with respx.mock(base_url=BASE, assert_all_called=False) as mock:
        route = mock.post("/v1/chat/completions").mock(side_effect=handler)
        async with LLMClient(_config_with(max_concurrency)) as client:
            outcome: pl.DataFrame | Exception
            try:
                outcome = await semantic_extract_async(
                    df,
                    text_column="text",
                    output_column="out",
                    client=client,
                    schema=Sentiment,
                    prompt_template="{text}",
                    **kwargs,
                )
            except Exception as exc:
                outcome = exc
    return outcome, route


def _good_unless_bad(request: httpx.Request) -> httpx.Response:
    if _prompt_of(request) == "bad":
        return httpx.Response(200, json=_chat_response("not json"))
    return httpx.Response(200, json=_chat_response(OK))


@pytest.mark.asyncio
async def test_no_new_rows_start_after_the_first_failure():
    df = pl.DataFrame({"text": ["bad", "a", "b", "c", "d"]})
    outcome, route = await _run_with(df, _good_unless_bad, max_concurrency=1)
    assert isinstance(outcome, ExtractionError)
    assert [_prompt_of(c.request) for c in route.calls] == ["bad"]


@pytest.mark.asyncio
async def test_rows_in_flight_at_the_failure_still_finish():
    df = pl.DataFrame({"text": ["slow", "bad", "x", "y", "z"]})
    finished: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        prompt = _prompt_of(request)
        if prompt == "slow":
            await asyncio.sleep(0.05)
        response = _good_unless_bad(request)
        finished.append(prompt)
        return response

    outcome, route = await _run_with(df, handler, max_concurrency=2)
    assert isinstance(outcome, ExtractionError)
    assert route.call_count == 2
    assert sorted(finished) == ["bad", "slow"]


@pytest.mark.asyncio
async def test_llm_error_also_stops_new_rows_under_none_mode():
    df = pl.DataFrame({"text": ["down", "a", "b"]})

    def handler(request: httpx.Request) -> httpx.Response:
        if _prompt_of(request) == "down":
            return httpx.Response(400)
        return _good_unless_bad(request)

    outcome, route = await _run_with(
        df, handler, max_concurrency=1, failure_mode=FailureMode.NONE
    )
    assert isinstance(outcome, LLMError)
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_only_max_concurrency_rows_are_in_progress_at_once(monkeypatch):
    """The client's semaphore already bounds HTTP requests; this checks the
    rows themselves aren't all started (and held in memory) up front."""
    from lattice import polars_ext

    active = 0
    peak = 0
    real_extract = polars_ext.extract

    async def counting_extract(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            return await real_extract(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(polars_ext, "extract", counting_extract)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.001)
        return _good_unless_bad(request)

    df = pl.DataFrame({"text": [f"row{i}" for i in range(60)]})
    outcome, route = await _run_with(df, handler, max_concurrency=4)
    assert outcome.height == 60
    assert route.call_count == 60
    assert peak == 4


@pytest.mark.asyncio
async def test_none_mode_degrades_every_failing_row_and_keeps_going():
    df = pl.DataFrame({"text": ["bad", "a", "bad", "b"]})
    outcome, route = await _run_with(
        df, _good_unless_bad, max_concurrency=1, failure_mode=FailureMode.NONE
    )
    assert route.call_count == 3  # the two "bad" rows share one call
    assert outcome["out"].struct.field("label").to_list() == [None, "pos", None, "pos"]


@pytest.mark.asyncio
async def test_more_workers_than_rows_is_fine():
    df = pl.DataFrame({"text": ["a"]})
    outcome, route = await _run_with(df, _good_unless_bad, max_concurrency=16)
    assert outcome.height == 1
    assert route.call_count == 1


# --- richer schemas -----------------------------------------------------


class Colour(enum.StrEnum):
    RED = "red"
    BLUE = "blue"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Weight(enum.Enum):
    WHOLE = 1
    HALF = 0.5


class Inner(BaseModel):
    x: int
    tags: list[str]


class Rich(BaseModel):
    tags: list[str]
    scores: list[float] | None
    inner: Inner
    maybe_inner: Inner | None
    items: list[Inner]
    priority: Literal["low", "high"]
    colour: Colour
    level: Level
    flag: Literal[True, False]
    weight: Weight
    bounded: Annotated[int, Field(ge=0)]
    counts: list[Annotated[int, Field(ge=0)]]
    matrix: list[list[int]]


RICH_DTYPE = pl.Struct(
    {
        "tags": pl.List(pl.Utf8),
        "scores": pl.List(pl.Float64),
        "inner": pl.Struct({"x": pl.Int64, "tags": pl.List(pl.Utf8)}),
        "maybe_inner": pl.Struct({"x": pl.Int64, "tags": pl.List(pl.Utf8)}),
        "items": pl.List(pl.Struct({"x": pl.Int64, "tags": pl.List(pl.Utf8)})),
        "priority": pl.Utf8,
        "colour": pl.Utf8,
        "level": pl.Int64,
        "flag": pl.Boolean,
        "weight": pl.Float64,
        "bounded": pl.Int64,
        "counts": pl.List(pl.Int64),
        "matrix": pl.List(pl.List(pl.Int64)),
    }
)

RICH_ANSWER = {
    "tags": ["a", "b"],
    "scores": None,
    "inner": {"x": 1, "tags": []},
    "maybe_inner": None,
    "items": [{"x": 2, "tags": ["c"]}, {"x": 3, "tags": []}],
    "priority": "high",
    "colour": "blue",
    "level": 2,
    "flag": True,
    "weight": 0.5,
    "bounded": 7,
    "counts": [0, 3],
    "matrix": [[1, 2], [3]],
}


def test_rich_schemas_map_to_nested_polars_types():
    from lattice.polars_ext import _struct_dtype

    assert _struct_dtype(Rich) == RICH_DTYPE


@pytest.mark.asyncio
async def test_rich_schema_values_round_trip_into_the_column():
    df = pl.DataFrame({"text": ["x", None]})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_response(json.dumps(RICH_ANSWER)))

    result, _ = await _run(df, handler=handler, schema=Rich)
    assert result.schema["out"] == RICH_DTYPE
    # a null text gets a struct whose fields are all null, as for flat schemas
    assert result["out"].to_list() == [RICH_ANSWER, dict.fromkeys(RICH_ANSWER)]
    # nested fields are ordinary Polars data
    assert result["out"].struct.field("items").list.len().to_list() == [2, None]


class SelfReferencing(BaseModel):
    name: str
    children: list[SelfReferencing]


class MixedLiteral(BaseModel):
    v: Literal["a", 1]


class MixedEnum(enum.Enum):
    A = "a"
    B = 2


class WithMixedEnum(BaseModel):
    v: MixedEnum


class WithDict(BaseModel):
    v: dict[str, int]


class WithBareList(BaseModel):
    v: list  # type: ignore[type-arg]


class WithTuple(BaseModel):
    v: tuple[int, int]


@pytest.mark.parametrize(
    ("schema", "message"),
    [
        (WithUnion, "unions of several types"),
        (WithDict, "Dicts"),
        (WithBareList, "needs its item type"),
        (WithTuple, "tuple"),
        (MixedLiteral, "values of types"),
        (WithMixedEnum, "values of types"),
        (SelfReferencing, "contains itself"),
    ],
    ids=lambda v: v.__name__ if isinstance(v, type) else None,
)
def test_schemas_without_a_polars_type_raise_not_implemented(schema, message):
    from lattice.polars_ext import _struct_dtype

    with pytest.raises(NotImplementedError, match=message):
        _struct_dtype(schema)


# --- each distinct text is asked once -----------------------------------


@pytest.mark.asyncio
async def test_repeated_texts_share_one_call_and_every_row_gets_the_answer():
    df = pl.DataFrame({"text": ["a", "b", "a", None, "a", "b"]})
    result, route = await _run(df)
    assert sorted(_prompt_of(c.request) for c in route.calls) == ["a", "b"]
    assert result["out"].struct.field("label").to_list() == [
        "a",
        "b",
        "a",
        None,
        "a",
        "b",
    ]


@pytest.mark.asyncio
async def test_rows_are_deduplicated_by_prompt_so_equal_values_of_any_type_share():
    # 1 and "1" format to the same prompt: one call
    df = pl.DataFrame({"n": [1, 2, 1]})
    result, route = await _run(df, text_column="n", prompt_template="n={text}")
    assert route.call_count == 2
    assert result["out"].struct.field("label").to_list() == ["n=1", "n=2", "n=1"]


@pytest.mark.asyncio
async def test_a_failing_repeated_text_names_its_first_row(caplog):
    caplog.set_level(logging.WARNING, logger="lattice")
    df = pl.DataFrame({"text": ["a", "bad", "bad", "b"]})
    outcome, route = await _run_with(df, _good_unless_bad, max_concurrency=1)
    assert isinstance(outcome, ExtractionError)
    assert [_prompt_of(c.request) for c in route.calls] == ["a", "bad"]
    assert "row 1 failed (ExtractionError): stopping, 1 of 3 distinct texts" in (
        caplog.text
    )


@pytest.mark.asyncio
async def test_when_two_rows_fail_at_once_the_first_failure_is_raised(caplog):
    caplog.set_level(logging.WARNING, logger="lattice")

    async def slow_failure(request: httpx.Request) -> httpx.Response:
        # long enough for both workers to have a request in flight
        await asyncio.sleep(0.02)
        return httpx.Response(400)

    df = pl.DataFrame({"text": ["bad-1", "bad-2", "a"]})
    outcome, route = await _run_with(df, slow_failure, max_concurrency=2)
    assert isinstance(outcome, LLMError)
    assert route.call_count == 2  # both in flight, the third never started
    assert caplog.text.count("stopping") == 1  # only the first is logged
