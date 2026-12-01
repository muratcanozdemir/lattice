"""Bridge between LLMClient/extract() and Polars DataFrames.

The fiddly part, as flagged in the charter: Polars' `map_elements` and
`map_batches` callbacks are synchronous. They're called from Polars'
own (possibly multi-threaded) execution, not from an asyncio event loop.
There is no way to `await` inside one without either:

  (a) running a fresh event loop per callback invocation (defeats the
      purpose - you lose cross-row concurrency, every row becomes a
      serial round trip), or
  (b) stepping outside the lazy/expression API entirely: pull the column
      out as a list, work through it with a pool of max_concurrency
      async workers (the client's semaphore and rate limits still apply),
      then reattach the results as a column.

This module does (b). It is therefore a DataFrame-level function, not a
Polars expression/plugin - you cannot compose it inside a
`.select(fc.semantic.extract(...))`-style lazy expression chain the way
fenic does, because that would require solving (a). If you want it
inside a lazy pipeline, materialize up to this point with `.collect()`
first, call this function, then continue.

semantic_extract() wraps asyncio.run() for convenience at a top-level
call site. If you're already inside a running event loop (a Jupyter
kernel, an async web handler, etc.), asyncio.run() will raise - use
semantic_extract_async() directly and await it instead.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import string
import types
import typing
from collections.abc import Awaitable, Callable
from typing import Any

import polars as pl
from pydantic import BaseModel

from lattice.client import LLMClient
from lattice.extract import FailureMode, extract

logger = logging.getLogger(__name__)

_PRIMITIVE_DTYPE_MAP: dict[type, pl.DataType] = {
    str: pl.Utf8(),
    int: pl.Int64(),
    float: pl.Float64(),
    bool: pl.Boolean(),
}

_UNSUPPORTED_HINT = (
    "semantic_extract supports str, int, float and bool fields, lists of "
    "them, nested models, Literal and Enum values of one of those types, "
    "and any of these made optional with `| None`"
)


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Returns (inner_type, is_optional) for `T | None` / `Optional[T]`."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


def _scalar_dtype(values: list[Any], what: str) -> pl.DataType:
    """The dtype of a set of Literal or Enum values, which must share a type."""
    kinds = {type(v) for v in values}
    if kinds == {bool}:
        return pl.Boolean()
    if kinds == {str}:
        return pl.Utf8()
    if kinds == {int}:
        return pl.Int64()
    if kinds and kinds <= {int, float}:
        return pl.Float64()
    raise NotImplementedError(
        f"{_UNSUPPORTED_HINT}; got {what} with values of types "
        f"{sorted(k.__name__ for k in kinds)}"
    )


def _field_dtype(annotation: Any, seen: tuple[type, ...] = ()) -> pl.DataType:
    inner, _ = _unwrap_optional(annotation)
    origin = typing.get_origin(inner)
    if origin is typing.Annotated:
        return _field_dtype(typing.get_args(inner)[0], seen)
    if inner in _PRIMITIVE_DTYPE_MAP:
        return _PRIMITIVE_DTYPE_MAP[inner]
    if origin is list or inner is list:
        args = typing.get_args(inner)
        if len(args) != 1:
            raise NotImplementedError(
                f"{_UNSUPPORTED_HINT}; a list needs its item type, as list[str]"
            )
        return pl.List(_field_dtype(args[0], seen))
    if origin is typing.Literal:
        return _scalar_dtype(list(typing.get_args(inner)), f"{inner!r}")
    if isinstance(inner, type) and issubclass(inner, enum.Enum):
        return _scalar_dtype([member.value for member in inner], inner.__name__)
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        if inner in seen:
            raise NotImplementedError(
                f"{_UNSUPPORTED_HINT}; {inner.__name__} contains itself, which "
                f"a Polars struct can't"
            )
        return _struct_dtype(inner, (*seen, inner))
    raise NotImplementedError(
        f"{_UNSUPPORTED_HINT}; got field type {inner!r}. Dicts and unions of "
        f"several types have no Polars column type: restructure the schema, "
        f"or call extract() yourself and build the column with Polars."
    )


def _struct_dtype(schema: type[BaseModel], seen: tuple[type, ...] = ()) -> pl.Struct:
    fields = {
        name: _field_dtype(info.annotation, seen or (schema,))
        for name, info in schema.model_fields.items()
    }
    return pl.Struct(fields)


def _model_to_dict(model: BaseModel | None, schema: type[BaseModel]) -> dict[str, Any]:
    if model is None:
        return dict.fromkeys(schema.model_fields)
    # JSON mode: Enum members become their values, nested models dicts,
    # which is what the struct column holds.
    return model.model_dump(mode="json")


def _check_prompt_template(prompt_template: str) -> None:
    """The template must reference {text} and nothing else.

    Checked once up front: otherwise a template without {text} sends the
    same prompt for every row, and a stray brace (e.g. a JSON example in
    the prompt) fails with a KeyError on the first row only after the
    batch has started.
    """
    try:
        fields = {
            name
            for _, name, _, _ in string.Formatter().parse(prompt_template)
            if name is not None
        }
    except ValueError as exc:
        raise ValueError(
            f"prompt_template is not a valid str.format() template: {exc}. "
            f"Write literal braces as {{{{ and }}}}."
        ) from exc
    if fields != {"text"}:
        raise ValueError(
            f"prompt_template must contain {{text}} and no other fields, "
            f"got {sorted(fields)}. Write literal braces as {{{{ and }}}}."
        )


async def _work_through(
    count: int,
    workers: int,
    work: Callable[[int], Awaitable[None]],
    describe_failure: Callable[[int], str],
    unit: str,
) -> None:
    """Run work(i) for every i in range(count) with `workers` workers.

    After the first error no new item is started: items already in flight
    finish, then that first error is raised. Items after it are never
    sent, so a failing batch stops spending on calls whose results would
    be discarded.
    """
    first_error: Exception | None = None
    # One iterator shared by all workers: next() never awaits, so each
    # item is handed to exactly one worker.
    items = iter(range(count))
    started = 0

    async def _worker() -> None:
        nonlocal first_error, started
        for index in items:
            if first_error is not None:
                return
            started += 1
            try:
                await work(index)
            # Any error stops the batch; it is re-raised once every worker
            # has finished the item it was on.
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                    logger.warning(
                        "%s failed (%s): stopping, %d of %d %s not started",
                        describe_failure(index),
                        type(exc).__name__,
                        count - started,
                        count,
                        unit,
                    )
                return

    await asyncio.gather(*(_worker() for _ in range(min(workers, count))))
    if first_error is not None:
        raise first_error


async def semantic_extract_async(
    df: pl.DataFrame,
    *,
    text_column: str,
    output_column: str,
    client: LLMClient,
    schema: type[BaseModel],
    prompt_template: str,
    failure_mode: FailureMode,
    max_validation_retries: int = 2,
    system_prompt: str | None = None,
) -> pl.DataFrame:
    """Async entry point - await this directly if you're already in a loop.

    prompt_template is a str.format() template; the source text for each
    row is substituted as {text}; literal braces must be doubled. Rows
    whose text is null get a null result without calling the model, and
    rows with the same text share one call: the model is asked once per
    distinct prompt.

    Distinct prompts are worked through by client.config.max_concurrency
    workers, so only that many are in flight at a time however large the
    frame (the client's rpm/tpm buckets throttle further). After the first
    error - an ExtractionError under FailureMode.RAISE, or an LLMError in
    either mode - no new prompt is started: those already in flight
    finish, then that first error is raised.
    """
    _check_prompt_template(prompt_template)
    struct_dtype = _struct_dtype(schema)  # unsupported schemas fail before any call
    texts = df.get_column(text_column).to_list()
    row_prompts = [
        None if text is None else prompt_template.format(text=text) for text in texts
    ]
    # Each distinct prompt once, in order of first appearance, with the
    # first row that has it (for log messages).
    first_row: dict[str, int] = {}
    for row, prompt in enumerate(row_prompts):
        if prompt is not None and prompt not in first_row:
            first_row[prompt] = row
    prompts = list(first_row)
    answers: list[BaseModel | None] = [None] * len(prompts)

    async def _one(index: int) -> None:
        answers[index] = await extract(
            client,
            prompt=prompts[index],
            schema=schema,
            failure_mode=failure_mode,
            max_validation_retries=max_validation_retries,
            system_prompt=system_prompt,
        )

    await _work_through(
        len(prompts),
        client.config.max_concurrency,
        _one,
        lambda index: f"row {first_row[prompts[index]]}",
        "distinct texts",
    )

    by_prompt = dict(zip(prompts, answers, strict=True))
    results = [None if p is None else by_prompt[p] for p in row_prompts]
    null_inputs = sum(p is None for p in row_prompts)
    logger.info(
        "%s: %d rows (%d distinct texts), %d extracted, %d null input, "
        "%d without a valid response",
        output_column,
        len(texts),
        len(prompts),
        sum(result is not None for result in results),
        null_inputs,
        sum(result is None for result in results) - null_inputs,
    )

    dicts = [_model_to_dict(r, schema) for r in results]
    struct_series = pl.Series(output_column, dicts, dtype=struct_dtype)
    return df.with_columns(struct_series)


def semantic_extract(
    df: pl.DataFrame,
    *,
    text_column: str,
    output_column: str,
    client: LLMClient,
    schema: type[BaseModel],
    prompt_template: str,
    failure_mode: FailureMode,
    max_validation_retries: int = 2,
    system_prompt: str | None = None,
) -> pl.DataFrame:
    """Sync convenience wrapper. Raises RuntimeError if called from inside
    a running event loop - use semantic_extract_async() there instead."""

    async def _run() -> pl.DataFrame:
        try:
            return await semantic_extract_async(
                df,
                text_column=text_column,
                output_column=output_column,
                client=client,
                schema=schema,
                prompt_template=prompt_template,
                failure_mode=failure_mode,
                max_validation_retries=max_validation_retries,
                system_prompt=system_prompt,
            )
        finally:
            # This loop ends here: release its connections. The client
            # stays usable and reconnects on its next call.
            await client.aclose()

    return asyncio.run(_run())


async def semantic_embed_async(
    df: pl.DataFrame,
    *,
    text_column: str,
    output_column: str,
    client: LLMClient,
    batch_size: int = 64,
    model: str | None = None,
    dimensions: int | None = None,
) -> pl.DataFrame:
    """Embed every row's text with client.aembed() into a new column of
    vectors (List(Float64)), ready for sim_join.

    Null texts get a null vector without a call; other values are embedded
    as str(value). Each distinct text is embedded once, in requests of up
    to batch_size texts, worked through by client.config.max_concurrency
    workers. After the first failed request no new one is started and its
    LLMError is raised once those in flight finish.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    texts = df.get_column(text_column).to_list()
    row_texts = [None if text is None else str(text) for text in texts]
    distinct = list(dict.fromkeys(t for t in row_texts if t is not None))
    batches = [
        distinct[start : start + batch_size]
        for start in range(0, len(distinct), batch_size)
    ]
    vectors: dict[str, list[float]] = {}

    async def _one(index: int) -> None:
        result = await client.aembed(batches[index], model=model, dimensions=dimensions)
        vectors.update(zip(batches[index], result.vectors, strict=True))

    await _work_through(
        len(batches),
        client.config.max_concurrency,
        _one,
        lambda index: f"embedding request {index + 1} of {len(batches)}",
        "requests",
    )
    logger.info(
        "%s: %d rows, %d distinct texts embedded in %d requests, %d null input",
        output_column,
        len(texts),
        len(distinct),
        len(batches),
        sum(t is None for t in row_texts),
    )
    column = pl.Series(
        output_column,
        [None if t is None else vectors[t] for t in row_texts],
        dtype=pl.List(pl.Float64),
    )
    return df.with_columns(column)


def semantic_embed(
    df: pl.DataFrame,
    *,
    text_column: str,
    output_column: str,
    client: LLMClient,
    batch_size: int = 64,
    model: str | None = None,
    dimensions: int | None = None,
) -> pl.DataFrame:
    """Sync wrapper of semantic_embed_async(), as semantic_extract() is of
    semantic_extract_async(): it runs its own event loop and releases the
    client's connections when done."""

    async def _run() -> pl.DataFrame:
        try:
            return await semantic_embed_async(
                df,
                text_column=text_column,
                output_column=output_column,
                client=client,
                batch_size=batch_size,
                model=model,
                dimensions=dimensions,
            )
        finally:
            await client.aclose()

    return asyncio.run(_run())
