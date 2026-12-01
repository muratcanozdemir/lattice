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
import logging
import string
import types
import typing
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


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    """Returns (inner_type, is_optional) for `T | None` / `Optional[T]`."""
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0], True
    return annotation, False


def _field_dtype(annotation: Any) -> pl.DataType:
    inner, _ = _unwrap_optional(annotation)
    dtype = _PRIMITIVE_DTYPE_MAP.get(inner)
    if dtype is None:
        raise NotImplementedError(
            f"semantic_extract supports flat schemas of str/int/float/bool "
            f"(optionally wrapped in Optional) only; got field type {inner!r}. "
            f"Nested models, lists, and dicts aren't supported - this is a "
            f"deliberate scope cut, not an oversight. Flatten the schema or "
            f"post-process with regular Polars struct/unnest operations."
        )
    return dtype


def _struct_dtype(schema: type[BaseModel]) -> pl.Struct:
    fields = {
        name: _field_dtype(info.annotation)
        for name, info in schema.model_fields.items()
    }
    return pl.Struct(fields)


def _model_to_dict(model: BaseModel | None, schema: type[BaseModel]) -> dict[str, Any]:
    if model is None:
        return dict.fromkeys(schema.model_fields)
    return model.model_dump()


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
    whose text is null get a null result without calling the model.

    Rows are worked through by client.config.max_concurrency workers, so
    only that many are in flight at a time however large the frame (the
    client's rpm/tpm buckets throttle further). After the first error - an
    ExtractionError under FailureMode.RAISE, or an LLMError in either mode -
    no new row is started: rows already in flight finish, then that first
    error is raised. Rows after it are never sent, so a failing pipeline
    stops spending on calls whose results would be discarded.
    """
    _check_prompt_template(prompt_template)
    texts = df.get_column(text_column).to_list()

    async def _one(text: object) -> BaseModel | None:
        if text is None:
            return None
        prompt = prompt_template.format(text=text)
        return await extract(
            client,
            prompt=prompt,
            schema=schema,
            failure_mode=failure_mode,
            max_validation_retries=max_validation_retries,
            system_prompt=system_prompt,
        )

    results: list[BaseModel | None] = [None] * len(texts)
    first_error: Exception | None = None
    # One iterator shared by all workers: next() never awaits, so each row
    # is handed to exactly one worker.
    rows = iter(enumerate(texts))
    started = 0

    async def _worker() -> None:
        nonlocal first_error, started
        for index, text in rows:
            if first_error is not None:
                return
            started += 1
            try:
                results[index] = await _one(text)
            # Any error stops the batch; it is re-raised once every worker
            # has finished the row it was on.
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                    logger.warning(
                        "row %d failed (%s): stopping, %d of %d rows not started",
                        index,
                        type(exc).__name__,
                        len(texts) - started,
                        len(texts),
                    )
                return

    workers = min(client.config.max_concurrency, len(texts))
    await asyncio.gather(*(_worker() for _ in range(workers)))
    if first_error is not None:
        raise first_error
    null_inputs = sum(text is None for text in texts)
    logger.info(
        "%s: %d rows, %d extracted, %d null input, %d without a valid response",
        output_column,
        len(texts),
        sum(result is not None for result in results),
        null_inputs,
        sum(result is None for result in results) - null_inputs,
    )

    dicts = [_model_to_dict(r, schema) for r in results]
    struct_series = pl.Series(output_column, dicts, dtype=_struct_dtype(schema))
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
