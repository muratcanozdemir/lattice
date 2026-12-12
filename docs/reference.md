# API reference

Everything below is importable from `lattice`. Parameters after `*` are
keyword-only. The [guides](index.md#where-to-go-next) explain the
behaviour; this page lists it.

## Client

### `ClientConfig`

A frozen dataclass. Invalid values raise `ValueError` when it is made.

| Field | Type | Default | Must be |
|---|---|---|---|
| `base_url` | `str` | *(required)* | not empty |
| `api_key` | <code>str &#124; None</code> | `None` | |
| `model` | `str` | `""` | |
| `rpm` | `float` | `60.0` | > 0 |
| `tpm` | `float` | `60_000.0` | > 0 |
| `max_concurrency` | `int` | `8` | ≥ 1 |
| `timeout_seconds` | `float` | `30.0` | > 0 |
| `max_retries` | `int` | `3` | ≥ 0 |
| `backoff_base_seconds` | `float` | `1.0` | ≥ 0 |
| `max_retry_after_seconds` | `float` | `60.0` | ≥ 0 |
| `price_per_1k` | <code>tuple[float, float] &#124; None</code> | `None` | both ≥ 0 |
| `embedding_model` | `str` | `""` | |
| `embedding_price_per_1k` | <code>float &#124; None</code> | `None` | ≥ 0 |

See [The client](guides/client.md#configuration).

### `LLMClient(config, *, metrics=None)`

| | |
|---|---|
| `await acomplete(messages, *, temperature=0.0, max_tokens=None, response_format=None, extra_body=None) -> ChatResult` | one chat completion, rate-limited and retried. `messages`: `Sequence[Mapping[str, Any]]`. Raises `LLMError`. |
| `await aembed(texts, *, model=None, dimensions=None, extra_body=None) -> EmbeddingResult` | one embeddings request for a list of strings. Raises `LLMError`; `TypeError` for non-string texts; `ValueError` for `dimensions` < 1. |
| `await aclose()` | closes the connections; the client stays usable. Safe to call twice. |
| `async with LLMClient(...) as client:` | calls `aclose()` on exit |
| `config` | the `ClientConfig` |
| `metrics` | the attached `MetricsCollector`, or `None` |

Raises `RuntimeError` if used, or closed, from a second event loop while
the first is still running. See [Lifecycle](guides/client.md#lifecycle-async-with-aclose-event-loops).

### `ChatResult`

| Field | Type | |
|---|---|---|
| `text` | `str` | the first choice's message content; `""` if there is none |
| `usage` | `Usage` | |
| `model` | `str` | the response's `model`, else `config.model` |
| `raw` | `dict[str, Any]` | the parsed response body |

### `EmbeddingResult`

| Field | Type | |
|---|---|---|
| `vectors` | `list[list[float]]` | one per input text, in input order |
| `usage` | `Usage` | `completion_tokens` is always 0 |
| `model` | `str` | the response's `model`, else the model asked for |
| `raw` | `dict[str, Any]` | the parsed response body |

### `Usage`

| Field | Type | |
|---|---|---|
| `prompt_tokens`, `completion_tokens`, `total_tokens` | `int` | as reported by the server; `0` when the response has no `usage` |
| `cost_usd` | <code>float &#124; None</code> | from `price_per_1k`; `None` when unpriced |

### `LLMError`

`Exception` subclass. The endpoint failed: retries exhausted, a
non-retryable status, a response that isn't a chat completion, or a
`Retry-After` beyond `max_retry_after_seconds`. The last underlying
exception, if any, is its `__cause__`.

## Extraction

### `extract(client, *, prompt, schema, failure_mode, max_validation_retries=2, temperature=0.0, system_prompt=None)`

`async`. Returns an instance of `schema`, or `None` under
`FailureMode.NONE`. Raises `ExtractionError` (under `RAISE`), `LLMError`,
or `ValueError` for negative `max_validation_retries`. See
[Structured extraction](guides/extraction.md).

### `FailureMode`

| Member | After `max_validation_retries` bad answers |
|---|---|
| `FailureMode.RAISE` | raise `ExtractionError` |
| `FailureMode.NONE` | return `None` (a row of nulls in `semantic_extract`) |

### `ExtractionError(message, *, last_response, last_error)`

`Exception` subclass, with `last_response: str` (the model's last answer)
and `last_error: str` (why it failed to parse or validate).

## DataFrames

### `semantic_extract(df, *, text_column, output_column, client, schema, prompt_template, failure_mode, max_validation_retries=2, system_prompt=None) -> pl.DataFrame`

Sync: runs `asyncio.run`, and closes the client's connections at the end.
Returns `df` with `output_column` added (or replaced) as a struct of
`schema`'s fields. Rows with the same prompt share one call.

| Raises | When |
|---|---|
| `ValueError` | `prompt_template` isn't a valid template with `{text}` as its only field |
| `NotImplementedError` | `schema` has a field with no Polars type: a union of several types, a dict, a tuple, a `Literal`/`Enum` of mixed value types, or a model containing itself. See [Schemas](guides/dataframes.md#schemas). |
| `polars.exceptions.ColumnNotFoundError` | `text_column` isn't in `df` |
| `ExtractionError` | a row had no valid answer, under `FailureMode.RAISE` |
| `LLMError` | the endpoint failed for a row |
| `RuntimeError` | called inside a running event loop: use `semantic_extract_async` |

See [DataFrames](guides/dataframes.md).

### `semantic_extract_async(...)`

The same parameters, result and errors, as a coroutine. It leaves the
client open.

### `semantic_embed(df, *, text_column, output_column, client, batch_size=64, model=None, dimensions=None) -> pl.DataFrame`

Sync, like `semantic_extract`. Returns `df` with `output_column` added (or
replaced) as `List(Float64)` vectors; null for null text. Each distinct
text is embedded once, `batch_size` texts a request. Raises `ValueError`
for `batch_size` < 1, `ColumnNotFoundError`, `LLMError`, and
`RuntimeError` inside a running event loop. See
[Computing embeddings](guides/similarity-joins.md#computing-embeddings-semantic_embed).

### `semantic_embed_async(...)`

The same parameters, result and errors, as a coroutine. It leaves the
client open.

## Similarity joins

### `sim_join(left, right, *, left_embedding_col, right_embedding_col, k, method="exact", chunk_size=4096, threads=1, connectivity=None, expansion_add=None, expansion_search=None, similarity_col="similarity", left_prefix="left_", right_prefix="right_") -> pl.DataFrame`

| Parameter | Must be | |
|---|---|---|
| `k` | ≥ 1 | matches per left row |
| `method` | `"exact"` or `"approximate"` | |
| `chunk_size` | ≥ 1 | exact only: right rows compared at a time |
| `threads` | ≥ 0 | approximate only: index build threads; `0` = all cores |
| `connectivity`, `expansion_add`, `expansion_search` | ≥ 1 or `None` | approximate only; `ValueError` with `method="exact"` |

Raises `ValueError` for any of the above, an embedding column with null
rows, NaN or infinite values or vectors of unequal length, a dimension
mismatch between the sides, or output column names that clash; and
`ColumnNotFoundError` for a missing column. With an empty `left` or
`right` it returns an empty DataFrame with no columns. See
[Similarity joins](guides/similarity-joins.md).

## Snapshots

| | |
|---|---|
| `write_snapshot(df, *, table, root, timestamp=None) -> Path` | `ValueError`: bad table name, naive timestamp. `FileExistsError`: a snapshot with this timestamp exists. |
| `read_latest(table, root) -> pl.DataFrame` | `FileNotFoundError`: unknown table |
| `list_snapshots(table, root) -> list[str]` | file names in the order written; `[]` for an unknown table |
| `rollback(table, root, *, to_snapshot) -> None` | `FileNotFoundError`: unknown table. `ValueError`: not one of its snapshots. |

`root` is a `str` or `Path`. See [Snapshots](guides/snapshots.md).

## Metrics

### `MetricsCollector()`

| | |
|---|---|
| `metrics` | a `PipelineMetrics` snapshot of the totals so far |
| `await record_success(*, prompt_tokens, completion_tokens, total_tokens, cost_usd)` | called by the client after each call |
| `await record_failure()` | called by the client after each failed call |

### `PipelineMetrics`

| Field | Type | |
|---|---|---|
| `num_calls` | `int` | successful and failed calls |
| `num_failed_calls` | `int` | calls that raised `LLMError` |
| `total_prompt_tokens`, `total_completion_tokens`, `total_tokens` | `int` | over successful calls |
| `total_cost_usd` | `float` | over priced calls |
| `cost_complete` | `bool` | `False` if any successful call had no price |

See [Cost and usage](guides/client.md#cost-and-usage-metricscollector).
