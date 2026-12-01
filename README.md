# lattice

Thin, dependency-minimal semantic dataframe ops over Polars. No platform,
no planner, no BYO-keys-to-someone-else's-product.

Five hard dependencies: `polars`, `pydantic` and `httpx` for the core,
plus `numpy` and `usearch` for `sim_join`. Works against any
OpenAI-compatible `/v1/chat/completions` endpoint — local or cloud — with
no provider-specific branching.

```bash
pip install lattice-polars
```

The package installs as `lattice-polars` (`lattice` was taken on PyPI) and
imports as `lattice`. Python 3.11 or newer.

Every Python example below is run by the test suite against a mocked
endpoint (`tests/test_readme.py`), so they stay in step with the code.

## Quickstart: local inference via llama.cpp

Start a llama.cpp server exposing the OpenAI-compatible API (CPU-only,
no GPU required):

```bash
llama-server -m ./models/your-model.gguf --host 0.0.0.0 --port 8080
```

Point `lattice` at it:

```python
import asyncio
from lattice import ClientConfig, LLMClient

async def main():
    config = ClientConfig(
        base_url="http://localhost:8080",
        model="local",          # llama.cpp ignores this field, but it's required by the schema
        api_key=None,           # no auth needed for a local server
        rpm=600,                # local server, set high — you're not rate-limited by a vendor
        tpm=1_000_000,
        max_concurrency=4,      # bound by your CPU thread budget, not a vendor quota
        timeout_seconds=120,    # CPU inference is slower than a hosted GPU endpoint
    )
    async with LLMClient(config) as client:
        result = await client.acomplete(
            [{"role": "user", "content": "Summarize: the quick brown fox..."}]
        )
        print(result.text)
        print(result.usage)

asyncio.run(main())
```

## Pointing at a hosted provider instead

Same client, different `base_url`/`api_key`/pricing:

```python
from lattice import ClientConfig

config = ClientConfig(
    base_url="https://api.openai.com",
    api_key="sk-...",
    model="gpt-4o-mini",
    rpm=500,
    tpm=200_000,
    price_per_1k=(0.15, 0.60),  # USD per 1K (prompt, completion) tokens, for cost tracking
)
```

### Rate limits, retries and `Retry-After`

`rpm` and `tpm` are two independent token buckets, because providers
enforce both. Every HTTP attempt, retries included, takes a request from
`rpm`; tokens are reserved from an estimate up front and reconciled
against the usage the response reports. A call that fails or is cancelled
gives its reservation back.

429, 500, 502, 503 and 504 are retried up to `max_retries` times with
exponential backoff (`backoff_base_seconds` × 2ⁿ, plus jitter); any other
error status fails at once. A `Retry-After` header is honoured as the
minimum wait, up to `max_retry_after_seconds` (default 60): a server that
asks for longer fails the call immediately instead of blocking it. Every
failure surfaces as `LLMError`.

## Structured extraction: `extract`

`extract` asks for JSON matching a Pydantic model (via `response_format`,
for servers that support schema-constrained decoding), validates the
answer, and on a validation failure asks again with the error in the
conversation, up to `max_validation_retries` times.

What happens once those retries are spent is a required choice, not a
default: `FailureMode.RAISE` fails closed with `ExtractionError`,
`FailureMode.NONE` returns `None` for the caller to check. A pipeline
feeding a decision should almost always raise.

```python
import asyncio
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, extract

class Preference(BaseModel):
    category: str
    value: str

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        preference = await extract(
            client,
            prompt="Extract the dietary preference from: I haven't eaten meat in years.",
            schema=Preference,
            failure_mode=FailureMode.RAISE,
            max_validation_retries=2,
        )
        print(preference)

asyncio.run(main())
```

Transport errors (`LLMError`) are never retried here or turned into
`None`: the client has already retried them.

## Over a DataFrame: `semantic_extract`

`semantic_extract` runs `extract` for every row of a text column and adds
the results as a struct column, one field per schema field. Schemas are
flat: `str`, `int`, `float`, `bool`, optionally `| None`.

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Sentiment(BaseModel):
    label: str
    confidence: float

reviews = pl.DataFrame({"review": ["Great product", "Broke after a day", None]})

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local", max_concurrency=4))
scored = semantic_extract(
    reviews,
    text_column="review",
    output_column="sentiment",
    client=client,
    schema=Sentiment,
    prompt_template="Classify the sentiment of this review: {text}",
    failure_mode=FailureMode.NONE,
)
print(scored.unnest("sentiment"))
```

- `prompt_template` is a `str.format` template with exactly one field,
  `{text}`; write literal braces as `{{` and `}}`. It is checked before
  any call is made.
- A null row gets a null result without calling the model.
- Rows go through `max_concurrency` workers, so memory doesn't grow with
  the frame. After the first error (`ExtractionError` under `RAISE`, or
  any `LLMError`) no new row starts: rows already in flight finish, then
  the error is raised.
- `semantic_extract` calls `asyncio.run`; inside a running event loop
  (Jupyter, an async web handler) `await semantic_extract_async(...)`
  instead. One client can be passed to any number of `semantic_extract`
  calls: each releases the client's connections when it ends, and the
  client reconnects on the next.

## Counting tokens and cost: `MetricsCollector`

Attach a collector to a client and it adds up every call:

```python
import asyncio
from lattice import ClientConfig, LLMClient, MetricsCollector

async def main():
    collector = MetricsCollector()
    config = ClientConfig(base_url="http://localhost:8080", model="local", price_per_1k=(0.15, 0.60))
    async with LLMClient(config, metrics=collector) as client:
        for question in ["What is Polars?", "What is HNSW?"]:
            await client.acomplete([{"role": "user", "content": question}])
    totals = collector.metrics
    print(totals)
    assert totals.num_calls == 2 and totals.cost_complete

asyncio.run(main())
```

`total_cost_usd` is only complete if every call was priced:
`cost_complete` turns `False` as soon as one wasn't. Failed calls count in
`num_calls` and `num_failed_calls`, never in tokens.

## `sim_join`: exact vs approximate

For each row of `left`, the `k` rows of `right` with the most similar
embedding (cosine), as one output row per match.

```python
import polars as pl
from lattice import sim_join

queries = pl.DataFrame({"q": ["cats"], "embedding": [[0.9, 0.1, 0.0]]})
documents = pl.DataFrame(
    {
        "doc": ["kitten care", "rocket engines", "dog training"],
        "embedding": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0]],
    }
)

# Exact (default) - deterministic, chunked for bounded memory.
matches = sim_join(
    queries, documents,
    left_embedding_col="embedding", right_embedding_col="embedding",
    k=2,
)
print(matches.select("left_q", "right_doc", "similarity"))
assert matches["right_doc"].to_list() == ["kitten care", "dog training"]

# Approximate - HNSW via usearch, for large `right` tables where
# brute-force compute (not just memory) becomes the bottleneck.
# The index is built single-threaded so results repeat between calls;
# pass threads=0 to build on all cores (faster, but not repeatable).
matches = sim_join(
    queries, documents,
    left_embedding_col="embedding", right_embedding_col="embedding",
    k=2, method="approximate",
    # optional HNSW tuning: higher trades speed and memory for recall
    connectivity=16, expansion_add=128, expansion_search=64,
)
```

Output columns are `left`'s prefixed `left_`, `right`'s prefixed `right_`,
and `similarity`; a name clash raises rather than overwriting. Equal
similarities are ordered by `right` row. Null, ragged, NaN or infinite
embeddings raise `ValueError`.

## Snapshots

A table is a directory of timestamped Parquet files plus a
`manifest.json` naming the latest. Rollback repoints the manifest and
deletes nothing, so it can itself be undone.

```python
import polars as pl
from datetime import UTC, datetime
from lattice import list_snapshots, read_latest, rollback, write_snapshot

write_snapshot(pl.DataFrame({"a": [1]}), table="scores", root="data",
               timestamp=datetime(2025, 1, 1, tzinfo=UTC))
write_snapshot(pl.DataFrame({"a": [2]}), table="scores", root="data",
               timestamp=datetime(2025, 1, 2, tzinfo=UTC))

first, second = list_snapshots("scores", root="data")
rollback("scores", root="data", to_snapshot=first)
assert read_latest("scores", root="data")["a"].to_list() == [1]
```

Files are written to a temporary name and renamed into place, so a crash
never leaves a half-written snapshot or manifest. Timestamps must be
timezone-aware and are stored as UTC; writing the same timestamp twice
raises `FileExistsError`. One writer per table: concurrent writers race
on the manifest.

## Logging

lattice logs under the `lattice` logger and prints nothing unless your
application configures logging:

```python
import logging

logging.basicConfig(level=logging.WARNING)
logging.getLogger("lattice").setLevel(logging.INFO)
```

- `WARNING`: each retry with its reason and wait; a request bigger than a
  whole rate limit; a `semantic_extract` batch stopping after a failed row.
- `INFO`: `extract` returning `None`; a per-batch summary of rows
  extracted, null and without a valid response.
- `DEBUG`: rate-limit waits; each failed validation attempt.

## Releases

Each release is on [PyPI](https://pypi.org/project/lattice-polars/) and
on [GitHub](https://github.com/muratcanozdemir/lattice/releases), where it
carries the wheel, the sdist, a CycloneDX SBOM of the runtime
dependencies, SLSA build provenance and an SBOM attestation, and
`SHA256SUMS`. The tagged code passes the test suite on Python 3.11-3.14
before anything is built from it. To check that a download was built by
this repository's release workflow:

```bash
gh attestation verify lattice_polars-0.1.0-py3-none-any.whl --repo muratcanozdemir/lattice
```

## What this is not

No dataframe planner, no MCP auto-generation, no managed table storage.
Parquet + Polars is the storage layer. If you need cost-aware reordering
of cheap filters ahead of expensive LLM calls, write your pipeline in
that order — there's no optimizer doing it for you, and there isn't
meant to be one.
