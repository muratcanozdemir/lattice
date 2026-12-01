# The client

`LLMClient` is an async client for one OpenAI-compatible endpoint: chat
completions (`acomplete`) and embeddings (`aembed`). Everything else in
lattice that calls a model — [`extract`](extraction.md),
[`semantic_extract`](dataframes.md),
[`semantic_embed`](similarity-joins.md#computing-embeddings-semantic_embed)
— goes through one, so its limits apply to all of it.

## Configuration

```python
from lattice import ClientConfig

config = ClientConfig(
    base_url="https://api.openai.com",
    api_key="sk-...",
    model="gpt-4o-mini",
    rpm=500,
    tpm=200_000,
    max_concurrency=8,
    timeout_seconds=30,
    max_retries=3,
    backoff_base_seconds=1.0,
    max_retry_after_seconds=60,
    price_per_1k=(0.00015, 0.0006),   # gpt-4o-mini: $0.15 / $0.60 per million
)
```

| Field | Default | |
|---|---|---|
| `base_url` | *(required)* | the server's root URL; requests go to `{base_url}/v1/chat/completions`. A trailing `/` is ignored. |
| `api_key` | `None` | sent as `Authorization: Bearer …`. None or empty sends no header (local servers). |
| `model` | `""` | the `model` field of every request |
| `rpm` | `60` | requests per minute. Every attempt counts, retries included. |
| `tpm` | `60_000` | tokens per minute (prompt + completion) |
| `max_concurrency` | `8` | requests in flight at once. Also the number of rows [`semantic_extract`](dataframes.md) works on at a time. |
| `timeout_seconds` | `30` | per HTTP attempt |
| `max_retries` | `3` | retries after the first attempt, for retryable failures |
| `backoff_base_seconds` | `1.0` | first retry's wait; doubles each retry, plus up to 10% jitter |
| `max_retry_after_seconds` | `60` | the longest `Retry-After` wait honoured; a longer one fails the call |
| `price_per_1k` | `None` | USD per 1,000 (prompt, completion) tokens — providers usually quote per million, so divide by 1,000. None: no cost is computed. |
| `embedding_model` | `""` | the model [`aembed`](#embeddings-aembed) asks for; empty uses `model` |
| `embedding_price_per_1k` | `None` | USD per 1,000 tokens embedded. None: embeddings have no cost. |

Settings that couldn't work are refused when the config is made, with a
`ValueError`: an empty `base_url`, `rpm`, `tpm` or `timeout_seconds` of 0
or less, `max_concurrency` below 1, negative retries, waits or prices.

## Making a call

```python
import asyncio
from lattice import ClientConfig, LLMClient

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        result = await client.acomplete(
            [
                {"role": "system", "content": "Answer in one sentence."},
                {"role": "user", "content": "What is a DataFrame?"},
            ],
            temperature=0.2,
            max_tokens=100,
        )
    print(result.text)    # the reply; "" if the server sent none
    print(result.model)   # the model the server reports, else config.model
    print(result.usage)   # Usage(prompt_tokens=…, completion_tokens=…, total_tokens=…, cost_usd=…)
    assert isinstance(result.raw, dict)   # the whole response body

asyncio.run(main())
```

- `messages` is any sequence of mappings, sent as they are: `content` may
  be `None` (a tool-call turn) or a list of parts.
- `response_format` is passed through, e.g. `{"type": "json_object"}`.
  [`extract`](extraction.md) sets it for you.
- `extra_body` adds fields to the request body, for server-specific
  options (`{"top_k": 40}`, `{"seed": 1}`). It can override any field,
  `model` and `messages` included.

## Rate limits

`rpm` and `tpm` are two independent token buckets, because providers
enforce both and exceeding either gets a 429. A bucket starts full and
refills continuously over a minute; a call waits until its bucket can
cover it.

- **Requests.** Every HTTP attempt takes one request from `rpm`. A call
  that is retried twice uses three.
- **Tokens.** Before sending, a call reserves its prompt's estimated size
  plus `max_tokens` (512 if unset). When the response arrives the
  reservation is corrected to the `total_tokens` the server reports. A
  call that fails without a completion, or is cancelled, gets its
  reservation back.
- **The estimate learns.** It starts at 4 characters a token, and each
  response's reported `prompt_tokens` moves it towards the real ratio for
  your model and your text (measured with Qwen2.5: English prose 5.4,
  Turkish 3.2, JSON 1.8). Only prompts of 400 characters or more count:
  in shorter ones the chat template's own tokens (29 for Qwen2.5)
  outweigh the text. So the reservations, and the waits they cause, get more
  accurate over the first few calls. Servers that don't report usage leave
  it at 4.
- A single request bigger than the whole `tpm` limit is sent without
  waiting (it could never fit) and logged as a warning.

Set the limits to what your provider grants you. For a local server they
only protect the server from overload: set them high and use
`max_concurrency` to match its parallelism.

## Retries and `Retry-After`

| Outcome | What happens |
|---|---|
| 429, 500, 502, 503, 504 | retried, up to `max_retries` times |
| timeout, connection error | retried, the same way |
| any other 4xx or 5xx | fails at once: retrying a 400 can't help |
| 200 that isn't a chat completion (not JSON, no `choices`, …) | fails at once |

Between attempts the client waits `backoff_base_seconds × 2ⁿ` plus up to
10% jitter: 1 s, 2 s, 4 s by default. When a retryable response carries a
`Retry-After` header, in seconds or as an HTTP date, that is the minimum
wait. If it asks for longer than `max_retry_after_seconds`, the call fails
immediately rather than block for, say, an hour.

Every failure — retries exhausted, a non-retryable status, a malformed
response, a `Retry-After` over the cap — raises `LLMError`, with the last
underlying error as its `__cause__`.

```python
import asyncio
from lattice import ClientConfig, LLMClient, LLMError

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        try:
            result = await client.acomplete([{"role": "user", "content": "hi"}])
        except LLMError as exc:
            print(f"the endpoint failed: {exc} (caused by {exc.__cause__!r})")
            raise
    print(result.text)

asyncio.run(main())
```

## Embeddings: `aembed`

`aembed` sends a list of texts to `POST /v1/embeddings` in one request
and returns one vector per text, in the same order:

```python
import asyncio
from lattice import ClientConfig, LLMClient

async def main():
    config = ClientConfig(
        base_url="http://localhost:8080",
        model="local",
        embedding_model="nomic-embed-text",   # if the embedding model differs
        embedding_price_per_1k=0.00002,   # text-embedding-3-small: $0.02 per million
    )
    async with LLMClient(config) as client:
        result = await client.aembed(["a cat on a mat", "rocket engines"])
    print(len(result.vectors), len(result.vectors[0]))
    print(result.usage)        # prompt_tokens and total_tokens; no completion
    assert len(result.vectors) == 2

asyncio.run(main())
```

- `model=` overrides `embedding_model` for one call; `dimensions=` asks
  models that support it (OpenAI's `text-embedding-3-*`) for shorter
  vectors; `extra_body=` adds request fields.
- Rate limits, retries, `Retry-After`, metrics, cancellation and the
  event-loop rules are those of `acomplete`.
- A response that isn't one numeric vector per text raises `LLMError`;
  an empty list returns at once, without a request.
- Servers limit how many texts one request may carry (often 2,048 for
  OpenAI, less for local servers). For a column of any size, use
  [`semantic_embed`](similarity-joins.md#computing-embeddings-semantic_embed),
  which batches.

## Cost and usage: `MetricsCollector`

Each `ChatResult.usage` has the call's tokens, and `cost_usd` when
`price_per_1k` is set. To add them up over a run, attach a collector:

```python
import asyncio
from lattice import ClientConfig, LLMClient, MetricsCollector

async def main():
    collector = MetricsCollector()
    config = ClientConfig(base_url="http://localhost:8080", model="local", price_per_1k=(0.00015, 0.0006))
    async with LLMClient(config, metrics=collector) as client:
        for question in ["What is Polars?", "What is HNSW?"]:
            await client.acomplete([{"role": "user", "content": question}])
    totals = collector.metrics          # a snapshot; safe to read at any time
    print(totals)
    print(f"{totals.total_tokens} tokens, ${totals.total_cost_usd:.4f}")
    assert totals.num_calls == 2 and totals.num_failed_calls == 0

asyncio.run(main())
```

- Embedding calls count too, with their tokens as prompt tokens and
  their cost from `embedding_price_per_1k`.
- A failed call (anything that raised `LLMError`) counts in `num_calls`
  and `num_failed_calls`, and adds no tokens.
- `total_cost_usd` only covers priced calls. `cost_complete` is `False`
  as soon as one call had no price, so check it before trusting the total.
- One collector can be attached to several clients, and a client can be
  used over many runs: make a collector per unit you want to count (a run,
  a day, a table build).

## Lifecycle: `async with`, `aclose()`, event loops

The client opens its connections on first use. `aclose()` — or leaving
`async with` — closes them; the client stays usable, and its next call
opens new ones. Rate-limit budgets and the attached collector carry over.

That lets one client serve several event loops one after another:

```python
import asyncio
from lattice import ClientConfig, LLMClient

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))

async def ask(question):
    async with client:   # closes the connections before this loop ends
        return (await client.acomplete([{"role": "user", "content": question}])).text

print(asyncio.run(ask("first")))
print(asyncio.run(ask("second")))   # same client, new loop, new connections
```

The sync [`semantic_extract`](dataframes.md) does this for you: each call
runs its own loop and closes the connections when it ends.

- If a loop ends without `aclose()`, the next loop still works, but the
  old connections can't be closed any more: lattice logs a warning.
- Two event loops running at the same time (say, in two threads) can't
  share a client: that raises `RuntimeError`. Make one client per loop.
- Cancelling a call (`task.cancel()`, a timeout around it) is safe: its
  token reservation is returned and it doesn't count as a failed call.
