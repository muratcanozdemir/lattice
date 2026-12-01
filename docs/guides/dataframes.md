# DataFrames: `semantic_extract`

`semantic_extract` runs [`extract`](extraction.md) for every row of a text
column and adds the answers as one struct column, a field per schema field.

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Sentiment(BaseModel):
    label: str
    confidence: float

reviews = pl.DataFrame({"id": [1, 2, 3], "review": ["Great product", "Broke after a day", None]})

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
print(scored)                        # id, review, sentiment: struct{label, confidence}
print(scored.unnest("sentiment"))    # id, review, label, confidence
assert scored.schema["sentiment"] == pl.Struct({"label": pl.String, "confidence": pl.Float64})
```

All other columns are kept as they are; an existing column named
`output_column` is replaced.

## Prompt templates

`prompt_template` is a `str.format` template with exactly one field,
`{text}`, which each row's value fills in. It may appear more than once.

- Write literal braces as `{{` and `}}`, e.g. to show the model an example
  answer: `'Reply like {{"label": "positive"}}. Review: {text}'`.
- A template without `{text}`, with another field (`{other}`, `{0}`) or
  with an unbalanced brace raises `ValueError` before any call is made.
- Non-string values are formatted with `str()`; braces inside the text
  itself are sent as they are.
- `system_prompt` and `max_validation_retries` are passed to every row's
  `extract`.

## Schemas

The output is a Polars struct, so schemas are flat:

| Pydantic field | Polars dtype |
|---|---|
| `str` | `String` |
| `int` | `Int64` |
| `float` | `Float64` |
| `bool` | `Boolean` |
| `T \| None` of any of those | the same, nullable |

Lists, dicts, nested models, `Literal` and unions of several types raise
`NotImplementedError`. Flatten the schema, or call [`extract`](extraction.md)
yourself and build the column with Polars.

## Nulls and failures

| Row | Result |
|---|---|
| text is null | null, without calling the model |
| valid answer | the struct |
| no valid answer, `FailureMode.NONE` | a struct of nulls |
| no valid answer, `FailureMode.RAISE` | the run stops with `ExtractionError` |
| endpoint failed (`LLMError`) | the run stops with `LLMError`, in either mode |

Under `FailureMode.NONE`, find the rows without an answer by comparing
with the input:

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Topic(BaseModel):
    topic: str

docs = pl.DataFrame({"text": ["Polars is a DataFrame library.", None]})
client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))
out = semantic_extract(docs, text_column="text", output_column="t", client=client,
                       schema=Topic, prompt_template="Main topic of: {text}",
                       failure_mode=FailureMode.NONE).unnest("t")

missing = out.filter(pl.col("text").is_not_null() & pl.col("topic").is_null())
print(f"{missing.height} row(s) without a valid answer")
```

The [per-batch log line](logging.md) gives the same counts.

## Concurrency and stopping early

Rows are worked through by `max_concurrency` workers (from the client's
config), so at most that many rows are in progress, and memory doesn't grow
with the size of the frame. Results keep the rows' order whatever order
the answers arrive in. The client's rate limits apply across all of them.

When a row fails (`ExtractionError` under `RAISE`, or `LLMError`), no new
row is started; rows already in flight finish, then the first error is
raised. The rows after it are never sent, so a run that is going to fail
stops spending on calls whose results would be thrown away. A warning
says how many rows were not started.

## Sync or async

`semantic_extract` runs its own event loop with `asyncio.run`. Inside a
loop that is already running — Jupyter, an async web handler, your own
async pipeline — that raises `RuntimeError`; await `semantic_extract_async`,
which takes the same arguments:

```python
import asyncio
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract_async

class Topic(BaseModel):
    topic: str

async def main():
    async with LLMClient(ClientConfig(base_url="http://localhost:8080", model="local")) as client:
        return await semantic_extract_async(
            pl.DataFrame({"text": ["Polars is a DataFrame library."]}),
            text_column="text",
            output_column="t",
            client=client,
            schema=Topic,
            prompt_template="Main topic of: {text}",
            failure_mode=FailureMode.RAISE,
        )

print(asyncio.run(main()))
```

One client can be passed to any number of `semantic_extract` calls: each
closes the client's connections when its loop ends, and the client
reconnects on the next call. See [the client's lifecycle](client.md#lifecycle-async-with-aclose-event-loops).

## In a lazy pipeline

`semantic_extract` is a DataFrame function, not a Polars expression: an
expression's callback can't await, and running a loop per row would lose
the concurrency. In a `LazyFrame` pipeline, `.collect()` up to this step,
call it, then continue lazily with `.lazy()`. Put cheap filters before it,
so fewer rows reach the model.
