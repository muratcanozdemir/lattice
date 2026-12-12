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

The output column is a Polars struct with a field per schema field, and
nested types map to nested Polars types:

| Pydantic field | Polars dtype |
|---|---|
| `str`, `int`, `float`, `bool` | `String`, `Int64`, `Float64`, `Boolean` |
| `list[T]` | `List(T)`, lists of lists included |
| a nested `BaseModel` | `Struct` of its fields |
| `list[SomeModel]` | `List(Struct)` |
| `Literal["a", "b"]`, a `str` `Enum` | `String` (the value) |
| `Literal[1, 2]`, an `int` `Enum` | `Int64` |
| `Literal[True, False]` | `Boolean` |
| `Annotated[T, ...]` (e.g. with `Field(ge=0)`) | as `T` |
| <code>T &#124; None</code> of any of these | the same, nullable |

```python
from typing import Literal
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class LineItem(BaseModel):
    product: str
    quantity: int

class Order(BaseModel):
    customer: str
    priority: Literal["low", "normal", "urgent"]
    items: list[LineItem]
    notes: list[str] | None

emails = pl.DataFrame({"body": ["Hi, Ana here: 3 toner cartridges and 1 box of paper, urgently please."]})
client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))
orders = semantic_extract(emails, text_column="body", output_column="order", client=client,
                          schema=Order, prompt_template="Extract the order from this email: {text}",
                          failure_mode=FailureMode.RAISE)

print(orders.schema["order"])
# one row per line item, with the order's customer alongside
items = (orders.unnest("order")
               .explode("items")
               .unnest("items")
               .select("customer", "product", "quantity"))
print(items)
assert items.columns == ["customer", "product", "quantity"]
```

Unions of several types (`int | str`), dicts, tuples, a `Literal` or
`Enum` whose values have different types, and a model that contains
itself have no Polars column type: they raise `NotImplementedError`
before any call is made. Restructure the schema, or call
[`extract`](extraction.md) yourself and build the column with Polars.

## Nulls and failures

| Row | Result |
|---|---|
| text is null | a struct of nulls, without calling the model |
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

## Repeated texts are asked once

Rows whose prompt comes out the same — the same text, or values that
format to the same text — share one call, and every one of them gets its
answer. A column of support tickets, log lines or product reviews with
many repeats costs only its distinct texts. The
[per-run log line](logging.md) says how many there were.

## Concurrency and stopping early

Distinct prompts are worked through by `max_concurrency` workers (from
the client's config), so at most that many are in progress, and memory
doesn't grow with the size of the frame. Results keep the rows' order
whatever order the answers arrive in. The client's rate limits apply
across all of them.

When a call fails (`ExtractionError` under `RAISE`, or `LLMError`), no
new one is started; calls already in flight finish, then the first error
is raised. The texts after it are never sent, so a run that is going to
fail stops spending on calls whose results would be thrown away. A
warning names the first row with the failing text and says how many
distinct texts were not started.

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
