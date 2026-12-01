# lattice

Thin, dependency-minimal semantic dataframe operations over
[Polars](https://pola.rs): ask an LLM structured questions about the rows
of a DataFrame, join tables by embedding similarity, and keep versioned
snapshots of the results. No platform, no planner, no hosted service: a
library you call from your own pipeline, against any OpenAI-compatible
`/v1/chat/completions` endpoint, local (llama.cpp, vLLM, Ollama) or hosted.

| | |
|---|---|
| **LLM client** | async, with request and token rate limits, retries that honour `Retry-After`, concurrency limits, cost tracking |
| **Structured extraction** | a Pydantic model in, a validated instance out, or a failure you chose how to handle |
| **Over DataFrames** | the same, for every row of a column, as a new (nested) struct column; repeated texts are asked once |
| **Embeddings** | a column of vectors from your endpoint's `/v1/embeddings`, batched |
| **Similarity joins** | top-k cosine matches between two tables' embeddings, exact or approximate (HNSW) |
| **Snapshots** | timestamped Parquet versions of a table, with rollback |

## Five-minute tour

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Sentiment(BaseModel):
    label: str        # positive, negative or mixed
    confidence: float

reviews = pl.DataFrame({"review": ["Great product", "Broke after a day"]})

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))
scored = semantic_extract(
    reviews,
    text_column="review",
    output_column="sentiment",
    client=client,
    schema=Sentiment,
    prompt_template="Classify the sentiment of this review: {text}",
    failure_mode=FailureMode.RAISE,
)
print(scored.unnest("sentiment"))
assert scored.columns == ["review", "sentiment"]
```

## Where to go next

| I want to… | Read |
|---|---|
| install it and make a first call | [Getting started](getting-started.md) |
| configure the client: limits, retries, cost, lifecycle | [The client](guides/client.md) |
| get validated objects out of a model | [Structured extraction](guides/extraction.md) |
| run extraction over a DataFrame | [DataFrames](guides/dataframes.md) |
| embed a column, match rows of two tables | [Similarity joins](guides/similarity-joins.md) |
| version a table and roll it back | [Snapshots](guides/snapshots.md) |
| see what lattice is doing | [Logging](guides/logging.md) |
| look up a function's parameters | [API reference](reference.md) |
| copy a complete script | [Examples](examples.md) |
| run the tests, contribute, release | [Development](development.md) |

## What this is not

No dataframe planner, no MCP auto-generation, no managed table storage.
Parquet + Polars is the storage layer. If you need cost-aware reordering
of cheap filters ahead of expensive LLM calls, write your pipeline in
that order — there's no optimizer doing it for you, and there isn't
meant to be one.
