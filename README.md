# lattice

Thin, dependency-minimal semantic dataframe operations over
[Polars](https://pola.rs). No platform, no planner, no
BYO-keys-to-someone-else's-product: a library you call from your own
pipeline, against any OpenAI-compatible `/v1/chat/completions` endpoint,
local (llama.cpp, vLLM, Ollama) or hosted.

<!-- docs-test: skip -->
```bash
pip install lattice-polars
```

It installs as `lattice-polars` (`lattice` was taken on PyPI) and imports
as `lattice`. Python 3.11 or newer; five dependencies: `polars`,
`pydantic`, `httpx`, `numpy`, `usearch`.

## What it does

**Ask a model structured questions about every row**, and get a validated
struct column back:

```python
import polars as pl
from pydantic import BaseModel
from lattice import ClientConfig, FailureMode, LLMClient, semantic_extract

class Sentiment(BaseModel):
    label: str        # positive, negative or mixed
    confidence: float

reviews = pl.DataFrame({"review": ["Great product", "Broke after a day", None]})

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local"))
scored = semantic_extract(
    reviews,
    text_column="review",
    output_column="sentiment",
    client=client,
    schema=Sentiment,
    prompt_template="Classify the sentiment of this review: {text}",
    failure_mode=FailureMode.NONE,   # rows the model can't answer become nulls
)
print(scored.unnest("sentiment"))
```

**Join two tables by embedding similarity**, exactly or with an HNSW index,
on vectors from your endpoint (`semantic_embed`) or your own:

```python
import polars as pl
from lattice import sim_join

queries = pl.DataFrame({"q": ["cats"], "embedding": [[0.9, 0.1, 0.0]]})
docs = pl.DataFrame({"doc": ["kitten care", "rocket engines"],
                     "embedding": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]})

matches = sim_join(queries, docs, left_embedding_col="embedding",
                   right_embedding_col="embedding", k=1)
assert matches["right_doc"].to_list() == ["kitten care"]
```

**Version the results** as Parquet snapshots, with rollback:

```python
import polars as pl
from lattice import list_snapshots, read_latest, rollback, write_snapshot

first = write_snapshot(pl.DataFrame({"score": [1]}), table="scores", root="data")
write_snapshot(pl.DataFrame({"score": [2]}), table="scores", root="data")
rollback("scores", root="data", to_snapshot=first.name)   # undo a bad run
assert read_latest("scores", root="data")["score"].to_list() == [1]
assert len(list_snapshots("scores", root="data")) == 2      # nothing deleted
```

And underneath: an async client for chat completions and embeddings,
with request and token rate limits, retries that honour `Retry-After`,
concurrency limits, cost tracking, and logging.

## Documentation

| | |
|---|---|
| [Getting started](https://muratcanozdemir.github.io/lattice/getting-started/) | install, an endpoint, a first call and extraction |
| [The client](https://muratcanozdemir.github.io/lattice/guides/client/) | rate limits, retries, cost, reusing a client |
| [Structured extraction](https://muratcanozdemir.github.io/lattice/guides/extraction/) | `extract`, validation retries, `FailureMode` |
| [DataFrames](https://muratcanozdemir.github.io/lattice/guides/dataframes/) | `semantic_extract`: templates, nested schemas, nulls, repeated texts, concurrency |
| [Similarity joins](https://muratcanozdemir.github.io/lattice/guides/similarity-joins/) | `semantic_embed`, then `sim_join`: output, exact vs approximate, tuning recall |
| [Snapshots](https://muratcanozdemir.github.io/lattice/guides/snapshots/) | versioned tables and rollback |
| [Logging](https://muratcanozdemir.github.io/lattice/guides/logging/) | what is logged, at which level |
| [API reference](https://muratcanozdemir.github.io/lattice/reference/) | every public function and class |
| [Examples](https://muratcanozdemir.github.io/lattice/examples/) | complete scripts to copy |
| [Development](https://muratcanozdemir.github.io/lattice/development/) | tests, contributing, releases |

Every Python example in this README, the docs and `examples/` is run by
the test suite, so they stay in step with the code.

## Releases

Each release is on [PyPI](https://pypi.org/project/lattice-polars/) and
[GitHub](https://github.com/muratcanozdemir/lattice/releases), with an
SBOM, SLSA build provenance and `SHA256SUMS`. See
[Development](https://muratcanozdemir.github.io/lattice/development/#releases)
for how to verify a download.

## What this is not

No dataframe planner, no MCP auto-generation, no managed table storage.
Parquet + Polars is the storage layer. If you need cost-aware reordering
of cheap filters ahead of expensive LLM calls, write your pipeline in
that order — there's no optimizer doing it for you, and there isn't
meant to be one.
