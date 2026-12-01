# Similarity joins: `sim_join`

For each row of `left`, `sim_join` finds the `k` rows of `right` whose
embeddings are most similar by cosine similarity, and returns one row per
match. Use it to match queries to documents, link records across two
catalogues, or find near-duplicates. It works on embeddings: compute
them with [`semantic_embed`](#computing-embeddings-semantic_embed), or
bring your own.

```python
import polars as pl
from lattice import sim_join

queries = pl.DataFrame({"q": ["cats"], "embedding": [[0.9, 0.1, 0.0]]})
documents = pl.DataFrame({
    "doc": ["kitten care", "rocket engines", "dog training"],
    "embedding": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0]],
})

matches = sim_join(
    queries, documents,
    left_embedding_col="embedding", right_embedding_col="embedding",
    k=2,
)
print(matches.select("left_q", "right_doc", "similarity"))
assert matches["right_doc"].to_list() == ["kitten care", "dog training"]
```

## Computing embeddings: `semantic_embed`

`semantic_embed` adds a column of vectors computed by your endpoint's
`/v1/embeddings`, ready for `sim_join`:

```python
import polars as pl
from lattice import ClientConfig, LLMClient, semantic_embed, sim_join

client = LLMClient(ClientConfig(base_url="http://localhost:8080", model="local",
                                embedding_model="nomic-embed-text"))
products = pl.DataFrame({"sku": ["A-1", "A-2"],
                         "title": ["wireless optical mouse", "usb c charging cable"]})
searches = pl.DataFrame({"query": ["mouse for my laptop", None]})

products = semantic_embed(products, text_column="title", output_column="embedding", client=client)
searches = semantic_embed(searches, text_column="query", output_column="embedding", client=client)
searches = searches.drop_nulls("embedding")   # sim_join refuses null vectors

matches = sim_join(searches, products, left_embedding_col="embedding",
                   right_embedding_col="embedding", k=1)
print(matches.select("left_query", "right_sku", "similarity"))
assert products.schema["embedding"] == pl.List(pl.Float64)
```

- Null texts get a null vector without a call; other values are embedded
  as `str(value)`.
- Each distinct text is embedded once, in requests of up to `batch_size`
  texts (default 64), `max_concurrency` requests at a time.
- `model=` and `dimensions=` are passed to
  [`aembed`](client.md#embeddings-aembed).
- As with `semantic_extract`, the first failed request stops new ones
  from starting, and its `LLMError` is raised. `semantic_embed_async` is
  the version to await inside a running event loop.

Embed both sides with the same model: vectors from different models
aren't comparable.

## Output

- Every column of `left`, prefixed `left_`, then every column of `right`,
  prefixed `right_`, then `similarity` (cosine, from -1 to 1).
- One row per (left row, match), ordered by left row, then by descending
  similarity. Equal similarities are ordered by `right` row.
- Fewer than `k` rows per left row if `right` has fewer than `k` rows.
- Columns keep their dtypes, nested ones (lists, structs, arrays) included.
- Change the names with `left_prefix`, `right_prefix` and `similarity_col`.
  If two output columns would end up with the same name, `sim_join` raises
  `ValueError` instead of letting one overwrite the other.
- An empty `left` or `right` gives an empty DataFrame, with no columns.

## Embeddings

The embedding columns hold one vector per row, as `List` or fixed-width
`Array` of numbers, all the same length on both sides. Vectors needn't be
normalised: only direction counts. A zero vector has similarity 0 with
everything.

`ValueError` is raised, naming the column, for a null row, vectors of
different lengths, NaN or infinite values, or a dimension mismatch
between `left` and `right`.

## Exact or approximate

| | `method="exact"` (default) | `method="approximate"` |
|---|---|---|
| finds | the true top `k` | almost always the true top `k` |
| compute | every pair: `len(left) × len(right)` | an HNSW index of `right`, then a fast search per left row |
| memory | `len(left) × chunk_size` similarities at a time | the index |
| repeatable | always | with the default `threads=1` |
| use for | up to millions of pairs; whenever exactness matters | large `right` tables, where comparing every pair is too slow |

**Exact** compares `right` in chunks of `chunk_size` rows (default 4096)
to keep memory bounded; a smaller chunk uses less memory, not less time.

**Approximate** builds an HNSW graph of `right` with
[usearch](https://github.com/unum-cloud/usearch). The graph is built on
one thread by default, so the same call returns the same matches;
`threads=0` builds on all cores, faster for big tables, but the graph —
and occasionally which neighbours are found — then varies between runs.

## Tuning approximate recall

Three optional parameters tune the index (`None` keeps usearch's
defaults); they are rejected with `method="exact"`:

| Parameter | Controls | Higher means |
|---|---|---|
| `connectivity` | links per node in the graph | better recall, more memory, slower build |
| `expansion_add` | candidates considered while building | a better graph, slower build |
| `expansion_search` | candidates considered per query | better recall, slower queries |

Measured recall@10 on 3,000 random 32-dimensional vectors (100 queries):

| connectivity / expansion_add / expansion_search | recall@10 |
|---|---|
| 2 / 2 / 1 | 0.03 |
| defaults | 0.99 |
| 16 / 128 / 256 | 0.998 |

Real embeddings cluster more than random vectors and usually do better.
To choose settings, compare against `method="exact"` on a sample:

```python
import numpy as np
import polars as pl
from lattice import sim_join

rng = np.random.default_rng(0)
left = pl.DataFrame({"id": range(50), "embedding": rng.normal(size=(50, 32)).tolist()})
right = pl.DataFrame({"id": range(2000), "embedding": rng.normal(size=(2000, 32)).tolist()})

def ids(method, **tuning):
    out = sim_join(left, right, left_embedding_col="embedding", right_embedding_col="embedding",
                   k=10, method=method, **tuning)
    return set(zip(out["left_id"], out["right_id"]))

truth = ids("exact")
for tuning in [{}, {"expansion_search": 128}]:
    recall = len(ids("approximate", **tuning) & truth) / len(truth)
    print(tuning or "defaults", f"recall@10 = {recall:.3f}")
```
