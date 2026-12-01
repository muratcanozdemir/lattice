"""Find near-duplicate products across two catalogues with `sim_join`.

    python examples/match_products.py

No LLM needed: `sim_join` works on embeddings you already have. In real
use they come from your embedding model; to keep this runnable anywhere,
`embed` below is a stand-in that hashes words into a vector, so texts
sharing words come out similar.
"""

import hashlib

import numpy as np
import polars as pl

from lattice import sim_join

DIM = 64


def embed(text: str) -> list[float]:
    """Bag-of-words stand-in for an embedding model."""
    vector = np.zeros(DIM)
    for word in text.lower().split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1.0
    return vector.tolist()


ours = pl.DataFrame(
    {
        "sku": ["A-1", "A-2", "A-3"],
        "title": [
            "wireless optical mouse black",
            "usb c charging cable 2m",
            "mechanical keyboard brown switches",
        ],
    }
)
theirs = pl.DataFrame(
    {
        "code": ["X-9", "X-7", "X-4", "X-2"],
        "title": [
            "black wireless mouse optical",
            "keyboard mechanical with brown switches",
            "hdmi cable 3m",
            "usb c cable charging 2m braided",
        ],
    }
)
ours = ours.with_columns(
    pl.col("title")
    .map_elements(embed, return_dtype=pl.List(pl.Float64))
    .alias("embedding")
)
theirs = theirs.with_columns(
    pl.col("title")
    .map_elements(embed, return_dtype=pl.List(pl.Float64))
    .alias("embedding")
)

# Exact: every pair compared, deterministic. Fine up to millions of pairs.
matches = sim_join(
    ours,
    theirs,
    left_embedding_col="embedding",
    right_embedding_col="embedding",
    k=1,
)
print(
    matches.select("left_sku", "left_title", "right_code", "right_title", "similarity")
)
assert matches["right_code"].to_list() == ["X-9", "X-2", "X-7"]

# Approximate (HNSW): for a large right-hand table. Tuning trades speed for recall.
approx = sim_join(
    ours,
    theirs,
    left_embedding_col="embedding",
    right_embedding_col="embedding",
    k=1,
    method="approximate",
    expansion_search=64,
)
likely_duplicates = approx.filter(pl.col("similarity") > 0.7)
print(f"{likely_duplicates.height} likely duplicate(s) above 0.7")
