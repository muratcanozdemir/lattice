"""Find the same products across two catalogues by embedding similarity.

    LATTICE_BASE_URL=http://localhost:8080 LATTICE_EMBEDDING_MODEL=nomic-embed-text \
        python examples/match_products.py

Both catalogues' titles are embedded with `semantic_embed` (one request per
batch of distinct titles), then `sim_join` finds each of our products'
closest match in theirs. Pairs above a similarity threshold are likely the
same product; the rest need a look.
"""

import os

import polars as pl

from lattice import ClientConfig, LLMClient, semantic_embed, sim_join

client = LLMClient(
    ClientConfig(
        base_url=os.environ.get("LATTICE_BASE_URL", "http://localhost:8080"),
        model=os.environ.get("LATTICE_MODEL", "local"),
        embedding_model=os.environ.get("LATTICE_EMBEDDING_MODEL", ""),
        api_key=os.environ.get("LATTICE_API_KEY"),
    )
)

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

# One client for both: each call runs its own event loop and reconnects.
ours = semantic_embed(
    ours, text_column="title", output_column="embedding", client=client
)
theirs = semantic_embed(
    theirs, text_column="title", output_column="embedding", client=client
)

# Exact: every pair compared, deterministic. Fine up to millions of pairs;
# for a large `theirs`, method="approximate" builds an HNSW index instead.
matches = sim_join(
    ours,
    theirs,
    left_embedding_col="embedding",
    right_embedding_col="embedding",
    k=1,
).select("left_sku", "left_title", "right_code", "right_title", "similarity")
print(matches)

threshold = 0.8
likely = matches.filter(pl.col("similarity") >= threshold)
print(
    f"{likely.height} of {matches.height} likely the same product (similarity >= {threshold})"
)
print(
    "to review:", matches.filter(pl.col("similarity") < threshold)["left_sku"].to_list()
)
