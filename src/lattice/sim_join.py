"""sim_join: cosine-similarity k-NN over two embedded columns.

Two methods, chosen explicitly by the caller - no silent magic:

  method="exact" (default): same brute-force cosine top-k as before, but
    now chunked over the right side so memory is O(n_left * chunk_size)
    instead of O(n_left * n_right). Still O(n_left * n_right) compute -
    chunking fixes the memory cliff, not the asymptotic cost. Results
    are exact and deterministic.

  method="approximate": HNSW via usearch. Genuinely sub-quadratic at
    query time once the index is built. Not exact - HNSW trades a small
    recall loss, tunable with connectivity/expansion_add/expansion_search,
    for speed; results may omit a true top-k neighbor
    occasionally, especially at low `expansion_search`. The index is
    built single-threaded by default: usearch's multi-threaded insert
    produces a different graph on every run, and on small or clustered
    data that graph sometimes strands a query far from its true
    neighbour, so results would change between identical calls.
    `threads=1` makes the approximate path repeatable; `threads=0` (all
    cores) builds faster on large tables at the cost of that.

Picked usearch over faiss-cpu: usearch ships prebuilt CPU wheels with no
MKL/OpenBLAS dependency (faiss-cpu typically pulls one in), is
benchmarked faster than FAISS on CPU-only hardware, and - notably for a
Go-heavy stack - has native Go bindings, so an index built here could in
principle be reused from Go tooling later without round-tripping through
Python. That's a real consideration, not just a numbers thing, but
flagging it as a "nice to have noticed," not a designed-for integration
point - nothing here builds towards that, it's just available if wanted.

usearch's metric='cos' returns *distance*, not similarity: similarity =
1 - distance. Verified empirically against an installed usearch 2.25.3,
not assumed from memory - see the distance-semantics check before this
was written. Zero-vector queries return distance 1.0 (similarity 0.0)
without raising, matching the exact path's zero-vector handling.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np
import numpy.typing as npt
import polars as pl

_DEFAULT_CHUNK_SIZE = 4096

FloatArray = npt.NDArray[np.float64]


def _validate_inputs(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_embedding_col: str,
    right_embedding_col: str,
    k: int,
    chunk_size: int,
) -> tuple[FloatArray, FloatArray] | None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if left.height == 0 or right.height == 0:
        return None
    left_emb = _embedding_matrix(left, left_embedding_col, side="left")
    right_emb = _embedding_matrix(right, right_embedding_col, side="right")
    if (
        left_emb.ndim != 2
        or right_emb.ndim != 2
        or left_emb.shape[1] != right_emb.shape[1]
    ):
        raise ValueError(
            f"embedding dimension mismatch: left {left_emb.shape} vs right {right_emb.shape}"
        )
    return left_emb, right_emb


def _embedding_matrix(df: pl.DataFrame, col: str, *, side: str) -> FloatArray:
    """The embedding column as a 2-D float array, or a ValueError that says
    what is wrong with it: nulls, rows of different lengths, NaN or inf.
    Non-finite values would otherwise turn into NaN similarities that sort
    unpredictably instead of failing."""
    column = df.get_column(col)
    if column.null_count():
        raise ValueError(
            f"{side} embedding column {col!r} has {column.null_count()} null row(s)"
        )
    try:
        emb: FloatArray = np.asarray(column.to_list(), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{side} embedding column {col!r} must hold numeric vectors of "
            f"equal length: {exc}"
        ) from exc
    if emb.ndim != 2:
        raise ValueError(
            f"{side} embedding column {col!r} must hold numeric vectors of "
            f"equal length, got an array of shape {emb.shape}"
        )
    if not np.isfinite(emb).all():
        raise ValueError(
            f"{side} embedding column {col!r} contains NaN, inf or null elements"
        )
    return emb


def _check_output_columns(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    similarity_col: str,
    left_prefix: str,
    right_prefix: str,
) -> None:
    """Every output column name must be distinct: a clash would silently
    overwrite one value with another in the joined row."""
    names = (
        [f"{left_prefix}{c}" for c in left.columns]
        + [f"{right_prefix}{c}" for c in right.columns]
        + [similarity_col]
    )
    clashes = sorted(name for name, count in Counter(names).items() if count > 1)
    if clashes:
        raise ValueError(
            f"output column name clash {clashes}: choose left_prefix, "
            f"right_prefix and similarity_col so every name is distinct"
        )


def _unit(vectors: FloatArray) -> FloatArray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result: FloatArray = np.divide(
        vectors, norms, out=np.zeros_like(vectors), where=norms != 0
    )
    return result


def _assemble(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    top_idx_per_row: list[npt.NDArray[np.int64]],
    top_sim_per_row: list[FloatArray],
    similarity_col: str,
    left_prefix: str,
    right_prefix: str,
) -> pl.DataFrame:
    """One output row per (left row, matched right row), built by gathering
    rows of each side by index - no per-row Python objects, and every
    column keeps its dtype."""
    counts = np.fromiter((len(idx) for idx in top_idx_per_row), dtype=np.int64)
    left_rows = np.repeat(np.arange(len(top_idx_per_row), dtype=np.int64), counts)
    right_rows = np.concatenate(top_idx_per_row).astype(np.int64, copy=False)
    sims = np.concatenate(top_sim_per_row).astype(np.float64, copy=False)
    return pl.concat(
        [
            left[left_rows].select(pl.all().name.prefix(left_prefix)),
            right[right_rows].select(pl.all().name.prefix(right_prefix)),
            pl.DataFrame({similarity_col: sims}),
        ],
        how="horizontal",
    )


def _sim_join_exact_chunked(
    left_emb: FloatArray,
    right_emb: FloatArray,
    *,
    k: int,
    chunk_size: int,
) -> tuple[list[npt.NDArray[np.int64]], list[FloatArray]]:
    """Exact cosine top-k, processing the right side in chunks so peak
    memory is O(n_left * chunk_size) rather than O(n_left * n_right).

    Running best-so-far per left row is carried across chunks: after each
    chunk, merge its candidates with the current best-k and re-select the
    top-k. Compute is still O(n_left * n_right) - this bounds memory, not
    asymptotic time.

    Equal similarities are broken by the lower right-row index, so the
    result does not depend on chunk_size. The running best is kept sorted
    by (similarity desc, index asc) and chunk indices only increase, so in
    `merged` equal values always appear in ascending index order: taking
    the leftmost ones at the cut-off value takes the lowest indices.
    "Equal" means bitwise: BLAS may round mathematically equal dot
    products differently depending on the chunk's shape, and such
    near-ties can still order differently between chunk sizes.
    """
    left_unit = _unit(left_emb)
    right_unit = _unit(right_emb)
    n_left = left_unit.shape[0]
    n_right = right_unit.shape[0]
    eff_k = min(k, n_right)

    best_sims = np.full((n_left, 0), -np.inf, dtype=np.float64)
    best_idx = np.full((n_left, 0), -1, dtype=np.int64)

    for start in range(0, n_right, chunk_size):
        end = min(start + chunk_size, n_right)
        chunk = right_unit[start:end]  # (chunk_n, dim)
        chunk_sims = left_unit @ chunk.T  # (n_left, chunk_n)
        chunk_idx = np.arange(start, end, dtype=np.int64)[None, :].repeat(
            n_left, axis=0
        )

        merged_sims = np.concatenate([best_sims, chunk_sims], axis=1)
        merged_idx = np.concatenate([best_idx, chunk_idx], axis=1)

        take = min(eff_k, merged_sims.shape[1])
        # The take-th largest value per row is the cut-off: keep everything
        # above it, then the leftmost entries equal to it until `take` are
        # kept. Linear per row, like argpartition, but deterministic on ties.
        cutoff = -np.partition(-merged_sims, take - 1, axis=1)[:, take - 1 : take]
        above = merged_sims > cutoff
        at = merged_sims == cutoff
        room = take - above.sum(axis=1, keepdims=True)
        keep = above | (at & (np.cumsum(at, axis=1) <= room))
        kept_sims = merged_sims[keep].reshape(n_left, take)
        kept_idx = merged_idx[keep].reshape(n_left, take)
        # lexsort: last key is primary - similarity desc, then index asc.
        order = np.lexsort((kept_idx, -kept_sims), axis=1)
        best_sims = np.take_along_axis(kept_sims, order, axis=1)
        best_idx = np.take_along_axis(kept_idx, order, axis=1)

    return [best_idx[i] for i in range(n_left)], [best_sims[i] for i in range(n_left)]


def _sim_join_approximate(
    left_emb: FloatArray,
    right_emb: FloatArray,
    *,
    k: int,
    threads: int,
    connectivity: int | None,
    expansion_add: int | None,
    expansion_search: int | None,
) -> tuple[list[npt.NDArray[np.int64]], list[FloatArray]]:
    from usearch.index import (
        BatchMatches,
        Index,
        Matches,
    )  # local: only needed for this path

    n_right = right_emb.shape[0]
    eff_k = min(k, n_right)
    dim = right_emb.shape[1]

    index: Index = Index(
        ndim=dim,
        metric="cos",
        connectivity=connectivity,
        expansion_add=expansion_add,
        expansion_search=expansion_search,
    )
    index.add(np.arange(n_right, dtype=np.int64), right_emb, threads=threads)

    matches = index.search(left_emb, eff_k)
    # usearch returns a single Matches for a single query vector and a
    # BatchMatches (indexable to per-query Matches) for a 2D batch -
    # narrow on the actual returned type rather than inferring it from
    # left_emb's shape, so this stays correct if usearch's own dispatch
    # rule ever differs from "ndim==1 means single query".
    matches_list: list[Matches]
    if isinstance(matches, BatchMatches):
        matches_list = [matches[i] for i in range(len(matches))]
    else:
        matches_list = [matches]

    top_idx_per_row = [np.asarray(m.keys, dtype=np.int64) for m in matches_list]
    top_sim_per_row = [
        1.0 - np.asarray(m.distances, dtype=np.float64) for m in matches_list
    ]
    return top_idx_per_row, top_sim_per_row


def sim_join(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    left_embedding_col: str,
    right_embedding_col: str,
    k: int,
    method: Literal["exact", "approximate"] = "exact",
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    threads: int = 1,
    connectivity: int | None = None,
    expansion_add: int | None = None,
    expansion_search: int | None = None,
    similarity_col: str = "similarity",
    left_prefix: str = "left_",
    right_prefix: str = "right_",
) -> pl.DataFrame:
    """For each row in `left`, find the top-k most similar rows in `right`
    by cosine similarity of their embedding columns (list[float] or
    array[float] columns of equal width).

    method="exact" (default) is deterministic and chunked for bounded
    memory; equal similarities are ordered by right-row position, whatever
    the chunk_size. method="approximate" uses an HNSW index (usearch) and trades
    a small, tunable recall loss for sub-quadratic query time - pick it
    deliberately for large `right` tables, not by default.

    `threads` sets how many threads build the approximate index (ignored
    by method="exact").

    `connectivity`, `expansion_add` and `expansion_search` tune the HNSW
    index of method="approximate" (None keeps usearch's defaults): links
    per node, candidates considered while building, and while searching.
    Raising them trades build/query time and memory for recall; small
    values lose neighbours quickly. They are rejected with method="exact",
    which has nothing to tune. The default 1 gives the same result on every
    call; 0 uses all cores and builds faster, but the index - and so
    which neighbours are found - can then differ from run to run.

    Output columns are every column of `left` prefixed with `left_prefix`,
    every column of `right` prefixed with `right_prefix`, plus
    `similarity_col`. One output row per (left row, matched right row)
    pair, ordered by left row then descending similarity.

    Zero vectors get similarity 0.0 against everything rather than
    raising or producing NaN, in both methods. Null embeddings, vectors of
    different lengths, NaN or inf, and output column name clashes raise
    ValueError.
    """
    if method not in ("exact", "approximate"):
        raise ValueError(f"method must be 'exact' or 'approximate', got {method!r}")
    if threads < 0:
        raise ValueError(f"threads must be >= 0, got {threads}")
    hnsw = {
        "connectivity": connectivity,
        "expansion_add": expansion_add,
        "expansion_search": expansion_search,
    }
    for name, value in hnsw.items():
        if value is None:
            continue
        if method == "exact":
            raise ValueError(f"{name} only applies to method='approximate'")
        if value < 1:
            raise ValueError(f"{name} must be >= 1, got {value}")
    _check_output_columns(
        left,
        right,
        similarity_col=similarity_col,
        left_prefix=left_prefix,
        right_prefix=right_prefix,
    )
    validated = _validate_inputs(
        left, right, left_embedding_col, right_embedding_col, k, chunk_size
    )
    if validated is None:
        return pl.DataFrame()
    left_emb, right_emb = validated

    if method == "exact":
        top_idx, top_sim = _sim_join_exact_chunked(
            left_emb, right_emb, k=k, chunk_size=chunk_size
        )
    else:
        top_idx, top_sim = _sim_join_approximate(
            left_emb,
            right_emb,
            k=k,
            threads=threads,
            connectivity=connectivity,
            expansion_add=expansion_add,
            expansion_search=expansion_search,
        )

    return _assemble(
        left,
        right,
        top_idx_per_row=top_idx,
        top_sim_per_row=top_sim,
        similarity_col=similarity_col,
        left_prefix=left_prefix,
        right_prefix=right_prefix,
    )
