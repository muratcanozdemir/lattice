import numpy as np
import polars as pl
import pytest

from lattice import sim_join


def test_sim_join_finds_exact_match_as_top_result():
    left = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0, 0.0]]})
    right = pl.DataFrame(
        {
            "id": [10, 11, 12],
            "embedding": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]],
        }
    )
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=2,
    )
    assert result.height == 2
    # exact match (id 10) should be first, similarity ~1.0
    assert result["right_id"].to_list()[0] == 10
    assert result["similarity"].to_list()[0] == pytest.approx(1.0)
    # orthogonal vector (id 11) should not appear in top-2 ahead of the 0.7/0.7 vector
    assert result["right_id"].to_list()[1] == 12


def test_sim_join_respects_k():
    left = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame(
        {"id": [10, 11, 12], "embedding": [[1.0, 0.0], [0.9, 0.1], [0.1, 0.9]]}
    )
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
    )
    assert result.height == 1
    assert result["right_id"].to_list() == [10]


def test_sim_join_caps_k_at_right_height():
    left = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"id": [10], "embedding": [[1.0, 0.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=5,
    )
    assert result.height == 1  # only one right row exists, can't return 5


def test_sim_join_handles_zero_vector_without_raising():
    left = pl.DataFrame({"id": [1], "embedding": [[0.0, 0.0]]})
    right = pl.DataFrame({"id": [10], "embedding": [[1.0, 0.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
    )
    assert result["similarity"].to_list() == [0.0]


def test_sim_join_prefixes_columns_to_avoid_collision():
    left = pl.DataFrame({"id": [1], "label": ["L"], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"id": [10], "label": ["R"], "embedding": [[1.0, 0.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
    )
    assert set(result.columns) == {
        "left_id",
        "left_label",
        "left_embedding",
        "right_id",
        "right_label",
        "right_embedding",
        "similarity",
    }
    assert result["left_id"].to_list() == [1]
    assert result["right_id"].to_list() == [10]


def test_sim_join_rejects_invalid_k():
    left = pl.DataFrame({"embedding": [[1.0]]})
    right = pl.DataFrame({"embedding": [[1.0]]})
    with pytest.raises(ValueError, match="k must be"):
        sim_join(
            left,
            right,
            left_embedding_col="embedding",
            right_embedding_col="embedding",
            k=0,
        )


def test_sim_join_rejects_non_positive_chunk_size():
    left = pl.DataFrame({"embedding": [[1.0, 0.0], [0.0, 1.0]]})
    right = pl.DataFrame({"embedding": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]})
    for bad_chunk_size in (0, -1):
        with pytest.raises(ValueError, match="chunk_size"):
            sim_join(
                left,
                right,
                left_embedding_col="embedding",
                right_embedding_col="embedding",
                k=2,
                chunk_size=bad_chunk_size,
            )


def test_sim_join_rejects_dimension_mismatch():
    left = pl.DataFrame({"embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"embedding": [[1.0, 0.0, 0.0]]})
    with pytest.raises(ValueError, match="dimension mismatch"):
        sim_join(
            left,
            right,
            left_embedding_col="embedding",
            right_embedding_col="embedding",
            k=1,
        )


def test_sim_join_empty_input_returns_empty_frame():
    left = pl.DataFrame({"embedding": []}, schema={"embedding": pl.List(pl.Float64)})
    right = pl.DataFrame({"embedding": [[1.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
    )
    assert result.height == 0


def test_sim_join_chunked_matches_unchunked_with_tiny_chunk_size():
    """chunk_size smaller than n_right forces multiple merge rounds -
    confirms the running best-k survives across chunk boundaries."""
    rng = np.random.default_rng(42)
    n_right = 23
    left = pl.DataFrame({"id": [0], "embedding": [rng.normal(size=8).tolist()]})
    right = pl.DataFrame(
        {
            "id": list(range(n_right)),
            "embedding": [rng.normal(size=8).tolist() for _ in range(n_right)],
        }
    )
    full = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=5,
        chunk_size=1000,
    )
    tiny_chunks = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=5,
        chunk_size=3,  # forces 8 merge rounds for 23 right rows
    )
    assert full["right_id"].to_list() == tiny_chunks["right_id"].to_list()
    assert full["similarity"].to_list() == pytest.approx(
        tiny_chunks["similarity"].to_list()
    )


def test_sim_join_chunk_boundary_does_not_lose_the_best_match():
    """Regression guard: put the true best match in the very first chunk,
    confirm it survives being merged-and-reselected across later chunks
    rather than getting evicted by a partial top-k bug."""
    rng = np.random.default_rng(7)
    left = pl.DataFrame({"id": [0], "embedding": [[1.0, 0.0]]})
    # first row is the exact match; everything after is deliberately worse
    right_vecs = [[1.0, 0.0]] + [
        (rng.normal(size=2) * 0.01).tolist() for _ in range(50)
    ]
    right = pl.DataFrame({"id": list(range(51)), "embedding": right_vecs})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
        chunk_size=4,
    )
    assert result["right_id"].to_list() == [0]
    assert result["similarity"].to_list()[0] == pytest.approx(1.0)


def test_sim_join_rejects_unknown_method():
    left = pl.DataFrame({"embedding": [[1.0]]})
    right = pl.DataFrame({"embedding": [[1.0]]})
    with pytest.raises(ValueError, match="method must be"):
        sim_join(
            left,
            right,
            left_embedding_col="embedding",
            right_embedding_col="embedding",
            k=1,
            method="magic",  # type: ignore[arg-type]
        )


def test_sim_join_approximate_finds_exact_match_as_top_result():
    left = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0, 0.0]]})
    right = pl.DataFrame(
        {
            "id": [10, 11, 12],
            "embedding": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]],
        }
    )
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=2,
        method="approximate",
    )
    assert result.height == 2
    assert result["right_id"].to_list()[0] == 10
    assert result["similarity"].to_list()[0] == pytest.approx(1.0, abs=1e-5)


def test_sim_join_approximate_agrees_with_exact_on_well_separated_clusters():
    """HNSW recall isn't guaranteed in general, so the data is built to
    leave no near-ties: 5 clusters along orthogonal axes, each with one
    "anchor" point exactly on its axis and 39 noisy members around it.
    Each query is its cluster's axis plus tiny noise, so its true nearest
    neighbour is the anchor by a wide cosine margin and the approximate
    path has to find exactly that point every time."""
    rng = np.random.default_rng(123)
    n_clusters = 5
    per_cluster = 40
    dim = 16
    centres = np.eye(dim)[:n_clusters]

    right_vecs = np.concatenate(
        [
            np.vstack([c, c + rng.normal(scale=0.3, size=(per_cluster - 1, dim))])
            for c in centres
        ]
    )
    # shuffle so anchor ids aren't simply 0, 40, 80, ...
    perm = rng.permutation(len(right_vecs))
    right_vecs = right_vecs[perm]
    anchor_ids = [
        int(np.flatnonzero(perm == i * per_cluster)[0]) for i in range(n_clusters)
    ]

    left_vecs = centres + rng.normal(scale=0.01, size=centres.shape)

    left = pl.DataFrame(
        {"id": list(range(n_clusters)), "embedding": left_vecs.tolist()}
    )
    right = pl.DataFrame(
        {"id": list(range(len(right_vecs))), "embedding": right_vecs.tolist()}
    )

    exact = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
    )
    approx = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
        method="approximate",
    )
    assert exact.sort("left_id")["right_id"].to_list() == anchor_ids
    assert approx.sort("left_id")["right_id"].to_list() == anchor_ids


def test_sim_join_rejects_negative_threads():
    df = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0]]})
    with pytest.raises(ValueError, match="threads"):
        sim_join(
            df,
            df,
            left_embedding_col="embedding",
            right_embedding_col="embedding",
            k=1,
            method="approximate",
            threads=-1,
        )


def test_sim_join_approximate_caps_k_at_right_height():
    left = pl.DataFrame({"id": [1], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"id": [10], "embedding": [[1.0, 0.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=5,
        method="approximate",
    )
    assert result.height == 1


def test_sim_join_approximate_handles_multiple_left_rows():
    """Exercises the BatchMatches code path (n_left > 1), not just the
    single-query Matches path."""
    left = pl.DataFrame({"id": [1, 2], "embedding": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})
    right = pl.DataFrame(
        {"id": [10, 11], "embedding": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}
    )
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        k=1,
        method="approximate",
    )
    assert result.height == 2
    by_left = dict(
        zip(result["left_id"].to_list(), result["right_id"].to_list(), strict=True)
    )
    assert by_left == {1: 10, 2: 11}


# --- edge cases ---------------------------------------------------------


def _frame(embeddings, **extra) -> pl.DataFrame:
    return pl.DataFrame(
        {"id": list(range(len(embeddings))), "embedding": embeddings, **extra}
    )


def _join(left, right, **kwargs) -> pl.DataFrame:
    kwargs.setdefault("k", 1)
    return sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="embedding",
        **kwargs,
    )


METHODS = pytest.mark.parametrize("method", ["exact", "approximate"])


@METHODS
@pytest.mark.parametrize(
    ("bad_right", "match"),
    [
        ([[1.0, 0.0], None], "null"),
        ([[1.0, 0.0], [1.0]], "equal length"),
        ([[1.0, 0.0], [1.0, 0.0, 0.0]], "equal length"),
        ([[1.0, 0.0], [float("nan"), 0.0]], "NaN"),
        ([[1.0, 0.0], [float("inf"), 0.0]], "NaN, inf"),
        ([[1.0, 0.0], [float("-inf"), 0.0]], "NaN, inf"),
        ([[1.0, 0.0], [None, 0.0]], "NaN, inf or null"),
    ],
    ids=["null-row", "short-row", "long-row", "nan", "inf", "-inf", "null-element"],
)
def test_bad_right_embeddings_raise_a_clear_value_error(method, bad_right, match):
    with pytest.raises(ValueError, match=match) as info:
        _join(_frame([[1.0, 0.0]]), _frame(bad_right), method=method)
    assert "right embedding column 'embedding'" in str(info.value)


@METHODS
def test_bad_left_embeddings_name_the_left_side(method):
    with pytest.raises(ValueError, match="left embedding column 'embedding'"):
        _join(_frame([[float("nan"), 1.0]]), _frame([[1.0, 0.0]]), method=method)


def test_scalar_embedding_column_is_rejected():
    left = pl.DataFrame({"embedding": [1.0, 2.0]})
    with pytest.raises(ValueError, match="equal length"):
        _join(left, _frame([[1.0, 0.0]]))


def test_missing_embedding_column_raises():
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        sim_join(
            _frame([[1.0]]),
            _frame([[1.0]]),
            left_embedding_col="nope",
            right_embedding_col="embedding",
            k=1,
        )


@pytest.mark.parametrize(
    ("kwargs", "clash"),
    [
        (dict(left_prefix="", right_prefix=""), "embedding"),
        (dict(left_prefix="x_", right_prefix="x_"), "x_id"),
        (dict(similarity_col="left_id"), "left_id"),
        (dict(similarity_col="right_embedding"), "right_embedding"),
    ],
)
def test_output_column_clashes_raise_instead_of_overwriting(kwargs, clash):
    with pytest.raises(ValueError, match="clash") as info:
        _join(_frame([[1.0, 0.0]]), _frame([[1.0, 0.0]]), **kwargs)
    assert clash in str(info.value)


def test_clash_check_runs_even_on_empty_input():
    empty = _frame([]).cast({"embedding": pl.List(pl.Float64)})
    with pytest.raises(ValueError, match="clash"):
        _join(empty, empty, left_prefix="", right_prefix="")


def test_empty_prefix_is_fine_when_names_differ():
    left = pl.DataFrame({"q": ["a"], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"doc": ["b"], "vec": [[1.0, 0.0]]})
    result = sim_join(
        left,
        right,
        left_embedding_col="embedding",
        right_embedding_col="vec",
        k=1,
        left_prefix="",
        right_prefix="",
    )
    assert result.columns == ["q", "embedding", "doc", "vec", "similarity"]


def test_output_columns_are_left_then_right_then_similarity():
    left = pl.DataFrame({"b": [1], "a": [2], "embedding": [[1.0, 0.0]]})
    right = pl.DataFrame({"z": [1], "embedding": [[1.0, 0.0]], "y": [2]})
    result = _join(left, right, similarity_col="score")
    assert result.columns == [
        "left_b",
        "left_a",
        "left_embedding",
        "right_z",
        "right_embedding",
        "right_y",
        "score",
    ]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 64, 4096])
def test_ties_go_to_the_lowest_right_index_whatever_the_chunk_size(chunk_size):
    # rows 0..19 score 0.6 against the second query, rows 20..29 score 0.8
    right = _frame([[1.0, 0.0]] * 20 + [[0.0, 1.0]] * 10)
    left = _frame([[1.0, 0.0], [0.6, 0.8]])
    result = _join(left, right, k=4, chunk_size=chunk_size)
    assert result["right_id"].to_list() == [0, 1, 2, 3, 20, 21, 22, 23]


@pytest.mark.parametrize("chunk_size", [1, 2, 5, 4096])
def test_ties_that_straddle_the_cut_off_keep_the_lowest_indices(chunk_size):
    # one clear winner (row 5), then five equal runners-up for two slots
    right = _frame([[0.0, 1.0]] * 5 + [[1.0, 0.0]])
    left = _frame([[1.0, 0.0]])
    result = _join(left, right, k=3, chunk_size=chunk_size)
    assert result["right_id"].to_list() == [5, 0, 1]


def test_exact_matches_a_brute_force_reference_on_random_tie_heavy_data():
    """Signed one-hot vectors: every similarity is exactly -1, 0 or 1 on
    any BLAS, so ties are real ties and the expected order is unambiguous."""
    rng = np.random.default_rng(1234)
    for _ in range(150):
        n_left, n_right = int(rng.integers(1, 6)), int(rng.integers(1, 30))
        dim, k = int(rng.integers(1, 5)), int(rng.integers(1, 8))

        def one_hot(n, dim=dim):
            v = np.zeros((n, dim))
            for row in range(n):
                if rng.random() < 0.9:
                    v[row, rng.integers(dim)] = rng.choice([-2.0, -1.0, 1.0, 3.0])
            return v

        left_emb, right_emb = one_hot(n_left), one_hot(n_right)
        sims = np.sign(left_emb) @ np.sign(right_emb).T
        expected_ids, expected_sims = [], []
        for i in range(n_left):
            order = sorted(range(n_right), key=lambda j: (-sims[i, j], j))[:k]
            expected_ids += order
            expected_sims += [sims[i, j] for j in order]
        for chunk_size in (1, int(rng.integers(2, 10)), 4096):
            result = _join(
                _frame(left_emb.tolist()),
                _frame(right_emb.tolist()),
                k=k,
                chunk_size=chunk_size,
            )
            assert result["right_id"].to_list() == expected_ids
            assert result["similarity"].to_list() == pytest.approx(expected_sims)
            assert result["left_id"].to_list() == [
                i for i in range(n_left) for _ in range(min(k, n_right))
            ]


@METHODS
def test_similarity_spans_minus_one_to_one(method):
    right = _frame([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    result = _join(_frame([[1.0, 0.0]]), right, k=3, method=method)
    assert result["right_id"].to_list() == [0, 2, 1]
    assert result["similarity"].to_list() == pytest.approx([1.0, 0.0, -1.0], abs=1e-6)


@METHODS
def test_similarity_ignores_vector_length(method):
    result = _join(_frame([[3.0, 4.0]]), _frame([[300.0, 400.0]]), method=method)
    assert result["similarity"].to_list() == pytest.approx([1.0], abs=1e-6)


def test_zero_vectors_on_both_sides_score_zero():
    result = _join(_frame([[0.0, 0.0]]), _frame([[0.0, 0.0], [1.0, 0.0]]), k=2)
    assert result["similarity"].to_list() == [0.0, 0.0]
    assert result["right_id"].to_list() == [0, 1]


def test_one_dimensional_embeddings():
    result = _join(_frame([[2.0]]), _frame([[-3.0], [1.0]]), k=2)
    assert result["right_id"].to_list() == [1, 0]
    assert result["similarity"].to_list() == pytest.approx([1.0, -1.0])


def test_integer_embeddings_are_accepted():
    result = _join(_frame([[1, 0]]), _frame([[0, 1], [2, 0]]), k=1)
    assert result["right_id"].to_list() == [1]


@METHODS
def test_fixed_width_array_columns_are_accepted(method):
    dtype = pl.Array(pl.Float32, 2)
    left = _frame([[1.0, 0.0]]).cast({"embedding": dtype})
    right = _frame([[0.0, 1.0], [1.0, 0.1]]).cast({"embedding": dtype})
    result = _join(left, right, method=method)
    assert result["right_id"].to_list() == [1]


def test_different_embedding_column_names_per_side():
    left = pl.DataFrame({"q": [[1.0, 0.0]]})
    right = pl.DataFrame({"d": [[0.0, 1.0], [1.0, 0.0]]})
    result = sim_join(left, right, left_embedding_col="q", right_embedding_col="d", k=1)
    assert result["right_d"].to_list() == [[1.0, 0.0]]


@pytest.mark.parametrize("chunk_size", [1, 2, 100])
def test_k_larger_than_right_returns_every_right_row_sorted(chunk_size):
    right = _frame([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    result = _join(_frame([[1.0, 0.0]]), right, k=50, chunk_size=chunk_size)
    assert result["right_id"].to_list() == [1, 2, 0]


def test_duplicate_left_rows_each_get_their_own_matches():
    result = _join(_frame([[1.0, 0.0], [1.0, 0.0]]), _frame([[1.0, 0.0]]))
    assert result["left_id"].to_list() == [0, 1]
    assert result["right_id"].to_list() == [0, 0]


def test_non_embedding_columns_with_nulls_and_nested_types_pass_through():
    left = _frame([[1.0, 0.0]], note=[None], tags=[["a", "b"]])
    right = _frame([[1.0, 0.0]], meta=[{"x": 1}])
    row = _join(left, right).row(0, named=True)
    assert row["left_note"] is None
    assert row["left_tags"] == ["a", "b"]
    assert row["right_meta"] == {"x": 1}


@METHODS
@pytest.mark.parametrize("side", ["left", "right"])
def test_empty_side_returns_empty_frame(method, side):
    empty = _frame([]).cast({"embedding": pl.List(pl.Float64)})
    full = _frame([[1.0, 0.0]])
    left, right = (empty, full) if side == "left" else (full, empty)
    assert _join(left, right, method=method).shape == (0, 0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (dict(k=0), "k must be"),
        (dict(k=-3), "k must be"),
        (dict(chunk_size=0), "chunk_size"),
        (dict(threads=-1), "threads"),
        (dict(method="exct"), "method"),
    ],
)
def test_bad_parameters_raise_even_on_empty_input(kwargs, match):
    empty = _frame([]).cast({"embedding": pl.List(pl.Float64)})
    with pytest.raises(ValueError, match=match):
        _join(empty, empty, **kwargs)


def test_dimension_mismatch_is_checked_for_approximate_too():
    with pytest.raises(ValueError, match="dimension mismatch"):
        _join(_frame([[1.0, 0.0]]), _frame([[1.0, 0.0, 0.0]]), method="approximate")


def test_approximate_with_default_threads_repeats_exactly():
    rng = np.random.default_rng(7)
    left = _frame(rng.normal(size=(20, 8)).tolist())
    right = _frame(rng.normal(size=(300, 8)).tolist())
    runs = [_join(left, right, k=5, method="approximate") for _ in range(3)]
    assert runs[0].equals(runs[1])
    assert runs[1].equals(runs[2])


def test_approximate_accepts_all_cores():
    result = _join(
        _frame([[1.0, 0.0]]),
        _frame([[0.0, 1.0], [1.0, 0.0]]),
        method="approximate",
        threads=0,
    )
    assert result["right_id"].to_list() == [1]


def test_approximate_zero_query_scores_zero():
    result = _join(_frame([[0.0, 0.0]]), _frame([[1.0, 0.0]]), method="approximate")
    assert result["similarity"].to_list() == pytest.approx([0.0])


def test_exact_and_approximate_have_the_same_output_schema():
    left, right = _frame([[1.0, 0.0]]), _frame([[1.0, 0.0], [0.0, 1.0]])
    assert (
        _join(left, right, k=2).schema
        == _join(left, right, k=2, method="approximate").schema
    )


@METHODS
def test_column_dtypes_survive_the_join(method):
    from datetime import date

    left = pl.DataFrame(
        {
            "day": [date(2025, 1, 2)],
            "cat": pl.Series(["x"], dtype=pl.Categorical),
            "small": pl.Series([7], dtype=pl.Int8),
            "embedding": pl.Series([[1.0, 0.0]], dtype=pl.Array(pl.Float32, 2)),
        }
    )
    right = pl.DataFrame(
        {
            "meta": [{"k": 1}, {"k": 2}],
            "flag": pl.Series([None, True], dtype=pl.Boolean),
            "embedding": [[0.0, 1.0], [1.0, 0.0]],
        }
    )
    result = _join(left, right, k=2, method=method)
    assert dict(result.schema) == {
        "left_day": pl.Date,
        "left_cat": pl.Categorical,
        "left_small": pl.Int8,
        "left_embedding": pl.Array(pl.Float32, 2),
        "right_meta": pl.Struct({"k": pl.Int64}),
        "right_flag": pl.Boolean,
        "right_embedding": pl.List(pl.Float64),
        "similarity": pl.Float64,
    }
    assert result["right_flag"].to_list() == [True, None]


def test_join_of_wide_frames_keeps_every_value_in_place():
    rng = np.random.default_rng(3)
    left = _frame(rng.normal(size=(30, 4)).tolist(), label=[f"l{i}" for i in range(30)])
    right = _frame(
        rng.normal(size=(50, 4)).tolist(),
        **{f"c{j}": list(range(j, j + 50)) for j in range(10)},
    )
    result = _join(left, right, k=3, chunk_size=7)
    assert result.height == 90
    # every output row's right columns belong to the same right row
    for row in result.iter_rows(named=True):
        rid = row["right_id"]
        assert [row[f"right_c{j}"] for j in range(10)] == [rid + j for j in range(10)]
        assert row["left_label"] == f"l{row['left_id']}"


# --- HNSW tuning ----------------------------------------------------------


def _recall(k=10, **tuning) -> float:
    """Recall of method="approximate" against method="exact" on random data
    big enough for HNSW settings to matter."""
    rng = np.random.default_rng(0)
    left = _frame(rng.normal(size=(100, 32)).tolist())
    right = _frame(rng.normal(size=(3000, 32)).tolist())
    exact = _join(left, right, k=k)
    approx = _join(left, right, k=k, method="approximate", **tuning)
    hits = 0
    for i in range(left.height):
        truth = set(exact.filter(pl.col("left_id") == i)["right_id"])
        found = set(approx.filter(pl.col("left_id") == i)["right_id"])
        hits += len(truth & found)
    return hits / (left.height * k)


def test_small_hnsw_settings_lose_neighbours_and_large_ones_recover_them():
    starved = _recall(connectivity=2, expansion_add=2, expansion_search=1)
    default = _recall()
    generous = _recall(connectivity=16, expansion_add=128, expansion_search=256)
    assert starved < 0.5
    assert default > 0.95
    assert generous >= default


@pytest.mark.parametrize("name", ["connectivity", "expansion_add", "expansion_search"])
def test_hnsw_settings_are_rejected_for_exact(name):
    with pytest.raises(ValueError, match=f"{name} only applies"):
        _join(_frame([[1.0, 0.0]]), _frame([[1.0, 0.0]]), **{name: 8})


@pytest.mark.parametrize("name", ["connectivity", "expansion_add", "expansion_search"])
@pytest.mark.parametrize("value", [0, -4])
def test_hnsw_settings_must_be_positive(name, value):
    with pytest.raises(ValueError, match=f"{name} must be >= 1"):
        _join(
            _frame([[1.0, 0.0]]),
            _frame([[1.0, 0.0]]),
            method="approximate",
            **{name: value},
        )


def test_tuned_approximate_join_is_repeatable():
    rng = np.random.default_rng(5)
    left = _frame(rng.normal(size=(10, 8)).tolist())
    right = _frame(rng.normal(size=(400, 8)).tolist())
    tuning = dict(connectivity=8, expansion_add=32, expansion_search=16)
    first = _join(left, right, k=4, method="approximate", **tuning)
    second = _join(left, right, k=4, method="approximate", **tuning)
    assert first.equals(second)
