"""Live tests: lattice against a real model server.

Skipped unless LATTICE_LIVE_BASE_URL is set. scripts/live/llm.sh starts a
suitable server (llama.cpp in router mode, CPU only):

    scripts/live/llm.sh start
    LATTICE_LIVE_BASE_URL=http://127.0.0.1:8080 uv run pytest tests/live -m live --no-cov

LATTICE_LIVE_MODEL and LATTICE_LIVE_EMBEDDING_MODEL name the models
(defaults: those in scripts/live/models.ini). The models are small, so the
assertions check what any working model must get right - valid
structure, obvious answers - not exact wording.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import polars as pl
import pytest
from pydantic import BaseModel, Field

from lattice import (
    ClientConfig,
    FailureMode,
    LLMClient,
    MetricsCollector,
    extract,
    semantic_embed,
    semantic_extract,
    sim_join,
)

BASE_URL = os.environ.get("LATTICE_LIVE_BASE_URL", "")
MODEL = os.environ.get("LATTICE_LIVE_MODEL", "qwen2.5-1.5b-instruct")
EMBEDDING_MODEL = os.environ.get(
    "LATTICE_LIVE_EMBEDDING_MODEL", "nomic-embed-text-v1.5"
)
ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not BASE_URL, reason="set LATTICE_LIVE_BASE_URL to run live tests"
    ),
    pytest.mark.usefixtures("warm_models"),
]


@pytest.fixture(scope="module")
def warm_models() -> None:
    """Load both models before the first test, so no test pays for it: the
    router loads a model on its first request."""

    async def warm() -> None:
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=600) as http:
            chat = await http.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1,
                },
            )
            chat.raise_for_status()
            embed = await http.post(
                "/v1/embeddings", json={"model": EMBEDDING_MODEL, "input": ["hi"]}
            )
            embed.raise_for_status()

    asyncio.run(warm())


def live_config(**overrides: object) -> ClientConfig:
    settings: dict[str, object] = {
        "base_url": BASE_URL,
        "model": MODEL,
        "embedding_model": EMBEDDING_MODEL,
        "rpm": 6_000,
        "tpm": 10_000_000,
        "max_concurrency": 4,
        # CPU inference, and a router that loads a model on its first request
        "timeout_seconds": 300,
        "max_retries": 1,
    }
    settings.update(overrides)
    return ClientConfig(**settings)  # type: ignore[arg-type]


class Sentiment(BaseModel):
    label: Literal["positive", "negative", "mixed"]
    confidence: float = Field(ge=0, le=1)


class LineItem(BaseModel):
    product: str
    quantity: int


class Order(BaseModel):
    customer: str
    urgent: bool
    items: list[LineItem]


# --- the client ---------------------------------------------------------


async def test_a_completion_comes_back_with_usage():
    async with LLMClient(live_config()) as client:
        result = await client.acomplete(
            [{"role": "user", "content": "Name one primary colour."}],
            max_tokens=10,
        )
    # what the client guarantees; what a 1.5B model says is its own business
    assert result.text.strip()
    assert result.model == MODEL
    assert result.usage.prompt_tokens > 0
    assert result.usage.completion_tokens > 0
    assert result.usage.total_tokens == (
        result.usage.prompt_tokens + result.usage.completion_tokens
    )


async def test_concurrent_calls_all_complete_within_the_concurrency_limit():
    async with LLMClient(live_config(max_concurrency=4)) as client:
        results = await asyncio.gather(
            *(
                client.acomplete(
                    [
                        {
                            "role": "user",
                            "content": f"What is {n} plus {n}? Answer with the number only.",
                        }
                    ],
                    max_tokens=8,
                )
                for n in range(1, 9)
            )
        )
    answers = [r.text for r in results]
    assert (
        sum(str(2 * n) in a for n, a in zip(range(1, 9), answers, strict=True)) >= 6
    ), answers


async def test_the_token_estimate_learns_the_tokenizer_and_ignores_short_prompts():
    async with LLMClient(live_config()) as client:
        for _ in range(5):
            await client.acomplete(
                [{"role": "user", "content": "Say hi."}], max_tokens=1
            )
        assert client._chars_per_token == 4.0  # template-dominated: no lesson
        json_text = (
            '{"id": 1234, "items": [{"sku": "A-1", "qty": 3}, {"sku": "B-22", "qty": 10}], "ok": true} '
            * 12
        )
        for _ in range(8):
            await client.acomplete(
                [{"role": "user", "content": json_text}], max_tokens=1
            )
        # JSON tokenizes at about 2 characters a token, not 4
        assert 1.3 < client._chars_per_token < 2.6, client._chars_per_token


# --- structured extraction ----------------------------------------------


async def test_extract_returns_a_valid_instance_for_an_obvious_case():
    async with LLMClient(live_config()) as client:
        result = await extract(
            client,
            prompt="Classify the sentiment of this review: Arrived broken, and support never replied. Awful.",
            schema=Sentiment,
            failure_mode=FailureMode.RAISE,
        )
    assert isinstance(result, Sentiment)
    assert result.label == "negative"


async def test_extract_fills_a_nested_schema():
    async with LLMClient(live_config()) as client:
        order = await extract(
            client,
            system_prompt="You extract orders from emails.",
            prompt=(
                "Email from Ana Silva: Please send 3 toner cartridges and 2 boxes of "
                "paper. We need them urgently, by tomorrow."
            ),
            schema=Order,
            failure_mode=FailureMode.RAISE,
        )
    assert order is not None
    assert "ana" in order.customer.lower()
    assert order.urgent is True
    quantities = {item.quantity for item in order.items}
    assert {2, 3} <= quantities, order


def test_semantic_extract_over_a_frame_asks_once_per_distinct_text():
    reviews = [
        "Absolutely love it, works perfectly.",
        "Broke after one day. Waste of money.",
        "Absolutely love it, works perfectly.",
        None,
        "Broke after one day. Waste of money.",
        "Absolutely love it, works perfectly.",
    ]
    metrics = MetricsCollector()
    client = LLMClient(live_config(), metrics=metrics)
    out = semantic_extract(
        pl.DataFrame({"review": reviews}),
        text_column="review",
        output_column="s",
        client=client,
        schema=Sentiment,
        prompt_template="Classify the sentiment of this review: {text}",
        failure_mode=FailureMode.RAISE,
    ).unnest("s")
    assert metrics.metrics.num_calls == 2  # two distinct texts
    assert out["label"].to_list() == [
        "positive",
        "negative",
        "positive",
        None,
        "negative",
        "positive",
    ]


def test_semantic_extract_nested_schema_explodes_into_line_items():
    client = LLMClient(live_config())
    emails = pl.DataFrame(
        {
            "body": [
                "Hi, Ana here. 3 toner cartridges please, no rush.",
                "Ben from Acme: we urgently need 5 USB cables and 1 keyboard today!",
            ]
        }
    )
    orders = semantic_extract(
        emails,
        text_column="body",
        output_column="order",
        client=client,
        schema=Order,
        prompt_template="Extract the order from this email: {text}",
        failure_mode=FailureMode.RAISE,
    )
    assert orders.schema["order"] == pl.Struct(
        {
            "customer": pl.String,
            "urgent": pl.Boolean,
            "items": pl.List(pl.Struct({"product": pl.String, "quantity": pl.Int64})),
        }
    )
    items = orders.unnest("order").explode("items").unnest("items")
    assert (
        items.filter(pl.col("customer").str.contains("(?i)ben"))["quantity"].sum() == 6
    )
    assert orders.unnest("order")["urgent"].to_list() == [False, True]


def test_one_client_serves_several_sync_calls_against_a_real_server():
    client = LLMClient(live_config())
    df = pl.DataFrame({"review": ["Great value, very happy."]})
    for _ in range(3):
        out = semantic_extract(
            df,
            text_column="review",
            output_column="s",
            client=client,
            schema=Sentiment,
            prompt_template="Classify the sentiment of this review: {text}",
            failure_mode=FailureMode.RAISE,
        )
        assert out["s"].struct.field("label").to_list() == ["positive"]


# --- embeddings and similarity joins ------------------------------------


async def test_embeddings_put_related_texts_closer_than_unrelated_ones():
    async with LLMClient(live_config()) as client:
        result = await client.aembed(
            [
                "search_query: kitten",
                "search_document: a small young cat",
                "search_document: rocket engine thrust",
            ]
        )
    vectors = np.array(result.vectors)
    assert vectors.shape == (3, 768)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2] + 0.05
    assert result.usage.prompt_tokens > 0


def test_semantic_embed_then_sim_join_matches_queries_to_documents():
    client = LLMClient(live_config())
    docs = pl.DataFrame(
        {
            "doc": [
                "How to care for a new kitten",
                "Rocket engine thrust explained",
                "Baking sourdough bread at home",
                "Training a puppy to sit",
            ]
        }
    ).with_columns(("search_document: " + pl.col("doc")).alias("text"))
    queries = pl.DataFrame(
        {"q": ["my cat is very young", "spaceflight propulsion", "bread recipe", None]}
    ).with_columns(("search_query: " + pl.col("q")).alias("text"))

    docs = semantic_embed(
        docs, text_column="text", output_column="e", client=client, batch_size=2
    )
    queries = semantic_embed(
        queries, text_column="text", output_column="e", client=client
    )
    assert queries["e"].null_count() == 1

    exact = sim_join(
        queries.drop_nulls("e"),
        docs,
        left_embedding_col="e",
        right_embedding_col="e",
        k=1,
    )
    assert exact["right_doc"].to_list() == [
        "How to care for a new kitten",
        "Rocket engine thrust explained",
        "Baking sourdough bread at home",
    ]
    approx = sim_join(
        queries.drop_nulls("e"),
        docs,
        left_embedding_col="e",
        right_embedding_col="e",
        k=1,
        method="approximate",
    )
    assert approx["right_doc"].to_list() == exact["right_doc"].to_list()


# --- the examples, against the real server ------------------------------


@pytest.mark.parametrize(
    "script", sorted((ROOT / "examples").glob("*.py")), ids=lambda p: p.name
)
def test_example_runs_against_the_real_server(script, tmp_path):
    env = {
        **os.environ,
        "LATTICE_BASE_URL": BASE_URL,
        "LATTICE_MODEL": MODEL,
        "LATTICE_EMBEDDING_MODEL": EMBEDDING_MODEL,
    }
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "data")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    print(done.stdout)
