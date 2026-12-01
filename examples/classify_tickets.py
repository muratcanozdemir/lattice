"""Classify support tickets with an LLM, as a new struct column.

    LATTICE_BASE_URL=http://localhost:8080 python examples/classify_tickets.py

Runs `semantic_extract` over a DataFrame of tickets, keeps going when the
model can't produce a valid answer for a row (FailureMode.NONE: that row's
fields are null), and reports how many rows came back empty and what the
run cost.
"""

import os

import polars as pl
from pydantic import BaseModel

from lattice import (
    ClientConfig,
    FailureMode,
    LLMClient,
    MetricsCollector,
    semantic_extract,
)


class Ticket(BaseModel):
    category: str  # e.g. billing, bug, feature request
    urgent: bool
    summary: str


def client_from_env(metrics: MetricsCollector) -> LLMClient:
    config = ClientConfig(
        base_url=os.environ.get("LATTICE_BASE_URL", "http://localhost:8080"),
        model=os.environ.get("LATTICE_MODEL", "local"),
        api_key=os.environ.get("LATTICE_API_KEY"),
        max_concurrency=4,
        # USD per 1K tokens (prompt, completion): gpt-4o-mini's $0.15 / $0.60
        # per million. Use your provider's; drop it for a local model.
        price_per_1k=(0.00015, 0.0006),
    )
    return LLMClient(config, metrics=metrics)


tickets = pl.DataFrame(
    {
        "id": [101, 102, 103, 104],
        "body": [
            "I was charged twice for my March invoice, please refund one.",
            "The export button does nothing in Firefox since yesterday's update.",
            "Could you add dark mode to the dashboard?",
            None,  # an empty ticket: gets a null result, no call is made
        ],
    }
)

metrics = MetricsCollector()
classified = semantic_extract(
    tickets,
    text_column="body",
    output_column="ticket",
    client=client_from_env(metrics),
    schema=Ticket,
    prompt_template=(
        "Classify this support ticket. category is one of: billing, bug, "
        "feature request, other. urgent is true if the customer is blocked "
        "or losing money.\n\nTicket: {text}"
    ),
    failure_mode=FailureMode.NONE,
)

result = classified.unnest("ticket")
print(result.select("id", "category", "urgent", "summary"))

without_answer = result.filter(
    pl.col("body").is_not_null() & pl.col("category").is_null()
)
print(f"{without_answer.height} ticket(s) without a valid answer")
print(metrics.metrics)
