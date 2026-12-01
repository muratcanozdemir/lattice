"""A small batch pipeline: extract, snapshot, and roll back a bad run.

    LATTICE_BASE_URL=http://localhost:8080 python examples/nightly_pipeline.py ./data

Each run extracts fields from the day's reviews and writes the result as a
new snapshot of the `reviews` table under the given directory (default
./lattice-data). If a run turns out wrong, `rollback` points the table back
at an earlier snapshot without deleting anything. Logging is switched on,
so retries and the per-batch summary are visible.
"""

import logging
import os
import sys
from datetime import UTC, datetime, timedelta

import polars as pl
from pydantic import BaseModel

from lattice import (
    ClientConfig,
    FailureMode,
    LLMClient,
    list_snapshots,
    read_latest,
    rollback,
    semantic_extract,
    write_snapshot,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("lattice").setLevel(logging.INFO)


class Review(BaseModel):
    sentiment: str  # positive, negative or mixed
    mentions_delivery: bool


root = sys.argv[1] if len(sys.argv) > 1 else "lattice-data"
client = LLMClient(
    ClientConfig(
        base_url=os.environ.get("LATTICE_BASE_URL", "http://localhost:8080"),
        model=os.environ.get("LATTICE_MODEL", "local"),
        api_key=os.environ.get("LATTICE_API_KEY"),
    )
)


def run(reviews: pl.DataFrame, day: datetime) -> None:
    enriched = semantic_extract(
        reviews,
        text_column="text",
        output_column="review",
        client=client,  # one client for every run: it reconnects each time
        schema=Review,
        prompt_template="Sentiment (positive/negative/mixed) and whether delivery is mentioned: {text}",
        failure_mode=FailureMode.NONE,
    )
    path = write_snapshot(enriched, table="reviews", root=root, timestamp=day)
    print(f"wrote {path}")


today = datetime.now(UTC).replace(microsecond=0)
run(
    pl.DataFrame(
        {
            "text": [
                "Arrived a day late but works great.",
                "Stopped working after a week.",
            ]
        }
    ),
    today - timedelta(days=1),
)
run(pl.DataFrame({"text": ["Perfect, fast delivery!"]}), today)

history = list_snapshots("reviews", root=root)
print("snapshots:", history)
print(read_latest("reviews", root=root).unnest("review"))

# Suppose today's run was bad: point the table back at yesterday's snapshot.
rollback("reviews", root=root, to_snapshot=history[-2])
print("after rollback:", read_latest("reviews", root=root).height, "rows")
