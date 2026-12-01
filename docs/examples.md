# Examples

Complete scripts in
[`examples/`](https://github.com/muratcanozdemir/lattice/tree/main/examples).
Each runs against any OpenAI-compatible endpoint set by environment
variables, and the test suite runs all of them against a mocked endpoint,
so they keep working as the library changes.

| Variable | Default | |
|---|---|---|
| `LATTICE_BASE_URL` | `http://localhost:8080` | the endpoint, e.g. a local `llama-server` |
| `LATTICE_MODEL` | `local` | the model name |
| `LATTICE_API_KEY` | unset | for a hosted provider |
| `LATTICE_EMBEDDING_MODEL` | unset: `LATTICE_MODEL` | the embedding model, for `match_products.py` |

| Script | Shows |
|---|---|
| [`classify_tickets.py`](https://github.com/muratcanozdemir/lattice/blob/main/examples/classify_tickets.py) | `semantic_extract` over a DataFrame with `FailureMode.NONE`, null rows, finding rows without an answer, cost tracking with `MetricsCollector` |
| [`extract_invoice.py`](https://github.com/muratcanozdemir/lattice/blob/main/examples/extract_invoice.py) | `extract` with `FailureMode.RAISE` in an async program, handling `ExtractionError` and `LLMError` separately |
| [`match_products.py`](https://github.com/muratcanozdemir/lattice/blob/main/examples/match_products.py) | `semantic_embed` on two catalogues, then `sim_join` to match their products, with a similarity threshold |
| [`nightly_pipeline.py`](https://github.com/muratcanozdemir/lattice/blob/main/examples/nightly_pipeline.py) | a batch job: one client over several runs, snapshots of each run, rollback, logging |

Run one from a checkout:

<!-- docs-test: skip -->
```bash
uv sync
LATTICE_BASE_URL=http://localhost:8080 uv run python examples/classify_tickets.py
```
