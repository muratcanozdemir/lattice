# Logging

lattice logs with the standard library's `logging`, under the `lattice`
logger (`lattice.client`, `lattice.extract`, `lattice.polars_ext`). It
prints nothing unless your application configures logging.

```python
import logging

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logging.getLogger("lattice").setLevel(logging.INFO)   # or DEBUG for everything
```

## What is logged

| Level | Logger | Message |
|---|---|---|
| WARNING | `lattice.client` | each retry: `attempt 1 of 4 failed (HTTP 503): retrying in 1.0s`, with `as the server asked` when it followed `Retry-After` |
| WARNING | `lattice.client` | a request needing more tokens or requests than the whole per-minute limit, sent without throttling |
| WARNING | `lattice.client` | a client reused after its event loop ended without `aclose()`, whose old connections couldn't be closed |
| WARNING | `lattice.polars_ext` | a `semantic_extract` run stopping after a failed call, naming the first row with that text and how many distinct texts were never started; a `semantic_embed` run stopping after a failed request, with how many requests were never started |
| INFO | `lattice.extract` | `extract` returning `None` under `FailureMode.NONE` |
| INFO | `lattice.polars_ext` | each `semantic_extract` run: rows, distinct texts, extracted, null input, without a valid answer |
| INFO | `lattice.polars_ext` | each `semantic_embed` run: rows, distinct texts embedded, requests, null input |
| DEBUG | `lattice.client` | each wait for rate-limit capacity |
| DEBUG | `lattice.extract` | each answer that failed validation, with the first line of the error |

Errors that are raised to you (`LLMError`, `ExtractionError`, `ValueError`)
are not logged as well: handle or log them where you catch them.

## Typical settings

- **Production:** `WARNING` shows retries and stopped runs, which are the
  signs of a provider pushing back or a prompt that isn't working.
- **Batch jobs:** `INFO` adds one summary line per `semantic_extract`
  run, enough to spot a run where many rows came back empty.
- **Tuning rate limits or prompts:** `DEBUG` shows every rate-limit wait
  and every rejected answer.
