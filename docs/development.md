# Development

## Setup and checks

<!-- docs-test: skip -->
```bash
uv sync --group dev
uv run ruff check src tests examples
uv run black --check src tests examples
uv run mypy --strict src/lattice
uv run mypy --check-untyped-defs tests
uv run pytest --cov-fail-under=99
```

CI runs all of these on Python 3.11 to 3.14, builds these docs with
`mkdocs build --strict` (so a broken link or anchor fails), and checks
that `pyproject.toml`, `uv.lock` and the release-please manifest agree on
the version. It also builds the release files exactly as a release does,
with `scripts/build-release.sh`: the wheel and sdist, `twine check
--strict`, and the SBOM with the fields its attestation needs. Only the
attestations themselves are left to the release.

## Tests

No test needs a model or network access beyond localhost. Most mock the
endpoint with [respx](https://lundberg.github.io/respx/); the
`tests/test_event_loops.py` tests use a real HTTP server on localhost,
because respx replaces the connection pool they exercise.

| File | Covers |
|---|---|
| `tests/test_client.py` | configuration, rate limits, retries, `Retry-After`, cancellation, response parsing |
| `tests/test_event_loops.py` | one client across event loops, against a real server |
| `tests/test_extract.py` | parsing, validation retries, `FailureMode` |
| `tests/test_polars_ext.py` | `semantic_extract`: templates, schemas, nulls, concurrency, stopping early |
| `tests/test_sim_join.py` | exact and approximate joins, validation, ties, HNSW recall |
| `tests/test_snapshot.py` | snapshots, manifests, rollback, crash safety |
| `tests/test_metrics.py` | `MetricsCollector` |
| `tests/test_logging.py` | what is logged, at which level |
| `tests/test_docs.py` | every Python example in `README.md` and `docs/` |
| `tests/test_examples.py` | every script in `examples/` |
| `tests/test_embeddings.py` | `aembed` and `semantic_embed` |
| `tests/live/test_live.py` | all of it against a real model server (see below) |

Warnings are errors (`filterwarnings = error`), so a resource leak or a
deprecation fails the test that causes it.

## Live tests against a real model

`tests/live` runs lattice against real models: completions, structured
and nested extraction, deduplication, concurrency, client reuse across
event loops, the learned token estimate, embeddings with `semantic_embed`
and `sim_join`, and every script in `examples/`. They are skipped unless
`LATTICE_LIVE_BASE_URL` is set, so CI and the usual `pytest` run don't
need a model.

`scripts/live/llm.sh` runs a suitable server locally with Docker, on the
CPU: one [llama.cpp](https://github.com/ggml-org/llama.cpp) server in
router mode, serving Qwen2.5-1.5B-Instruct for chat and
nomic-embed-text-v1.5 for embeddings from one base URL
(`scripts/live/models.ini`). The first start downloads about 1.2 GB into
`~/.cache/llama.cpp`; the tests then take about half a minute.

<!-- docs-test: skip -->
```bash
scripts/live/llm.sh start
LATTICE_LIVE_BASE_URL=http://127.0.0.1:8080 uv run pytest tests/live -m live --no-cov
scripts/live/llm.sh stop
```

To test against another server, set `LATTICE_LIVE_MODEL` and
`LATTICE_LIVE_EMBEDDING_MODEL` to its model names. The models are small,
so the assertions check what any working model must get right — valid
structure, obvious answers — not exact wording.

## Docs and examples are tested

`tests/test_docs.py` runs each ` ```python ` block of the README and these
pages on its own, in a temporary directory, against a mocked endpoint
that answers with JSON matching the requested schema. Make examples
self-contained and assert what they show. To exclude a block (one that
needs a real server, or isn't meant to run), put this on the line before
it:

```markdown
<!-- docs-test: skip -->
```

New scripts in `examples/` are picked up by `tests/test_examples.py`;
they should read the endpoint from `LATTICE_BASE_URL` and exit 0.

The docs are published to <https://muratcanozdemir.github.io/lattice/>
by `.github/workflows/docs.yml` whenever `docs/` or `mkdocs.yml` changes
on `main`. Preview them locally:

<!-- docs-test: skip -->
```bash
uvx --with mkdocs-techdocs-core mkdocs serve
```

## Releases

Releases are made by [release-please](https://github.com/googleapis/release-please)
from [Conventional Commits](https://www.conventionalcommits.org): `feat:`
bumps the minor version (before 1.0), `fix:` the patch. It keeps a
release PR open with the next version and changelog; merging it tags the
release, and then:

1. the tagged code is tested on Python 3.11–3.14;
2. the wheel and sdist are built and checked with `twine check --strict`;
3. a CycloneDX SBOM of the runtime dependencies is generated, and SLSA
   build provenance and an SBOM attestation are made and verified;
4. everything is attached to the GitHub release with `SHA256SUMS`;
5. the same wheel and sdist are published to
   [PyPI](https://pypi.org/project/lattice-polars/) by trusted publishing
   (no stored token), from the `pypi` environment, once a maintainer
   approves the deployment.

If a release run fails partway, fix the cause on `main` and release the
same tag again:

<!-- docs-test: skip -->
```bash
gh workflow run release-please.yml --ref main -f tag=vX.Y.Z   # the failed release's tag
```

To check that a download was built by this repository's release workflow:

<!-- docs-test: skip -->
```bash
gh attestation verify lattice_polars-X.Y.Z-py3-none-any.whl --repo muratcanozdemir/lattice
```
