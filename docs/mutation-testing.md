# Mutation testing

[mutmut](https://mutmut.readthedocs.io/) 3.10.0 was run over `src/lattice` at
commit 329c1e1, where the tests cover 99% of branches. It makes a small change
to the code, runs the tests that reach it, and records whether any of them fail.

| | Mutants | Caught | Survived | Suspicious |
|---|---|---|---|---|
| Before | 1764 | 1598 | 154 | 12 |
| With `tests/test_mutation_gaps.py` | 1764 | 1608 | 145 | 11 |

"Caught" counts both killed and timed-out mutants. The totals overstate the
difference the new tests make in one direction and understate it in the other:
see [the counts are not stable](#the-counts-are-not-stable).

## What no test noticed

| Change that survived | Now tested |
|---|---|
| The sync `semantic_extract` and `semantic_embed` not passing on `system_prompt`, `failure_mode`, `model`, `dimensions` or `batch_size` | yes |
| `"strict": True` in the response format made `False` | yes |
| The default temperature of `extract` made 1.0 | yes |
| The HTTP timeout not set from `timeout_seconds` | yes |
| The rate limiter computing the wrong wait | yes |
| The token limit not reconciled with the usage the server reports | yes |
| A price of 0 for embeddings rejected, or `dimensions=1` rejected | yes |
| The default snapshot time taken as local time instead of UTC | yes |

No bug in lattice came out of this: the new tests pass on the unchanged code.

## Survivors that are left

Read before adding a test for one. Most are of these kinds:

- **No change in behaviour.** An HTTP header name in another case; `Content-Type`,
  which httpx sets anyway; a redundant `dtype=np.int64` or `copy=False`.
- **Wording.** Text of log lines and exception messages.
- **Unreachable or redundant code.** In `_request_with_retry`, the first
  `status_code >= 400` check does what the `raise_for_status` and the handler
  below it do, so changing it changes nothing. The `continue` in the `else` of
  that `try` never runs.
- **Tuning passed to usearch**, whose effect on small test indexes does not show.

These kinds were judged by reading the diffs, not proven.

## The counts are not stable

Runs with 8 workers disagree. Forty-two mutants recorded as caught in the first
run survived the second, which has every test of the first and more. One is
`"Content-Type"` written as `"content-type"`, which no correct test can fail on.
Rerunning those 42 twice in a row gave 8 killed both times, then 12 and 7 timed
out, and the rest survived. lattice's own suite passed 72 times in a row run 12
at a time, so this is not known to be a flaky test; the cause is not
established.

So a survivor is worth reading, and a kill is not proof.

## Running it

```sh
uv sync
uv run --with mutmut==3.10.0 mutmut run --max-children 4
uv run --with mutmut==3.10.0 mutmut results
```

with this added to `pyproject.toml`:

```toml
[tool.mutmut]
source_paths = ["src/lattice"]
also_copy = ["tests", "examples", "docs", "README.md"]
# The default forks, and a fork of a process with Polars' threads can deadlock.
process_isolation = "spawn"
```

A run takes about half an hour with 8 workers on an 18-core machine.
