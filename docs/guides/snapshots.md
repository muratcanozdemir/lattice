# Snapshots

Snapshots keep every version of a table as a Parquet file, with a manifest
naming the current one. Write a new version after each run; if a run turns
out wrong, roll the table back. Nothing is ever deleted.

```python
import polars as pl
from datetime import UTC, datetime
from lattice import list_snapshots, read_latest, rollback, write_snapshot

write_snapshot(pl.DataFrame({"score": [1]}), table="scores", root="data",
               timestamp=datetime(2025, 1, 1, tzinfo=UTC))
write_snapshot(pl.DataFrame({"score": [2]}), table="scores", root="data",
               timestamp=datetime(2025, 1, 2, tzinfo=UTC))

print(list_snapshots("scores", root="data"))
# ['scores_20250101T000000000000Z.parquet', 'scores_20250102T000000000000Z.parquet']
assert read_latest("scores", root="data")["score"].to_list() == [2]

first, second = list_snapshots("scores", root="data")
rollback("scores", root="data", to_snapshot=first)
assert read_latest("scores", root="data")["score"].to_list() == [1]

rollback("scores", root="data", to_snapshot=second)   # and forward again
assert read_latest("scores", root="data")["score"].to_list() == [2]
```

## Layout

```text
data/                                   root
└── scores/                             one directory per table
    ├── scores_20250101T000000000000Z.parquet
    ├── scores_20250102T000000000000Z.parquet
    └── manifest.json                   {"latest": "...", "snapshots": [...]}
```

Plain files: any Parquet reader can open a snapshot, and `manifest.json`
says which is current. `root` is created if it doesn't exist.

## Functions

| | |
|---|---|
| `write_snapshot(df, table=, root=, timestamp=None)` | writes `df` as a new snapshot, makes it the latest, returns its path |
| `read_latest(table, root)` | the latest snapshot as a DataFrame; `FileNotFoundError` for an unknown table |
| `list_snapshots(table, root)` | every snapshot's file name, in the order written; `[]` for an unknown table |
| `rollback(table, root, to_snapshot=)` | makes an existing snapshot the latest; `ValueError` if it isn't one of this table's |

"Latest" is the last one written or rolled back to, not the newest
timestamp: writing a snapshot with an older timestamp still makes it the
latest.

## Rules

- **Timestamps** must be timezone-aware (a naive `datetime` raises
  `ValueError`) and are stored as UTC, to the microsecond. The default is
  the current time.
- **One snapshot per timestamp.** Writing a second snapshot with the same
  timestamp raises `FileExistsError` and leaves the first untouched.
- **Table names** are a single directory name: empty names, `.`, `..`, and
  names containing `/` or `\` raise `ValueError`, so a table can't be
  written outside `root`.
- **Crash safety.** Snapshots and the manifest are written to a temporary
  file, flushed to disk and renamed into place, so a crash or interrupt
  never leaves a half-written file; the previous state stays readable.
- **One writer per table.** Two processes writing the same table at once
  race on the manifest (the last write wins). Separate tables are
  independent.
