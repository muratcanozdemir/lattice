import json
import os
import stat
from datetime import UTC, datetime, timedelta, timezone

import polars as pl
import polars.testing as plt
import pytest

from lattice import list_snapshots, read_latest, rollback, write_snapshot


def test_write_then_read_latest(tmp_path):
    df = pl.DataFrame({"a": [1, 2, 3]})
    write_snapshot(df, table="t1", root=tmp_path)
    result = read_latest("t1", root=tmp_path)
    plt.assert_frame_equal(result, df)


def test_multiple_writes_latest_points_at_most_recent(tmp_path):
    df1 = pl.DataFrame({"a": [1]})
    df2 = pl.DataFrame({"a": [2]})
    write_snapshot(
        df1, table="t1", root=tmp_path, timestamp=datetime(2025, 1, 1, tzinfo=UTC)
    )
    write_snapshot(
        df2, table="t1", root=tmp_path, timestamp=datetime(2025, 1, 2, tzinfo=UTC)
    )
    result = read_latest("t1", root=tmp_path)
    plt.assert_frame_equal(result, df2)
    assert len(list_snapshots("t1", root=tmp_path)) == 2


def test_rollback_repoints_latest_without_deleting_history(tmp_path):
    df1 = pl.DataFrame({"a": [1]})
    df2 = pl.DataFrame({"a": [2]})
    write_snapshot(
        df1, table="t1", root=tmp_path, timestamp=datetime(2025, 1, 1, tzinfo=UTC)
    )
    write_snapshot(
        df2, table="t1", root=tmp_path, timestamp=datetime(2025, 1, 2, tzinfo=UTC)
    )
    first_snapshot = list_snapshots("t1", root=tmp_path)[0]

    rollback("t1", root=tmp_path, to_snapshot=first_snapshot)
    result = read_latest("t1", root=tmp_path)
    plt.assert_frame_equal(result, df1)
    # history is untouched - both snapshots still listed, rollback is reversible
    assert len(list_snapshots("t1", root=tmp_path)) == 2


def test_rollback_to_unknown_snapshot_raises(tmp_path):
    df = pl.DataFrame({"a": [1]})
    write_snapshot(df, table="t1", root=tmp_path)
    with pytest.raises(ValueError, match="not a known snapshot"):
        rollback("t1", root=tmp_path, to_snapshot="nonexistent.parquet")


def test_read_latest_on_unknown_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_latest("nonexistent_table", root=tmp_path)


def test_list_snapshots_on_unknown_table_returns_empty_list(tmp_path):
    assert list_snapshots("nonexistent_table", root=tmp_path) == []


def test_rollback_on_unknown_table_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rollback("nonexistent_table", root=tmp_path, to_snapshot="whatever.parquet")


def test_tables_are_isolated(tmp_path):
    df_a = pl.DataFrame({"a": [1]})
    df_b = pl.DataFrame({"b": [2]})
    write_snapshot(df_a, table="table_a", root=tmp_path)
    write_snapshot(df_b, table="table_b", root=tmp_path)
    plt.assert_frame_equal(read_latest("table_a", root=tmp_path), df_a)
    plt.assert_frame_equal(read_latest("table_b", root=tmp_path), df_b)


# --- edge cases ---------------------------------------------------------

T1 = datetime(2025, 1, 1, tzinfo=UTC)
T2 = datetime(2025, 1, 2, tzinfo=UTC)


def _manifest(root, table) -> dict:
    return json.loads((root / table / "manifest.json").read_text())


def test_same_timestamp_twice_raises_and_keeps_the_first_snapshot(tmp_path):
    first = pl.DataFrame({"a": [1]})
    path = write_snapshot(first, table="t", root=tmp_path, timestamp=T1)
    before = _manifest(tmp_path, "t")
    with pytest.raises(FileExistsError):
        write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T1)
    assert _manifest(tmp_path, "t") == before
    plt.assert_frame_equal(pl.read_parquet(path), first)
    plt.assert_frame_equal(read_latest("t", root=tmp_path), first)


def test_untracked_file_with_the_same_name_is_not_overwritten(tmp_path):
    (tmp_path / "t").mkdir()
    stray = tmp_path / "t" / "t_20250101T000000000000Z.parquet"
    stray.write_bytes(b"not mine")
    with pytest.raises(FileExistsError):
        write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    assert stray.read_bytes() == b"not mine"
    assert list_snapshots("t", root=tmp_path) == []


BAD_TABLES = ["", ".", "..", "../escape", "a/b", "/abs", "a\\b", "nul\0byte"]


@pytest.mark.parametrize("table", BAD_TABLES)
def test_write_rejects_table_names_that_are_not_a_plain_directory(tmp_path, table):
    root = tmp_path / "root"
    with pytest.raises(ValueError, match="table must be"):
        write_snapshot(pl.DataFrame({"a": [1]}), table=table, root=root)
    assert not any(tmp_path.rglob("*.parquet"))


@pytest.mark.parametrize("table", BAD_TABLES)
def test_reads_reject_the_same_table_names(tmp_path, table):
    with pytest.raises(ValueError, match="table must be"):
        read_latest(table, root=tmp_path)
    with pytest.raises(ValueError, match="table must be"):
        list_snapshots(table, root=tmp_path)
    with pytest.raises(ValueError, match="table must be"):
        rollback(table, root=tmp_path, to_snapshot="x.parquet")


@pytest.mark.parametrize("table", ["v1.2", "my-table", "with space", "ünïcode", "...x"])
def test_unusual_but_plain_table_names_work(tmp_path, table):
    df = pl.DataFrame({"a": [1]})
    path = write_snapshot(df, table=table, root=tmp_path)
    assert path.parent == tmp_path / table
    plt.assert_frame_equal(read_latest(table, root=tmp_path), df)


def test_naive_timestamp_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="timezone-aware"):
        write_snapshot(
            pl.DataFrame({"a": [1]}),
            table="t",
            root=tmp_path,
            timestamp=datetime(2025, 1, 1, 12),
        )
    assert not (tmp_path / "t").exists() or not any((tmp_path / "t").iterdir())


def test_non_utc_timestamp_is_stored_as_utc(tmp_path):
    plus_five = timezone(timedelta(hours=5))
    path = write_snapshot(
        pl.DataFrame({"a": [1]}),
        table="t",
        root=tmp_path,
        timestamp=datetime(2025, 1, 1, 12, tzinfo=plus_five),
    )
    assert path.name == "t_20250101T070000000000Z.parquet"


def test_same_instant_in_two_timezones_is_the_same_snapshot(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    same_instant = T1.astimezone(timezone(timedelta(hours=-8)))
    with pytest.raises(FileExistsError):
        write_snapshot(
            pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=same_instant
        )


def test_microseconds_keep_snapshots_apart(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    write_snapshot(
        pl.DataFrame({"a": [2]}),
        table="t",
        root=tmp_path,
        timestamp=T1 + timedelta(microseconds=1),
    )
    assert list_snapshots("t", root=tmp_path) == [
        "t_20250101T000000000000Z.parquet",
        "t_20250101T000000000001Z.parquet",
    ]


def test_default_timestamps_do_not_collide(tmp_path):
    for i in range(20):
        write_snapshot(pl.DataFrame({"a": [i]}), table="t", root=tmp_path)
    assert len(set(list_snapshots("t", root=tmp_path))) == 20
    assert read_latest("t", root=tmp_path)["a"].to_list() == [19]


def test_latest_is_the_last_written_not_the_newest_timestamp(tmp_path):
    write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T2)
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]
    assert list_snapshots("t", root=tmp_path)[-1].startswith("t_20250101")


def test_root_can_be_a_string_and_is_created(tmp_path):
    root = tmp_path / "deep" / "er"
    path = write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=str(root))
    assert path == root / "t" / path.name
    assert path.exists()
    assert list_snapshots("t", root=str(root)) == [path.name]


def test_written_path_is_what_the_manifest_points_at(tmp_path):
    path = write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    assert _manifest(tmp_path, "t") == {"latest": path.name, "snapshots": [path.name]}


def test_empty_frame_round_trips_with_its_schema(tmp_path):
    df = pl.DataFrame(
        schema={"s": pl.Utf8, "i": pl.Int32, "l": pl.List(pl.Float64), "d": pl.Date}
    )
    write_snapshot(df, table="t", root=tmp_path)
    plt.assert_frame_equal(read_latest("t", root=tmp_path), df)


def test_nested_and_null_values_round_trip(tmp_path):
    df = pl.DataFrame(
        {
            "s": ["a", None],
            "l": [[1.0, 2.0], None],
            "st": [{"x": 1, "y": "b"}, None],
            "t": [datetime(2025, 1, 1, tzinfo=UTC), None],
        }
    )
    write_snapshot(df, table="t", root=tmp_path)
    plt.assert_frame_equal(read_latest("t", root=tmp_path), df)


def test_write_after_rollback_becomes_latest_and_keeps_history(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T2)
    first = list_snapshots("t", root=tmp_path)[0]
    rollback("t", root=tmp_path, to_snapshot=first)
    write_snapshot(
        pl.DataFrame({"a": [3]}),
        table="t",
        root=tmp_path,
        timestamp=datetime(2025, 1, 3, tzinfo=UTC),
    )
    assert read_latest("t", root=tmp_path)["a"].to_list() == [3]
    assert len(list_snapshots("t", root=tmp_path)) == 3


def test_rollback_forward_again_after_rolling_back(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T2)
    first, second = list_snapshots("t", root=tmp_path)
    rollback("t", root=tmp_path, to_snapshot=first)
    rollback("t", root=tmp_path, to_snapshot=second)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [2]


def test_rollback_to_the_current_latest_changes_nothing(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    before = _manifest(tmp_path, "t")
    rollback("t", root=tmp_path, to_snapshot=before["latest"])
    assert _manifest(tmp_path, "t") == before


def test_rollback_to_another_tables_snapshot_is_rejected(tmp_path):
    other = write_snapshot(pl.DataFrame({"a": [1]}), table="other", root=tmp_path)
    write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path)
    with pytest.raises(ValueError, match="not a known snapshot"):
        rollback("t", root=tmp_path, to_snapshot=other.name)


def test_list_snapshots_returns_a_copy(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    listed = list_snapshots("t", root=tmp_path)
    listed.clear()
    assert len(list_snapshots("t", root=tmp_path)) == 1


def test_read_latest_when_the_snapshot_file_was_deleted_raises(tmp_path):
    path = write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_latest("t", root=tmp_path)


def test_table_name_that_prefixes_another_is_isolated(tmp_path):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    write_snapshot(pl.DataFrame({"a": [2]}), table="t_2", root=tmp_path)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]
    assert len(list_snapshots("t", root=tmp_path)) == 1


# --- crash safety -------------------------------------------------------


def _leftovers(root) -> list[str]:
    return sorted(p.name for p in root.rglob("*") if p.name.endswith(".tmp"))


def test_failed_manifest_rename_keeps_the_old_manifest(tmp_path, monkeypatch):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    before = (tmp_path / "t" / "manifest.json").read_text()
    real_replace = os.replace

    def failing_replace(src, dst):
        if str(dst).endswith("manifest.json"):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr("lattice.snapshot.os.replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T2)
    assert (tmp_path / "t" / "manifest.json").read_text() == before
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]
    assert _leftovers(tmp_path) == []


def test_failed_parquet_write_leaves_no_file_and_no_manifest_entry(
    tmp_path, monkeypatch
):
    def failing_write(self, path, *args, **kwargs):
        with open(path, "wb") as handle:
            handle.write(b"PAR1 truncated")
        raise OSError("killed mid-write")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", failing_write)
    with pytest.raises(OSError, match="mid-write"):
        write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    assert list((tmp_path / "t").iterdir()) == []
    assert list_snapshots("t", root=tmp_path) == []
    # the same timestamp can be written once the failure is gone
    monkeypatch.undo()
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]


def test_interrupt_during_write_cleans_up_too(tmp_path, monkeypatch):
    def interrupted(self, path, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pl.DataFrame, "write_parquet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    assert _leftovers(tmp_path) == []


def test_successful_writes_leave_no_temporary_files(tmp_path):
    for i in range(3):
        write_snapshot(pl.DataFrame({"a": [i]}), table="t", root=tmp_path)
    rollback("t", root=tmp_path, to_snapshot=list_snapshots("t", root=tmp_path)[0])
    assert _leftovers(tmp_path) == []
    assert sorted(
        p.name for p in (tmp_path / "t").iterdir() if p.suffix == ".json"
    ) == ["manifest.json"]


def test_failed_rollback_keeps_the_manifest(tmp_path, monkeypatch):
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path, timestamp=T1)
    write_snapshot(pl.DataFrame({"a": [2]}), table="t", root=tmp_path, timestamp=T2)
    first = list_snapshots("t", root=tmp_path)[0]

    def failing_replace(src, dst):
        raise OSError("read-only")

    monkeypatch.setattr("lattice.snapshot.os.replace", failing_replace)
    with pytest.raises(OSError, match="read-only"):
        rollback("t", root=tmp_path, to_snapshot=first)
    monkeypatch.undo()
    assert read_latest("t", root=tmp_path)["a"].to_list() == [2]
    assert _leftovers(tmp_path) == []


def test_write_succeeds_where_directories_cannot_be_opened(tmp_path, monkeypatch):
    """Some platforms can't open a directory to fsync it; the rename is
    still done, just not made durable that way."""
    real_open = os.open

    def no_directories(path, flags, *args, **kwargs):
        if os.path.isdir(path):
            raise PermissionError("cannot open a directory")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr("lattice.snapshot.os.open", no_directories)
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]


def test_write_succeeds_where_directories_cannot_be_fsynced(tmp_path, monkeypatch):
    real_fsync = os.fsync
    closed: list[int] = []
    real_close = os.close

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("fsync not supported on directories")
        return real_fsync(fd)

    def close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr("lattice.snapshot.os.fsync", fsync)
    monkeypatch.setattr("lattice.snapshot.os.close", close)
    write_snapshot(pl.DataFrame({"a": [1]}), table="t", root=tmp_path)
    assert read_latest("t", root=tmp_path)["a"].to_list() == [1]
    assert closed  # the directory descriptor is closed even when fsync fails
