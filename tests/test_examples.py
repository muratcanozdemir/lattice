"""Run every script in examples/ against the `mock_llm` endpoint (see
conftest.py), in a temporary working directory, so the examples keep
working as the library changes."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.py"))


def test_there_are_examples():
    assert len(EXAMPLES) >= 4


@pytest.mark.usefixtures("mock_llm", "isolated_logging")
@pytest.mark.parametrize("script", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_example_runs(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script)])
    code: object = 0
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exit_:  # scripts may end with sys.exit(main())
        code = exit_.code
    assert code in (None, 0), f"{script.name} exited with {code}"
