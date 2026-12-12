"""The randomised bench: uv run pytest -m bench. Measures every trial (hours the first time,
then from the cache), writes bench/TRIALS.md and bench/trials.json, and checks what it
makes sense to expect (expect.py)."""

import json
from pathlib import Path

import pytest

from bench import expect, trials
from schwazzle.accent import load

HERE = Path(__file__).parent


@pytest.mark.bench
def test_trials() -> None:
    accent = load()
    results = trials.measure_all(accent)
    found = expect.checks(accent, results)
    (HERE / "TRIALS.md").write_text(expect.markdown(accent, results, found), encoding="utf-8")
    (HERE / "trials.json").write_text(json.dumps([c.to_dict() for c in found], indent=1))
    failed = [f"{c.name}: {c.value:.2f} (mark {c.mark:g})" for c in found if not c.passed]
    assert not failed, failed
