"""The bench page's data (benchview.py): the bench's cached results, scored, and the owner's
ratings."""

import json
from pathlib import Path

import pytest

from schwazzle import benchview
from schwazzle.accent import load


def _result(folder: Path, speaker: str, **extra: object) -> None:
    path = folder / "results" / "clean" / f"{speaker}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    about = {"speaker": speaker, "group": "learner", "language": "spanish", "sex": "male"}
    path.write_text(json.dumps(about | extra))


def test_rows(tmp_path: Path) -> None:
    folder, data = tmp_path / "bench", tmp_path / "data"
    data.mkdir()
    hit = {"habit": "th", "item": "think", "hit": True}
    _result(folder, "saa-spanish1", target=0.1, reference=0.8, attempt="a",
            recognized=True, observations=[hit, hit | {"item": "three"}])  # fmt: skip
    _result(folder, "saa-spanish2", target=0.2, reference=0.5, error="too noisy",
            code="TOO-NOISY")  # fmt: skip
    benchview.rate(data, "saa-spanish1", 25)
    rows = benchview.rows(load(), data, folder)
    assert [r["speaker"] for r in rows] == ["saa-spanish1", "saa-spanish2"]
    ok, refused = rows
    assert ok["classifier"] == 12.5 and ok["rating"] == 25 and ok["attempt"] == "a"
    assert ok["scores"]["parts"]["consonants"] < 100  # th, twice: it counts
    assert ok["features"]["th"] == [1.0, 2]  # shown in both chances
    assert refused["scores"] is None and refused["code"] == "TOO-NOISY"


def test_ratings(tmp_path: Path) -> None:
    benchview.rate(tmp_path, "x", 100)
    benchview.rate(tmp_path, "y", 0)
    assert benchview.ratings(tmp_path) == {"x": 100, "y": 0}
    benchview.rate(tmp_path, "x", None)
    assert benchview.ratings(tmp_path) == {"y": 0}
    with pytest.raises(ValueError):
        benchview.rate(tmp_path, "x", 120)
