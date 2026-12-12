"""The bench page's data (benchview.py): the bench's cached results, scored, and the owner's
ratings."""

import json
from pathlib import Path

import pytest

from schwazzle import benchview
from schwazzle.accent import load


def _result(folder: Path, condition: str, speaker: str, **extra: object) -> None:
    path = folder / "results" / condition / f"{speaker}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    about = {"speaker": speaker, "group": "learner", "language": "spanish", "sex": "male"}
    path.write_text(json.dumps(about | extra))


def test_rows(tmp_path: Path) -> None:
    folder, data = tmp_path / "bench", tmp_path / "data"
    data.mkdir()
    hit = {"habit": "th", "item": "think", "hit": True}
    _result(folder, "clean", "saa-spanish1", target=0.1, reference=0.8, attempt="a",
            recognized=True, observations=[hit, hit | {"item": "three"}])  # fmt: skip
    _result(folder, "phone", "saa-spanish1", target=0.2, reference=0.5, error="too noisy",
            code="TOO-NOISY")  # fmt: skip
    benchview.rate(data, "saa-spanish1", 25)
    rows = benchview.rows(load(), data, folder)
    assert [r["condition"] for r in rows] == ["clean", "phone"]
    clean, phone = rows
    assert clean["classifier"] == 12.5 and clean["rating"] == 25 and clean["attempt"] == "a"
    assert clean["scores"]["parts"]["consonants"] < 100  # th, twice: it counts
    assert phone["scores"] is None and phone["code"] == "TOO-NOISY" and phone["rating"] == 25


def test_ratings(tmp_path: Path) -> None:
    benchview.rate(tmp_path, "x", 100)
    benchview.rate(tmp_path, "y", 0)
    assert benchview.ratings(tmp_path) == {"x": 100, "y": 0}
    benchview.rate(tmp_path, "x", None)
    assert benchview.ratings(tmp_path) == {"y": 0}
    with pytest.raises(ValueError):
        benchview.rate(tmp_path, "x", 120)
