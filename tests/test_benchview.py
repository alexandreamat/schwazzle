"""The bench page's data (benchview.py): what bench/fit.py wrote, read back."""

import json
from pathlib import Path

import pytest

from schwazzle import benchview


def test_load(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bench.fit"):
        benchview.load(tmp_path)
    d = {"fitted": {"r": 0.8}, "spread": {"vowels": 0.1}, "alone": {}, "speakers": []}
    (tmp_path / "fit.json").write_text(json.dumps(d), encoding="utf-8")
    assert benchview.load(tmp_path) == d
