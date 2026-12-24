"""The voice bench's results, for the bench page: every speaker the score was fitted on
(bench/fit.py), with the American listeners' rating, the score from a fit that never saw
them, their raw distances and their take, to see where the score agrees and where it doesn't.

The bench keeps its cache in $SCHWAZZLE_BENCH (default ~/.cache/schwazzle-bench): fit.json,
written by bench/fit.py, and the takes under practice/ (a data folder of its own: open one in
the Lab with a Practice on it).
"""

import json
import os
from pathlib import Path
from typing import Any

FOLDER = Path(os.environ.get("SCHWAZZLE_BENCH") or Path.home() / ".cache" / "schwazzle-bench")


def load(folder: Path = FOLDER) -> dict[str, Any]:
    """fit.json as bench/fit.py wrote it: `fitted` (how well), `spread` (σ per dimension),
    `alone` (each dimension's agreement with the listeners on its own) and `speakers`."""
    path = folder / "fit.json"
    if not path.exists():
        raise ValueError(f"No bench results here yet: run uv run python -m bench.fit ({path}).")
    d: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return d
