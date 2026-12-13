"""The voice bench's results, for the bench page: every speaker the bench measured (bench/,
`uv run pytest -m bench`), with the accent classifier's verdict, the Schwazzle score overall
and per part of the accent, and the owner's own rating, to see whether they agree.

The bench keeps its cache in $SCHWAZZLE_BENCH (default ~/.cache/schwazzle-bench):
results/clean/<speaker>.json, the app's attempts under practice/ (a data folder of its
own: open one in the Lab with a Practice on it). The owner's ratings are kept in the app's
data folder, bench-ratings.json: how American each speaker sounds, 0 to 100.
"""

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from schwazzle import habits
from schwazzle.accent import Accent
from schwazzle.habits import Observation

FOLDER = Path(os.environ.get("SCHWAZZLE_BENCH") or Path.home() / ".cache" / "schwazzle-bench")
RATINGS = "bench-ratings.json"


def rows(accent: Accent, data_dir: Path, folder: Path = FOLDER) -> list[dict[str, Any]]:
    """One row per speaker the bench measured, refused takes included (with why), sorted by
    speaker."""
    rated = ratings(data_dir)
    out = []
    for path in sorted((folder / "results" / "clean").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        row: dict[str, Any] = {
            k: r.get(k) for k in ("speaker", "group", "language", "sex", "detail")
        } | {"accents": r.get("accents", {})}
        # the classifier's probability of the accent, as points of the native reference
        # voice reading the same text (the app's accent score: native = 100)
        target, ref = r.get("target"), r.get("reference")
        row["classifier"] = (
            round(min(100.0, 100 * target / ref), 1) if target is not None and ref else None
        )
        row["rating"] = rated.get(str(r.get("speaker")))
        row["probability"] = target  # the classifier's own probability of the accent
        if "error" in r:
            row |= {"error": r["error"], "code": r.get("code"), "scores": None}
        else:
            seen = [Observation.from_dict(o) for o in r.get("observations", [])]
            row["attempt"] = r.get("attempt")
            row["scores"] = habits.scores(accent, seen, recognized=r.get("recognized", True))
            row["features"] = features(seen)
            row["distances"] = r.get("distances")
        out.append(row)
    return sorted(out, key=lambda x: str(x["speaker"]))


def features(seen: Sequence[Observation]) -> dict[str, list[float]]:
    """Each habit's measurement in one take, to plot against the classifier one by one:
    habit id -> [value, chances]. The value is the mean of what was measured where the habit
    measures a number (a vowel's distance from the native one, a duration ratio...), else
    how often it showed (0 to 1)."""
    by: dict[str, list[Observation]] = {}
    for o in seen:
        by.setdefault(o.habit, []).append(o)
    out = {}
    for habit, chances in by.items():
        values = [o.value for o in chances if o.value is not None]
        x = sum(values) / len(values) if values else sum(o.hit for o in chances) / len(chances)
        out[habit] = [round(x, 3), len(chances)]
    return out


def ratings(data_dir: Path) -> dict[str, float]:
    """The owner's ratings: speaker -> how American they sound, 0 to 100."""
    path = data_dir / RATINGS
    if not path.exists():
        return {}
    saved: dict[str, dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(v["rating"]) for k, v in saved.items()}


def rate(data_dir: Path, speaker: str, rating: float | None) -> None:
    """Keep (or with None, forget) the owner's rating of `speaker`, 0 to 100."""
    if rating is not None and not 0 <= rating <= 100:
        raise ValueError("a rating is from 0 to 100")
    path = data_dir / RATINGS
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if rating is None:
        saved.pop(speaker, None)
    else:
        saved[speaker] = {"rating": rating, "t": round(time.time(), 3)}
    path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
