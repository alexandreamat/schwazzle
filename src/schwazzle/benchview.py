"""The voice bench's results, for the bench page: every speaker the bench measured (bench/,
`uv run pytest -m bench`), with the accent classifier's verdict, the Schwazzle score overall
and per part of the accent, and the owner's own rating, to see whether they agree.

The bench keeps its cache in $SCHWAZZLE_BENCH (default ~/.cache/schwazzle-bench):
results/<condition>/<speaker>.json, the app's attempts under practice/ (a data folder of its
own: open one in the Lab with a Practice on it). The owner's ratings are kept in the app's
data folder, bench-ratings.json: how American each speaker sounds, 0 to 100.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

from schwazzle import habits
from schwazzle.accent import Accent
from schwazzle.habits import Observation

FOLDER = Path(os.environ.get("SCHWAZZLE_BENCH") or Path.home() / ".cache" / "schwazzle-bench")
CONDITIONS = ("clean", "phone")  # as recorded, and through a simulated phone
RATINGS = "bench-ratings.json"


def rows(accent: Accent, data_dir: Path, folder: Path = FOLDER) -> list[dict[str, Any]]:
    """One row per speaker and condition the bench measured, refused takes included (with
    why), sorted by speaker."""
    rated = ratings(data_dir)
    out = []
    for condition in CONDITIONS:
        for path in sorted((folder / "results" / condition).glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            row: dict[str, Any] = {
                k: r.get(k) for k in ("speaker", "group", "language", "sex", "detail")
            } | {"condition": condition, "accents": r.get("accents", {})}
            # the classifier's probability of the accent, as points of the native reference
            # voice reading the same text (the app's accent score: native = 100)
            target, ref = r.get("target"), r.get("reference")
            row["classifier"] = (
                round(min(100.0, 100 * target / ref), 1) if target is not None and ref else None
            )
            row["rating"] = rated.get(str(r.get("speaker")))
            if "error" in r:
                row |= {"error": r["error"], "code": r.get("code"), "scores": None}
            else:
                seen = [Observation.from_dict(o) for o in r.get("observations", [])]
                row["attempt"] = r.get("attempt")
                row["scores"] = habits.scores(accent, seen, recognized=r.get("recognized", True))
            out.append(row)
    return sorted(out, key=lambda x: (str(x["speaker"]), x["condition"]))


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
