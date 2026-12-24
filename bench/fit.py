"""Fit the accent score (schwazzle/scoring.py) and keep it in the accent's scoring.yaml. Run
after the bench (uv run pytest -m bench) and the rated speakers (bench/rated.py):

    uv run python -m bench.fit

σ: the bench's native speakers (Speech Accent Archive Americans). The target: how native-like
American listeners rated each learner (Wieling et al. 2014), from 1 to 7, as 0-100 %; and for
the bench natives, the mean the same listeners gave the American-born natives they rated
(6.8-7.0; the UK, Australian and Jamaican ones got about 4, so they are left out).
"""

import json
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench import corpus, rated, status
from bench.corpus import CACHE
from schwazzle import distance, scoring
from schwazzle.accent import DEFAULT
from schwazzle.scoring import Sample


def samples() -> list[Sample]:
    native = float(np.mean([percent(s.rating) for s in americans()]))
    out: list[Sample] = []
    for path in sorted((CACHE / "results" / "clean").glob("*.json")):
        r: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if r.get("group") == "native" and r.get("distances"):
            out.append((str(r["speaker"]), r["distances"], native, True))
    for r in learners():
        out.append((str(r["speaker"]), r["distances"], percent(r["rating"]), False))
    return out


def learners() -> list[dict[str, Any]]:
    """The rated learners measured (bench/rated.py), from the cache."""
    out = []
    for path in sorted((CACHE / "results" / "rated").glob("*.json")):
        r: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if r.get("language") != "english" and r.get("distances"):
            out.append(r)
    return out


def americans() -> list[rated.Rated]:
    """The rated natives born and living in the USA, as the bench's natives."""
    english = [s for s in rated.speakers() if s.language == "english"]
    return [s for s in english if corpus._native(corpus._meta(s.id))]


def percent(rating: float) -> float:
    return 100 * (rating - 1) / 6


def families() -> dict[str, str]:
    """Speaker -> first-language family, the natives as one more."""
    out = {str(s[0]): "American English" for s in samples() if s[3]}
    return out | {str(r["speaker"]): rated.FAMILY[r["language"]] for r in learners()}


def main(code: str = DEFAULT) -> scoring.Model:
    dims = [d.id for d in distance.DIMENSIONS]
    model = scoring.fit(samples(), dims, correlation=True)
    by_family = scoring.fit(samples(), dims, families(), correlation=True)
    path = Path(str(resources.files("schwazzle") / "accents" / code / "scoring.yaml"))
    head = (
        "# The accent score (scoring.py), fitted by bench/fit.py to American listeners'\n"
        "# ratings of learners (Wieling et al. 2014). spread: σ, the bench natives' standard\n"
        "# deviation of each raw distance; weights: w; slope: k; typical: the natives'\n"
        "# median cost w·d.\n"
    )
    kept = model.to_dict()
    kept["fitted"] = {k: v for k, v in model.fitted.items() if k != "left_out"} | {
        "families": by_family.fitted["folds"],
        "families_learners_left_out_r": by_family.fitted["learners_left_out_r"],
    }
    path.write_text(head + yaml.safe_dump(kept, sort_keys=False), encoding="utf-8")
    print(path, kept["fitted"])
    status.write(model, samples())
    return model


if __name__ == "__main__":
    main(*sys.argv[1:])
