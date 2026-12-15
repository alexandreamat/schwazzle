"""Fit the accent score (schwazzle/scoring.py) on the voice bench's speakers and keep it in
the accent's scoring.yaml. Run after the bench (uv run pytest -m bench):

    uv run python -m bench.fit

The speakers: the bench's real ones, natives and learners (not Kokoro's voices, which are the
model's own kind). The target: the classifier's probability of a native accent (accent.yaml,
scorer natives), in %.
"""

import json
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from bench.corpus import CACHE
from schwazzle import distance, scoring
from schwazzle.accent import DEFAULT, Accent, load


def samples(accent: Accent) -> list[tuple[str, dict[str, float | None], float, bool]]:
    assert accent.scorer is not None
    natives = set(accent.scorer.natives)
    out = []
    for path in sorted((CACHE / "results" / "clean").glob("*.json")):
        r: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if r.get("group") not in ("native", "learner") or not r.get("distances"):
            continue
        target = 100 * sum(p for a, p in (r.get("accents") or {}).items() if a in natives)
        out.append((str(r["speaker"]), r["distances"], target, r["group"] == "native"))
    return out


def main(code: str = DEFAULT) -> scoring.Model:
    accent = load(code)
    model = scoring.fit(samples(accent), [d.id for d in distance.DIMENSIONS])
    path = Path(str(resources.files("schwazzle") / "accents" / code / "scoring.yaml"))
    head = (
        "# The accent score (scoring.py), fitted by bench/fit.py on the voice bench.\n"
        "# spread: σ, the natives' standard deviation of each raw distance; weights: w;\n"
        "# threshold: c; typical: the natives' median cost w·d.\n"
    )
    kept = model.to_dict()
    kept["fitted"] = {k: v for k, v in model.fitted.items() if k != "left_out"}
    path.write_text(head + yaml.safe_dump(kept, sort_keys=False), encoding="utf-8")
    print(path, kept["fitted"])
    return model


if __name__ == "__main__":
    main(*sys.argv[1:])
