"""Fit the overall % American (schwazzle/american.py) on the voice bench's speakers and keep
it in the accent's american.yaml. Run after the bench (uv run pytest -m bench):

    uv run python -m bench.fit

Every speaker the bench measured, as recorded and through a phone, natives, learners and
Kokoro's voices alike; the target is the classifier's percentage (native voice = 100).
"""

import sys
from importlib import resources
from pathlib import Path

import yaml

from schwazzle import american, benchview
from schwazzle.accent import DEFAULT, Accent, load


def samples(accent: Accent) -> list[tuple[str, dict[str, float | None], float]]:
    rows = benchview.rows(accent, Path("/nonexistent"))  # no ratings needed
    return [
        (str(r["speaker"]), r["scores"]["parts"], float(r["classifier"]))
        for r in rows
        if r["scores"] and r["classifier"] is not None
    ]


def main(code: str = DEFAULT) -> None:
    accent = load(code)
    p = american.fit(samples(accent), [x.id for x in accent.parts])
    path = Path(str(resources.files("schwazzle") / "accents" / code / "american.yaml"))
    head = (
        "# The overall % American (american.py): fitted by bench/fit.py on the voice bench.\n"
        "# weights: points of % American per point of each part's Schwazzle score.\n"
    )
    path.write_text(head + yaml.safe_dump(p.to_dict(), sort_keys=False), encoding="utf-8")
    print(path, p.fitted)


if __name__ == "__main__":
    main(*sys.argv[1:])
