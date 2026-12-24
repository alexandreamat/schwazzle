"""Habits' tolerances from real native speakers. A habit's tolerance is how often a native
may show it (habits.yaml); set from Kokoro voices compared with each other, it was too low
for real people. Here, from the voice bench's results (run.py): each speaker's share of
chances that were hits, natives' 90th percentile as the tolerance, and how well the habit
tells natives from learners at all (AUC of speakers' rates: 0.5 is chance).

Set on the Speech Accent Archive's natives reading one paragraph.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from schwazzle.accent import Accent

QUANTILE = 90  # natives' percentile taken as the tolerance
MIN_CHANCES = 3  # a speaker's rate counts for a habit with at least this many chances


def speaker_rates(
    accent: Accent, results: Sequence[dict[str, Any]], group: str
) -> dict[str, list[float]]:
    """Per habit, each recording's share of chances that were hits, for `group`."""
    out: dict[str, list[float]] = {h.id: [] for h in accent.habits}
    for r in results:
        if r["group"] != group or "observations" not in r:
            continue
        for h in accent.habits:
            obs = [o for o in r["observations"] if o["habit"] == h.id]
            if len(obs) >= MIN_CHANCES:
                out[h.id].append(sum(o["hit"] for o in obs) / len(obs))
    return out


def table(accent: Accent, results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    natives = speaker_rates(accent, results, "native")
    learners = speaker_rates(accent, results, "learner")
    out = []
    for h in accent.habits:
        n, lr = natives[h.id], learners[h.id]
        out.append({
            "habit": h.id,
            "tolerance": h.tolerance,
            "native_median": float(np.median(n)) if n else None,
            "native_p90": float(np.percentile(n, QUANTILE)) if n else None,
            "learner_median": float(np.median(lr)) if lr else None,
            "auc": auc(lr, n) if n and lr else None,  # learners above natives
            "recordings": (len(n), len(lr)),
        })  # fmt: skip
    return out


def auc(high: Sequence[float], low: Sequence[float]) -> float:
    """The chance that a random value of `high` is above a random one of `low` (ties: half)."""
    h, lo = np.asarray(high)[:, None], np.asarray(low)[None, :]
    return float(np.mean(h > lo) + 0.5 * np.mean(h == lo))
