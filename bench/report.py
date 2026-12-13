"""What the bench's measurements say, as numbers and as a Markdown report (bench/REPORT.md).

- classifier points: the classifier's probability for the target accent, as points of the
  native reference voice reading the same paragraph (the app's accent score, native = 100);
- Schwazzle score: habits.score over the paragraph's habit observations (no classifier);
- separation (AUC): the chance that a random native scores higher than a random learner
  (1: always, 0.5: a coin toss);
- agreement: Spearman's rank correlation between the two scores over the archive's speakers
  (1: they put everyone in the same order);
- natives' habits: for each habit, the share of natives it is found in (should be ~0: a habit
  found in a native is the software or the microphone, not an accent).
"""

from collections.abc import Sequence
from statistics import median
from typing import Any

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

from schwazzle import habits
from schwazzle.accent import Accent
from schwazzle.habits import Observation

GROUPS = ("native", "learner", "synthetic")


def scored(accent: Accent, results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The results with both scores and each habit's standing added; errors left out."""
    session = accent.session
    assert session is not None
    out = []
    for r in results:
        if "error" in r:
            continue
        seen = [(0, Observation.from_dict(o)) for o in r["observations"]]
        standings = [
            habits.judge(
                h,
                [x for x in seen if x[1].habit == h.id],
                confidence=session.confidence,
                min_items=session.min_items,
                recognized=r["recognized"],
                progress=1.0,
            )
            for h in accent.habits
        ]
        points = 100 * r["target"] / r["reference"] if r["reference"] > 0 else 0.0
        out.append(
            r
            | {
                "points": min(100.0, points),
                "schwazzle": habits.score(standings),
                "found": [s.habit.id for s in standings if s.state == "found"],
                "excess": {s.habit.id: habits.excess(s) for s in standings},
            }
        )
    return out


def auc(high: Sequence[float], low: Sequence[float]) -> float:
    """The chance a random value of `high` is above a random one of `low` (ties: half)."""
    if not high or not low:
        return float("nan")
    wins = sum((h > lo) + 0.5 * (h == lo) for h in high for lo in low)
    return wins / (len(high) * len(low))


def metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    here = [r for r in rows if r["schwazzle"] is not None]
    by = {g: [r for r in here if r["group"] == g] for g in GROUPS}
    m: dict[str, Any] = {"n": {g: len(v) for g, v in by.items()}}
    for key in ("points", "schwazzle"):
        m[key] = {g: _summary([r[key] for r in v]) for g, v in by.items()}
        m[f"auc_{key}"] = auc([r[key] for r in by["native"]], [r[key] for r in by["learner"]])
    archive = by["native"] + by["learner"]
    m["spearman"] = float(
        spearmanr([r["points"] for r in archive], [r["schwazzle"] for r in archive])[0]
    )
    found: dict[str, int] = {}
    for r in by["native"]:
        for h in r["found"]:
            found[h] = found.get(h, 0) + 1
    m["native_found"] = dict(sorted(found.items(), key=lambda kv: -kv[1]))
    m["native_found_mean"] = float(np.mean([len(r["found"]) for r in by["native"]] or [0]))
    m["learner_found_mean"] = float(np.mean([len(r["found"]) for r in by["learner"]] or [0]))
    m["fit"] = fit(rows)
    return m


def fit(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How well the habits explain the classifier: the classifier's gap to native (100 minus
    its points, over 100) as a weighted sum of the habits' excesses, weights at least 0, fitted
    on the archive's recordings. `spearman`: each speaker predicted by a fit without
    them, against the classifier; `weights`: the fit on everyone, largest first."""
    archive = [r for r in rows if r["group"] != "synthetic"]
    ids = sorted({h for r in archive for h, e in r["excess"].items() if e is not None})
    if len(archive) < 10 or not ids:
        return {}
    x = np.array([[r["excess"].get(h) or 0.0 for h in ids] + [1.0] for r in archive])
    y = np.array([(100 - r["points"]) / 100 for r in archive])
    predicted = []
    for i in range(len(archive)):
        keep = np.arange(len(archive)) != i
        w, _ = nnls(x[keep], y[keep])
        predicted.append(float(x[i] @ w))
    w, _ = nnls(x, y)
    weights = {h: float(v) for h, v in zip(ids, w[:-1], strict=True) if v > 1e-6}
    return {
        "spearman": float(spearmanr(predicted, y)[0]),
        "weights": dict(sorted(weights.items(), key=lambda kv: -kv[1])),
        "baseline": float(w[-1]),
    }


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    q = np.percentile(values, [10, 50, 90])
    return {"p10": float(q[0]), "median": float(median(values)), "p90": float(q[2])}


def markdown(m: dict[str, Any], rows: Sequence[dict[str, Any]], errors: int) -> str:
    lines = ["# Bench: does Schwazzle agree with the accent classifier?", ""]
    lines += [
        "Generated by `uv run pytest -m bench` (bench/). Speakers: the Speech Accent Archive "
        "(natives born in the USA; learners of English) and Kokoro's American voices, all "
        "reading “Please call Stella”. Scores: 10th percentile / median / 90th.",
        "",
    ]
    lines += ["| group | n | classifier points | Schwazzle score | habits found |"]
    lines += ["|---|---|---|---|---|"]
    for g in GROUPS:
        found = [len(r["found"]) for r in rows if r["group"] == g]
        lines.append(
            f"| {g} | {m['n'][g]} | {_fmt(m['points'][g])} | {_fmt(m['schwazzle'][g])} "
            f"| {np.mean(found) if found else 0:.1f} |"
        )
    lines += [
        "",
        f"- Separation of natives from learners (AUC): classifier {m['auc_points']:.2f}, "
        f"Schwazzle {m['auc_schwazzle']:.2f}.",
        f"- Agreement (Spearman, archive speakers): {m['spearman']:.2f}.",
        f"- Habits found in natives (speakers out of {m['n']['native']}): "
        + (", ".join(f"{h} {n}" for h, n in m["native_found"].items()) or "none")
        + ".",
        "",
    ]
    f = m.get("fit") or {}
    if f:
        lines += [
            "## Which habits explain the classifier",
            "",
            "The classifier's gap to native, as a weighted sum of how far each habit is above "
            "what natives do (weights fitted, none negative; archive). Each speaker "
            f"predicted without themselves in the fit: Spearman {f['spearman']:.2f} with the "
            "classifier. Weights (points of gap for a habit shown at every chance):",
            "",
            ", ".join(f"{h} {100 * w:.0f}" for h, w in f["weights"].items()) or "none",
            "",
        ]
    if errors:
        lines += [f"{errors} recordings couldn't be analyzed (left out).", ""]
    return "\n".join(lines)


def _fmt(s: dict[str, float]) -> str:
    if not s:
        return "–"
    return f"{s['p10']:.0f} / **{s['median']:.0f}** / {s['p90']:.0f}"
