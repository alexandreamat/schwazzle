"""The accent score, end to end: from each dimension's raw distance (distance.py) to one
% native, through steps the page shows one by one.

1. Distance in native spreads: d = raw ÷ σ, σ how much the bench's native speakers differ
   among themselves on that dimension (their standard deviation). No subtraction: 0 is still
   a perfect match with the model voice.
2. Cost: w·d, w the dimension's weight (how much it counts to listeners).
3. Total cost D = Σ w·d, over every dimension.
4. Score = 100 ÷ (1 + e^(D − c)): heard as native below the threshold c, not above it, with a
   smooth switch between (logistic regression, the usual model of a listener's yes or no).
   One big distance is enough to push you over.

The score of a part (a dimension, vowels, segments...) is the same formula with only that
part yours and the rest a typical native's (the bench natives' median cost on each): what
you would score if that were all that differed.

w, c and σ are fitted on the voice bench (bench/fit.py): the weights and the threshold that
predict the accent classifier best (its probability of a Western native accent, in %), and
kept per accent in scoring.yaml.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Model:
    spread: dict[str, float]  # σ per dimension: the natives' standard deviation of the raw
    weights: dict[str, float]  # w per dimension
    threshold: float  # c
    typical: dict[str, float]  # the natives' median cost (w·d) per dimension
    fitted: dict[str, Any] = field(default_factory=dict)  # on what, and how well

    def score(self, total: float) -> float:
        return 100 / (1 + math.exp(min(50.0, max(-50.0, total - self.threshold))))

    def grade(
        self, raw: Mapping[str, float | None], tree: Mapping[str, Sequence[str]]
    ) -> dict[str, Any]:
        """Every step from the raw distances to the score, for the page: per dimension (raw,
        σ, d, w, cost), per part of `tree` (part id -> its dimensions) and overall. A
        dimension not measured (None) counts as a typical native's."""
        dims: dict[str, Any] = {}
        for k, w in self.weights.items():
            x = raw.get(k)
            d = None if x is None else x / self.spread[k]
            cost = self.typical[k] if d is None else w * d
            dims[k] = {
                "raw": x,
                "spread": self.spread[k],
                "distance": d,
                "weight": w,
                "cost": cost,
                "typical": self.typical[k],
            }
        typical_total = sum(self.typical.values())
        total = sum(v["cost"] for v in dims.values())

        def alone(ids: Sequence[str]) -> float:
            mine = sum(dims[i]["cost"] for i in ids if i in dims)
            usual = sum(self.typical[i] for i in ids if i in dims)
            return self.score(typical_total - usual + mine)

        for k, v in dims.items():
            v["score"] = alone([k])
        parts = {
            p: {
                "cost": sum(dims[i]["cost"] for i in ids if i in dims),
                "typical": sum(self.typical[i] for i in ids if i in dims),
                "score": alone(ids),
            }
            for p, ids in tree.items()
        }
        return {
            "dimensions": _rounded(dims),
            "parts": _rounded(parts),
            "total": round(total, 3),
            "typical_total": round(typical_total, 3),
            "threshold": round(self.threshold, 3),
            "score": round(self.score(total), 1),
            "fitted": self.fitted,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread": self.spread,
            "weights": self.weights,
            "threshold": self.threshold,
            "typical": self.typical,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Model":
        def floats(m: Mapping[str, Any]) -> dict[str, float]:
            return {str(k): float(v) for k, v in m.items()}

        return cls(
            floats(d["spread"]),
            floats(d["weights"]),
            float(d["threshold"]),
            floats(d["typical"]),
            dict(d.get("fitted") or {}),
        )


def _rounded(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    return round(x, 4) if isinstance(x, float) else x


def fit(
    samples: Sequence[tuple[str, Mapping[str, float | None], float, bool]],
    dimensions: Sequence[str],
) -> Model:
    """Fit on (speaker, raw distances, classifier %, native?) samples: σ from the natives,
    then the weights (0 to 3) and the threshold with the least squared error against the
    classifier. How well: the correlation when each speaker is predicted by a fit without
    them (left out), the honest figure."""
    natives = [s for s in samples if s[3]]
    if len(natives) < 3 or len(samples) < 10:
        raise ValueError(f"too few speakers to fit on: {len(samples)}, {len(natives)} natives")
    spread = {}
    for k in dimensions:
        v = [x for _, raw, _, _ in natives if (x := raw.get(k)) is not None]
        spread[k] = float(np.std(v)) if len(v) > 1 and np.std(v) > 0 else 1.0

    def distances(raw: Mapping[str, float | None], k: str) -> float | None:
        x = raw.get(k)
        return None if x is None else x / spread[k]

    median_d = {}
    for k in dimensions:
        v = [x for _, raw, _, _ in natives if (x := distances(raw, k)) is not None]
        median_d[k] = float(np.median(v)) if v else 0.0
    d = np.array(
        [
            [median_d[k] if (x := distances(raw, k)) is None else x for k in dimensions]
            for _, raw, _, _ in samples
        ]
    )
    y = np.array([t for _, _, t, _ in samples], dtype=float)
    n = len(dimensions)

    def solve(rows: np.ndarray) -> np.ndarray:
        def loss(th: np.ndarray) -> tuple[float, np.ndarray]:
            z = np.clip(d[rows] @ th[:n] - th[n], -50, 50)
            p = 100 / (1 + np.exp(z))
            e = p - y[rows]
            slope = -p * (100 - p) / 100
            g = 2 * e * slope
            return float(np.sum(e**2)), np.r_[d[rows].T @ g, -np.sum(g)]

        starts = [np.r_[np.full(n, 0.3), c0] for c0 in (2.0, 5.0, 10.0)]
        bounds = [(0.0, 3.0)] * n + [(None, None)]
        runs = [minimize(loss, s, jac=True, method="L-BFGS-B", bounds=bounds) for s in starts]
        best: np.ndarray = min(runs, key=lambda r: r.fun).x
        return best

    everyone = np.arange(len(samples))
    th = solve(everyone)

    def predict(t: np.ndarray, rows: Any) -> np.ndarray:
        out: np.ndarray = 100 / (1 + np.exp(np.clip(d[rows] @ t[:n] - t[n], -50, 50)))
        return out

    left_out = np.array([predict(solve(everyone[everyone != i]), [i])[0] for i in everyone])
    weights = {k: round(float(w), 3) for k, w in zip(dimensions, th[:n], strict=True)}
    typical = {k: round(weights[k] * median_d[k], 4) for k in dimensions}
    return Model(
        {k: round(v, 5) for k, v in spread.items()},
        weights,
        round(float(th[n]), 3),
        typical,
        {
            "speakers": len(samples),
            "natives": len(natives),
            "r": round(float(np.corrcoef(predict(th, everyone), y)[0, 1]), 3),
            "left_out_r": round(float(np.corrcoef(left_out, y)[0, 1]), 3),
            "left_out_error": round(float(np.sqrt(np.mean((left_out - y) ** 2))), 1),
            # each speaker's prediction by the fit without them (for charts; not kept)
            "left_out": {s[0]: round(float(p), 1) for s, p in zip(samples, left_out, strict=True)},
        },
    )
