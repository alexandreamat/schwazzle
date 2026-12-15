"""The accent score, end to end: from each dimension's raw distance (distance.py) to one
% native, through steps the page shows one by one.

1. Distance in native spreads: d = raw ÷ σ, σ how much the bench's native speakers differ
   among themselves on that dimension (their standard deviation). No subtraction: 0 is still
   a perfect match with the model voice.
2. Cost: w·d, w the dimension's weight (how much it counts to listeners).
3. Total cost D = Σ w·d, over every dimension.
4. Score = 100 ÷ (1 + D^k): 100 % for a perfect match, 50 % at D = 1, falling with the
   logarithm of the distance (a logistic curve in log D: how perception usually scales with
   physical size, Weber and Fechner), k how steeply. One big distance is enough to pull you
   down.

The score of a part (a dimension, vowels, segments...) is the same formula with only that
part yours and the rest a typical native's (the bench natives' median cost on each): what
you would score if that were all that differed.

σ comes from the bench's native speakers; w and k are fitted (bench/fit.py) to how native-like
American listeners rated learners of many first languages (Wieling et al. 2014, bench/rated.py),
in %, and kept per accent in scoring.yaml.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr


@dataclass(frozen=True)
class Model:
    spread: dict[str, float]  # σ per dimension: the natives' standard deviation of the raw
    weights: dict[str, float]  # w per dimension
    slope: float  # k
    typical: dict[str, float]  # the natives' median cost (w·d) per dimension
    fitted: dict[str, Any] = field(default_factory=dict)  # on what, and how well

    def score(self, total: float) -> float:
        if total <= 0:
            return 100.0
        return 100 / (1 + math.exp(min(50.0, self.slope * math.log(total))))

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
            "slope": round(self.slope, 3),
            "score": round(self.score(total), 1),
            "fitted": self.fitted,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread": self.spread,
            "weights": self.weights,
            "slope": self.slope,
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
            float(d["slope"]),
            floats(d["typical"]),
            dict(d.get("fitted") or {}),
        )


def _rounded(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    return round(x, 4) if isinstance(x, float) else x


# (speaker, raw distances, target % or None, native?): natives give σ
Sample = tuple[str, Mapping[str, float | None], float | None, bool]


def fit(
    samples: Sequence[Sample],
    dimensions: Sequence[str],
    folds: Mapping[str, str] | None = None,
) -> Model:
    """Fit on (speaker, raw distances, target %, native?) samples: σ from the natives, then
    the weights (0 to 3) and the slope with the least squared error against the targets
    (samples without one only give σ). How well: the correlation when each speaker is
    predicted by a fit that never saw their fold (`folds`: speaker -> fold; by default 10
    random ones), the honest figure."""
    natives = [s for s in samples if s[3]]
    rated = [s for s in samples if s[2] is not None]
    if len(natives) < 3 or len(rated) < 10:
        raise ValueError(f"too few speakers to fit on: {len(rated)} rated, {len(natives)} natives")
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
            for _, raw, _, _ in rated
        ]
    )
    y = np.array([t for _, _, t, _ in rated], dtype=float)
    n = len(dimensions)

    def solve(rows: np.ndarray) -> np.ndarray:
        def loss(th: np.ndarray) -> tuple[float, np.ndarray]:
            total = np.maximum(d[rows] @ th[:n], 1e-6)
            z = np.clip(th[n] * np.log(total), -50, 50)
            p = 100 / (1 + np.exp(z))
            e = p - y[rows]
            g = 2 * e * -p * (100 - p) / 100  # d(error²)/dz
            dw = d[rows].T @ (g * th[n] / total)
            return float(np.sum(e**2)), np.r_[dw, np.sum(g * np.log(total))]

        starts = [np.r_[np.full(n, w0), 2.0] for w0 in (0.05, 0.2, 1.0)]
        bounds = [(0.0, 3.0)] * n + [(0.1, 10.0)]
        runs = [minimize(loss, s, jac=True, method="L-BFGS-B", bounds=bounds) for s in starts]
        best: np.ndarray = min(runs, key=lambda r: r.fun).x
        return best

    everyone = np.arange(len(rated))
    th = solve(everyone)

    def predict(t: np.ndarray, rows: Any) -> np.ndarray:
        z = t[n] * np.log(np.maximum(d[rows] @ t[:n], 1e-6))
        out: np.ndarray = 100 / (1 + np.exp(np.clip(z, -50, 50)))
        return out

    if folds is None:
        order = np.random.default_rng(0).permutation(len(rated))
        fold = order % 10
    else:
        names = sorted({folds[s[0]] for s in rated})
        fold = np.array([names.index(folds[s[0]]) for s in rated])
    learner = np.array([not s[3] for s in rated])
    left_out = np.zeros(len(rated))
    for f in set(fold.tolist()):
        left_out[fold == f] = predict(solve(everyone[fold != f]), everyone[fold == f])
    mine, theirs = left_out[learner], y[learner]
    weights = {k: round(float(w), 3) for k, w in zip(dimensions, th[:n], strict=True)}
    typical = {k: round(weights[k] * median_d[k], 4) for k in dimensions}
    return Model(
        {k: round(v, 5) for k, v in spread.items()},
        weights,
        round(float(th[n]), 3),
        typical,
        {
            "speakers": len(rated),
            "natives": len(natives),
            "folds": len(set(fold.tolist())),
            "r": round(float(np.corrcoef(predict(th, everyone), y)[0, 1]), 3),
            "left_out_r": round(float(np.corrcoef(left_out, y)[0, 1]), 3),
            "learners_left_out_r": round(float(np.corrcoef(mine, theirs)[0, 1]), 3),
            "learners_left_out_rho": round(float(spearmanr(mine, theirs)[0]), 3),
            "left_out_error": round(float(np.sqrt(np.mean((left_out - y) ** 2))), 1),
            # each speaker's prediction by the fit without their fold (for charts; not kept)
            "left_out": {s[0]: round(float(p), 1) for s, p in zip(rated, left_out, strict=True)},
        },
    )
