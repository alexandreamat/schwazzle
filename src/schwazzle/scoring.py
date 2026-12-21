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
    correlation: bool = False,
) -> Model:
    """Fit on (speaker, raw distances, target %, native?) samples: σ from the natives, then
    the weights (0 to 3) and the slope with the least squared error against the targets
    (samples without one only give σ). How well: the correlation when each speaker is
    predicted by a fit that never saw their fold (`folds`: speaker -> fold; by default 10
    random ones), the honest figure. `correlation`: correlation weights (Dawes 1979; Dana &
    Dawes 2004): each dimension's share of the learners' gap (their mean cost above a typical
    native's) is its own r² with the targets, the learners' Spearman correlation of that
    dimension alone, so none drops out and none takes it all; only the scale and the slope
    are fitted. Otherwise the weights are free."""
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
    learner = np.array([not s[3] for s in rated])
    # each dimension's mean distance above a typical native's, over the learners: cost per w
    lift = np.maximum(d[learner].mean(axis=0) - np.array([median_d[k] for k in dimensions]), 1e-6)

    def solve(rows: np.ndarray) -> np.ndarray:
        def loss(th: np.ndarray) -> tuple[float, np.ndarray]:
            total = np.maximum(d[rows] @ th[:n], 1e-6)
            z = np.clip(th[n] * np.log(total), -50, 50)
            p = 100 / (1 + np.exp(z))
            e = p - y[rows]
            g = 2 * e * -p * (100 - p) / 100  # d(error²)/dz
            dw = d[rows].T @ (g * th[n] / total)
            return float(np.sum(e**2)), np.r_[dw, np.sum(g * np.log(total))]

        bounds = [(0.0, 3.0)] * n + [(0.1, 10.0)]
        if not correlation:
            starts = [np.r_[np.full(n, w0), 2.0] for w0 in (0.05, 0.2, 1.0)]
            runs = [minimize(loss, s, jac=True, method="L-BFGS-B", bounds=bounds) for s in starts]
        else:
            # w_i = T·share_i ÷ lift_i, share_i ∝ r_i² of the learners among `rows`
            mask = learner[rows]
            r = np.array([spearmanr(d[rows][mask, i], y[rows][mask])[0] for i in range(n)])
            r2 = np.nan_to_num(np.minimum(r, 0.0)) ** 2  # a farther voice rated lower
            share = r2 / r2.sum()
            spread_l = np.maximum(d[rows][mask].std(axis=0), 1e-6)

            def scaled(z: np.ndarray) -> tuple[float, np.ndarray]:
                scale = math.exp(z[0])
                th = np.r_[scale * share / spread_l, z[1]]
                value, grad = loss(th)
                return value / len(rows), np.r_[np.dot(grad[:n], th[:n]), grad[n]] / len(rows)

            zb = [(-10.0, 10.0), (0.1, 10.0)]
            zs = [np.r_[math.log(t0), 2.0] for t0 in (0.3, 1.0, 3.0)]
            zbest = min((minimize(scaled, z, jac=True, method="L-BFGS-B", bounds=zb) for z in zs),
                        key=lambda r: r.fun).x  # fmt: skip
            out: np.ndarray = np.r_[math.exp(zbest[0]) * share / spread_l, zbest[1]]
            return out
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
            "weighting": "correlation" if correlation else "free",
            # each dimension's share of the learners' mean gap (what it counts for)
            "shares": {
                k: round(float(x), 3)
                for k, x in zip(dimensions, th[:n] * lift / np.sum(th[:n] * lift), strict=True)
            },
            # each speaker's prediction by the fit without their fold (for charts; not kept)
            "left_out": {s[0]: round(float(p), 1) for s, p in zip(rated, left_out, strict=True)},
        },
    )
