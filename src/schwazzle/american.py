"""The overall "% American": the accent classifier's verdict predicted from the Schwazzle
score of each part of the accent, so the classifier can eventually go.

A straight line through the part scores (a weighted sum plus a constant), fitted on the voice
bench (bench/fit.py) to the classifier's percentage (native voice = 100). Ridge regression:
least squares with a penalty on big weights, so that few speakers don't give wild weights,
and no negative weight; the penalty's strength is the one that predicts left-out speakers
best. The weights say how much each part counts to the classifier. Kept per accent in
american.yaml.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MISSING = 100.0  # a part with no counted chance: no sign of a habit
PENALTIES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)  # ridge strengths tried (standardized)


@dataclass(frozen=True)
class Predictor:
    intercept: float
    weights: dict[str, float]  # part id -> points of % American per point of the part's score
    fitted: dict[str, Any] = field(default_factory=dict)  # how it was fitted, and how well

    def predict(self, parts: Mapping[str, float | None]) -> float:
        """% American, 0 to 100, from the score of each part (None: no chance)."""
        x = sum(w * _value(parts.get(p)) for p, w in self.weights.items())
        return float(np.clip(self.intercept + x, 0, 100))

    def to_dict(self) -> dict[str, Any]:
        return {"intercept": self.intercept, "weights": self.weights, "fitted": self.fitted}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Predictor":
        weights = {str(k): float(v) for k, v in d["weights"].items()}
        return cls(float(d["intercept"]), weights, dict(d.get("fitted") or {}))


def fit(
    samples: Sequence[tuple[str, Mapping[str, float | None], float]], parts: Sequence[str]
) -> Predictor:
    """Fit on (speaker, part scores, classifier %) samples. Left-out checks leave out every
    sample of a speaker at once (a speaker recorded twice must not be checked on itself)."""
    speakers = sorted({s for s, _, _ in samples})
    if len(speakers) < 5:
        raise ValueError(f"too few speakers to fit on: {len(speakers)}")
    x = np.array([[_value(p.get(k)) for k in parts] for _, p, _ in samples])
    y = np.array([t for _, _, t in samples], dtype=float)
    who = np.array([speakers.index(s) for s, _, _ in samples])
    best: tuple[float, float, np.ndarray] | None = None
    for penalty in PENALTIES:
        guess = np.empty_like(y)
        for k in range(len(speakers)):
            out = who == k
            b0, b = _ridge(x[~out], y[~out], penalty)
            guess[out] = np.clip(b0 + x[out] @ b, 0, 100)
        error = float(np.sqrt(np.mean((guess - y) ** 2)))
        if best is None or error < best[0]:
            best = (error, penalty, guess)
    assert best is not None
    error, penalty, guess = best
    b0, b = _ridge(x, y, penalty)
    fitted = {
        "speakers": len(speakers),
        "samples": len(y),
        "penalty": penalty,
        "left_out_r": round(float(np.corrcoef(guess, y)[0, 1]), 3),
        "left_out_error": round(error, 1),  # root mean square, points of % American
    }
    weights = {k: round(float(w), 4) for k, w in zip(parts, b, strict=True)}
    return Predictor(round(float(b0), 3), weights, fitted)


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[float, np.ndarray]:
    """Intercept and weights minimizing squared error plus `penalty` times the squared
    weights, on standardized columns (a column that never varies gets no weight). No weight
    is negative: a better score in a part never lowers % American, so a part that would get
    one is left out, the most negative first, and the rest fitted again."""
    mx, sx, my = x.mean(axis=0), x.std(axis=0), y.mean()
    used = sx > 1e-9
    b = np.zeros(x.shape[1])
    while used.any():
        z = (x[:, used] - mx[used]) / sx[used]
        w = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - my)) / sx[used]
        if (w >= 0).all():
            b[used] = w
            break
        used[np.flatnonzero(used)[np.argmin(w)]] = False
    return float(my - mx @ b), b


def _value(v: float | None) -> float:
    return MISSING if v is None else float(v)
