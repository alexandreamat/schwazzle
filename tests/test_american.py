"""The overall % American (american.py): a line through the part scores, fitted to the
classifier."""

import numpy as np
import pytest

from schwazzle import american


def test_fit_recovers_a_line() -> None:
    """Speakers whose classifier verdict is a known line through two parts (plus noise):
    the fit finds it, predicts left-out speakers well, and gives the idle part no weight."""
    rng = np.random.default_rng(0)
    samples = []
    for k in range(40):
        v, i = rng.uniform(40, 100, 2)
        truth = -150 + 1.5 * v + 1.0 * i
        samples.append((f"s{k}", {"vowels": v, "intonation": i, "rhythm": 100.0}, truth))
        samples.append((f"s{k}", {"vowels": v, "intonation": None, "rhythm": 100.0}, truth))
    p = american.fit(samples, ["vowels", "intonation", "rhythm"])
    assert p.weights["vowels"] > p.weights["intonation"] > 0 and p.weights["rhythm"] == 0
    assert (
        p.fitted["speakers"] == 40 and p.fitted["left_out_r"] > 0.7
    )  # half the takes lack intonation
    assert 0 <= p.predict({"vowels": 0, "intonation": 0}) <= p.predict({}) <= 100
    assert american.Predictor.from_dict(p.to_dict()) == p


def test_too_few() -> None:
    with pytest.raises(ValueError):
        american.fit([("a", {}, 50.0)], ["vowels"])


def test_no_negative_weight() -> None:
    """A part that goes against the verdict gets no weight rather than a negative one."""
    samples = [(f"s{k}", {"vowels": 50.0 + k, "rhythm": 90.0 - k}, 2.0 * k) for k in range(20)]
    p = american.fit(samples, ["vowels", "rhythm"])
    assert p.weights["rhythm"] == 0 and p.weights["vowels"] > 0
