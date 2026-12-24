"""The voice bench: uv run pytest -m bench. Measures every speaker (an hour the first time,
then from the cache) and checks that the accent score ranks learners as American listeners
did. Where it stands: README.md, written by bench/fit.py."""

import numpy as np
import pytest

from bench import fit, rated, run
from schwazzle import distance, scoring
from schwazzle.accent import load

# The accent score (scoring.py) must rank learners as American listeners did (bench/rated.py,
# Wieling et al. 2014), each learner predicted by a fit that never saw them: by 10 random folds
# (0.79, December 2026), and with their whole language family left out. For scale, the best
# published hand-built measure on these speakers reached 0.77-0.81.
MIN_LEARNERS_LEFT_OUT = 0.70
MIN_FAMILY_LEFT_OUT = 0.65


@pytest.mark.bench
def test_bench() -> None:
    accent = load()
    results = run.measure_all(accent)
    refused = [
        f"{r['speaker']}: {r['error']}" for r in results if "error" in r and r["group"] != "learner"
    ]
    assert not refused, "the app refused a native take"
    rated.measure_all(accent, progress=lambda s: None)
    dims = [d.id for d in distance.DIMENSIONS]
    model = scoring.fit(fit.samples(), dims, correlation=True)
    assert model.fitted["learners_left_out_r"] >= MIN_LEARNERS_LEFT_OUT
    by_family = scoring.fit(fit.samples(), dims, fit.families(), correlation=True)
    assert by_family.fitted["learners_left_out_r"] >= MIN_FAMILY_LEFT_OUT
    # every dimension that counts makes learners sound less native on its own
    learners = fit.learners()
    for k, w in model.weights.items():
        x = [
            (r["distances"][k], r["rating"]) for r in learners if r["distances"].get(k) is not None
        ]
        if w > 0:
            assert np.corrcoef(np.array(x).T)[0, 1] < 0, k
