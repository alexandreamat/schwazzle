"""The voice bench: uv run pytest -m bench. Measures every speaker (an hour the first time,
then from the cache), writes bench/REPORT.md and bench/results.json, and checks that
Schwazzle's own measurements tell natives from learners, agree with the accent classifier,
and don't find accents in natives."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench import fit, rated, report, run
from schwazzle import distance, scoring
from schwazzle.accent import load

HERE = Path(__file__).parent

# Pass marks (see REPORT.md for where things stand). The habits were tuned on these speakers,
# so AUC and Spearman are guards against getting worse, just under where they stand (0.81-0.83
# and 0.47-0.54), not the goal: the classifier separates them at 0.96-0.98. The independent
# check, on other speakers and lines, is the randomised bench (test_trials.py, TRIALS.md).
MIN_AUC = 0.8  # Schwazzle separates natives from learners
# The accent score (scoring.py) must rank learners as American listeners did (bench/rated.py,
# Wieling et al. 2014), each learner predicted by a fit that never saw them: by 10 random folds
# (0.80, December 2026), and with their whole language family left out (0.80). For scale, the
# best published hand-built measure on these speakers reached 0.77-0.81.
MIN_LEARNERS_LEFT_OUT = 0.70
MIN_FAMILY_LEFT_OUT = 0.65
MIN_SPEARMAN = 0.45  # and orders the archive's speakers as the classifier does
MAX_NATIVE_FOUND = 1.0  # habits found per native speaker, on average


@pytest.mark.bench
def test_bench() -> None:
    accent = load()
    results = run.measure_all(accent)
    rows = report.scored(accent, results)
    m = report.metrics(rows)
    errors = len(results) - len(rows)
    (HERE / "REPORT.md").write_text(report.markdown(m, rows, errors), encoding="utf-8")
    summary = [
        {k: r[k] for k in ("speaker", "group", "language", "points", "schwazzle")}
        | {"found": r["found"]}
        for r in rows
    ]
    (HERE / "results.json").write_text(json.dumps({"metrics": m, "speakers": summary}, indent=1))
    refused = [
        f"{r['speaker']}: {r['error']}" for r in results if "error" in r and r["group"] != "learner"
    ]
    assert not refused, "the app refused a native take"
    assert m["auc_schwazzle"] >= MIN_AUC
    assert m["spearman"] >= MIN_SPEARMAN
    assert m["native_found_mean"] <= MAX_NATIVE_FOUND
    rated.measure_all(accent, progress=lambda s: None)
    dims = [d.id for d in distance.DIMENSIONS]
    model = scoring.fit(fit.samples(), dims)
    assert model.fitted["learners_left_out_r"] >= MIN_LEARNERS_LEFT_OUT
    by_family = scoring.fit(fit.samples(), dims, fit.families())
    assert by_family.fitted["learners_left_out_r"] >= MIN_FAMILY_LEFT_OUT
    # every dimension that counts makes learners sound less native on its own
    learners = fit.learners()
    for k, w in model.weights.items():
        x = [
            (r["distances"][k], r["rating"]) for r in learners if r["distances"].get(k) is not None
        ]
        if w > 0:
            assert np.corrcoef(np.array(x).T)[0, 1] < 0, k
