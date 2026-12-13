"""The voice bench: uv run pytest -m bench. Measures every speaker (an hour the first time,
then from the cache), writes bench/REPORT.md and bench/results.json, and checks that
Schwazzle's own measurements tell natives from learners, agree with the accent classifier,
don't find accents in natives, and hold up through a phone microphone."""

import json
from pathlib import Path

import pytest

from bench import fit, report, run
from schwazzle import american
from schwazzle.accent import load

HERE = Path(__file__).parent

# Pass marks (see REPORT.md for where things stand). The habits were tuned on these speakers,
# so AUC and Spearman are guards against getting worse, just under where they stand (0.81-0.83
# and 0.47-0.54), not the goal: the classifier separates them at 0.96-0.98. The independent
# check, on other speakers and lines, is the randomised bench (test_trials.py, TRIALS.md).
# Schwazzle separates natives from learners. Through a phone, lower: in the simulated room,
# noise and codec the vowel measurements stop telling them apart (vowels' AUC 0.50,
# diphthongs' 0.45, December 2026) and the overall score drops to 0.78.
MIN_AUC = {"clean": 0.8, "phone": 0.75}
# The headline, % American (american.py), fitted on these speakers: its correlation with the
# classifier when each speaker is predicted by a fit without them (0.65, December 2026).
MIN_AMERICAN_LEFT_OUT = 0.6
MIN_SPEARMAN = 0.45  # and orders the archive's speakers as the classifier does
MAX_NATIVE_FOUND = 1.0  # habits found per native speaker, on average
MAX_PHONE_SHIFT = 5.0  # points the phone microphone moves the median Schwazzle score


@pytest.mark.bench
def test_bench() -> None:
    accent = load()
    results = run.measure_all(accent)
    rows = report.scored(accent, results)
    m = report.metrics(rows)
    errors = len(results) - len(rows)
    (HERE / "REPORT.md").write_text(report.markdown(m, rows, errors), encoding="utf-8")
    summary = [
        {k: r[k] for k in ("speaker", "group", "language", "condition", "points", "schwazzle")}
        | {"found": r["found"]}
        for r in rows
    ]
    (HERE / "results.json").write_text(json.dumps({"metrics": m, "speakers": summary}, indent=1))
    refused = [
        f"{r['speaker']} {r['condition']}: {r['error']}"
        for r in results
        if "error" in r and r["group"] != "learner"
    ]
    assert not refused, "the app refused a native take"
    for c in run.CONDITIONS:
        assert m[c]["auc_schwazzle"] >= MIN_AUC[c], c
        assert m[c]["spearman"] >= MIN_SPEARMAN, c
        assert m[c]["native_found_mean"] <= MAX_NATIVE_FOUND, c
    assert abs(m["phone_delta"]["schwazzle"]["median"]) <= MAX_PHONE_SHIFT
    headline = american.fit(fit.samples(accent), [p.id for p in accent.parts])
    assert headline.fitted["left_out_r"] >= MIN_AMERICAN_LEFT_OUT
