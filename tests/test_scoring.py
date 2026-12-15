import numpy as np

from schwazzle import scoring


def test_score_curve() -> None:
    m = scoring.Model({"a": 1.0}, {"a": 1.0}, 2.0, {"a": 0.1})
    assert m.score(0) == 100
    assert m.score(1) == 50
    assert m.score(0.5) > m.score(1) > m.score(2)


def test_fit_ranks_like_the_targets() -> None:
    rng = np.random.default_rng(1)
    samples: list[scoring.Sample] = [
        (f"n{i}", {"a": abs(rng.normal(0, 0.2)), "b": abs(rng.normal(0, 0.2))}, 95.0, True)
        for i in range(20)
    ]
    for i in range(80):
        a, b = rng.uniform(0, 2, 2)
        target = 100 / (1 + (1.5 * a + 0.1 * b) ** 2) + rng.normal(0, 3)
        samples.append((f"l{i}", {"a": a, "b": b}, target, False))
    m = scoring.fit(samples, ["a", "b"])
    assert m.weights["a"] > m.weights["b"]
    assert m.fitted["learners_left_out_r"] > 0.8
    by_half = scoring.fit(
        samples, ["a", "b"], {s[0]: s[0][0] + str(int(s[0][1:]) % 2) for s in samples}
    )
    assert by_half.fitted["folds"] == 4
