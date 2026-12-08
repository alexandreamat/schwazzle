from schwazzle.score import ALL, Breakdown


def test_gap_split() -> None:
    """Native 0.5 = 100. You 0.2 = 40, plain resynthesis 0.19 = 38, all three corrected
    0.19 + 0.15 = 68: of the 60 points, 30 explained, 32 left, -2 from resynthesis."""
    b = Breakdown(0.2, 0.19, {"duration": 0.05, ALL: 0.15})
    assert b.gap(0.5) == {"points": 60, "resynthesis": -2, "explained": 30, "left": 32}
    assert Breakdown(0.6, 0.6, {ALL: 0.0}).gap(0.5) is None  # more native than the native
    assert Breakdown(0.2, 0.2, {"duration": 0.1}).gap(0.5) is None  # not all measured
    d = b.to_dict(0.5)
    assert d["fix_points"] == {"duration": 10, ALL: 30}
    assert Breakdown.from_dict(d) == b
