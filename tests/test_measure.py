import numpy as np
import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.measure import Analysis, Phone, analyze, default_formant_ceiling, lobanov

is_vowel = load().is_vowel


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def find(a: Analysis, word: str, phone: str) -> Phone:
    return next(p for p in a.phones if p.word == word and p.phone == phone)


def test_settings_fit_a_low_voice(sample: Analysis) -> None:
    s = sample.settings
    assert s.formant_ceiling == 5000
    assert 70 < s.pitch_floor < 100 and 180 < s.pitch_ceiling < 250


def test_one_record_per_phone(sample: Analysis) -> None:
    assert len(sample.phones) == 38
    assert all(p.duration > 0 for p in sample.phones)


def test_vowel_formants_are_where_they_belong(sample: Analysis) -> None:
    ee = find(sample, "see", "IY1").formants  # close front: low F1, high F2
    aw = find(sample, "always", "AO1").formants  # open back: high F1, low F2
    assert ee is not None and aw is not None
    assert ee[0] < 350 and ee[1] > 2000
    assert aw[0] > 500 and aw[1] < 1200
    assert all(p.formants is None for p in sample.phones if not is_vowel(p.phone))


def test_pitch_only_where_voiced(sample: Analysis) -> None:
    s = find(sample, "see", "S")
    assert s.voicing < 0.5 and s.f0 is None
    vowels = [p for p in sample.phones if is_vowel(p.phone)]
    assert all(p.f0 is not None and 80 < p.f0 < 200 for p in vowels)


def test_loudness_at_each_pitch_frame(sample: Analysis) -> None:
    assert len(sample.loudness) == len(sample.pitch)
    assert max(sample.loudness) == 0 and min(sample.loudness) < -10


def test_lobanov_z_scores_over_vowels(sample: Analysis) -> None:
    z = np.array([p.formants_z for p in sample.phones if p.formants_z is not None])
    assert z.shape == (16, 3)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(z.std(axis=0, ddof=1), 1)


def test_lobanov_needs_two_vowels() -> None:
    one = [Phone("a", "AA1", 0, 0.1, 1.0, 100.0, 70.0, (700.0, 1200.0, 2500.0), None)]
    assert lobanov(one) == one


def test_rows_are_flat_and_rounded(sample: Analysis) -> None:
    row = sample.rows()[0]
    assert row["phone"] == "AE1" and row["dur_ms"] == 70
    assert isinstance(row["f1_hz"], float) and row["f1_hz"] == round(row["f1_hz"])
    assert sample.to_dict()["settings"]["formant_ceiling"] == 5000


@pytest.mark.parametrize(("f0", "ceiling"), [(110, 5000), (210, 5500), (None, 5500)])
def test_default_formant_ceiling(f0: float | None, ceiling: float) -> None:
    assert default_formant_ceiling(f0) == ceiling


def test_a_saved_phone_reads_back() -> None:
    a = analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))
    for p, row in zip(a.phones, a.rows(), strict=True):
        q = Phone.of_row(row)
        assert (q.phone, q.word, q.word_index) == (p.phone, p.word, p.word_index)
        assert (q.formants is None) == (p.formants is None)
        if p.formants is not None and q.formants is not None:
            assert q.formants == pytest.approx(p.formants, abs=0.5)
