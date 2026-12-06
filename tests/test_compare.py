from dataclasses import replace

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.align import read_textgrid
from schwazzle.compare import MISSING, compare
from schwazzle.measure import Analysis, analyze


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def test_same_recording_has_no_notes(sample: Analysis) -> None:
    c = compare(sample, sample)
    assert len(c.pairs) == len(sample.phones)
    assert all(p.ref is p.you or p.ref == p.you for p in c.pairs)
    assert not c.top()
    assert all(p.duration_ratio == pytest.approx(1) for p in c.pairs)


def test_detects_a_long_sound_and_a_shifted_vowel(sample: Analysis) -> None:
    phones = list(sample.phones)
    i = next(k for k, p in enumerate(phones) if p.word == "see" and p.phone == "IY1")
    ee = phones[i]
    assert ee.formants_z is not None
    phones[i] = replace(
        ee, end=ee.end + 0.15, formants_z=(ee.formants_z[0] + 1.5, *ee.formants_z[1:])
    )
    c = compare(sample, replace(sample, phones=tuple(phones)))
    worst = c.top()[0]
    assert (worst.word, worst.phone) == ("see", "IY1")
    assert any(n.startswith("duration ×") for n in worst.notes)
    assert any(n.startswith("vowel quality differs") for n in worst.notes)
    row = c.to_dict()["pairs"][c.pairs.index(worst)]
    assert row["ipa"] == "i" and row["example"] == "fleece"


def test_missing_phone_is_reported(sample: Analysis) -> None:
    fewer = replace(sample, phones=tuple(p for p in sample.phones if p.word != "the"))
    c = compare(sample, fewer)
    assert sum(MISSING in p.notes for p in c.pairs) == 2  # DH AH0
