"""Distances from the native model (distance.py)."""

from dataclasses import replace

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle import distance
from schwazzle.align import read_textgrid
from schwazzle.compare import compare
from schwazzle.measure import Analysis, analyze


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def test_the_model_itself_is_at_zero(sample: Analysis) -> None:
    d = distance.measure(compare(sample, sample))
    assert d["vowels"] == 0 and d["rhythm"] == 0 and d["intonation"] == 0 and d["pace"] == 0
    assert d["consonants"] is None  # no phone recognizer: can't tell
    assert set(d) == {i for i, _, _ in distance.DIMENSIONS}


def test_a_shifted_vowel_and_a_slower_take_move_away(sample: Analysis) -> None:
    phones = list(sample.phones)
    i = next(k for k, p in enumerate(phones) if p.word == "always" and p.phone == "AO1")
    z = phones[i].formants_z
    assert z is not None
    phones[i] = replace(phones[i], formants_z=(z[0] + 2.0, *z[1:]))
    slow = [replace(p, start=p.start * 1.5, end=p.end * 1.5) for p in phones]
    d = distance.measure(compare(sample, replace(sample, phones=tuple(slow))))
    assert d["vowels"] is not None and d["vowels"] > 0
    assert d["pace"] == pytest.approx(0.585, abs=0.01)  # log2(1.5)
    assert d["rhythm"] == pytest.approx(0, abs=0.01)  # evenly slower: same rhythm
