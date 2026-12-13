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
    assert (
        d["formants"] == 0
        and d["vowels"] is None
        and d["rhythm"] == 0
        and d["intonation"] == 0
        and d["pace"] == 0
    )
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
    assert d["formants"] is not None and d["formants"] > 0
    assert d["pace"] == pytest.approx(0.585, abs=0.01)  # log2(1.5)
    assert d["rhythm"] == pytest.approx(0, abs=0.01)  # evenly slower: same rhythm


def test_one_sound_always_wrong_counts_fully(sample: Analysis) -> None:
    c = compare(sample, sample)
    consonants = [p for p in c.pairs if p.ref and not c.accent.is_vowel(p.ref.phone)]
    base = c.accent.base
    counts: dict[str, int] = {}
    for p in consonants:
        counts[base(p.ref.phone)] = counts.get(base(p.ref.phone), 0) + 1  # type: ignore[union-attr]
    sound = max(counts, key=lambda k: counts[k])
    assert counts[sound] >= distance.MIN_TOKENS
    pairs = tuple(
        replace(p, checked=True, codes=("substituted",) if base(p.ref.phone) == sound else ())
        if p.ref and not c.accent.is_vowel(p.ref.phone)
        else p
        for p in c.pairs
    )
    d = distance.measure(replace(c, pairs=pairs))
    assert d["consonants"] == 1.0  # every token of that sound, though few of all consonants
    assert d["dropped"] == 0.0


def test_flat_stress_and_inverted_melody(sample: Analysis) -> None:
    """Every vowel the same length: the stress contrast is lost; pitch turned upside down:
    the melody runs against the model's."""
    phones = list(sample.phones)
    is_vowel = compare(sample, sample).accent.is_vowel
    vowel = {i for i, p in enumerate(phones) if is_vowel(p.phone)}
    t, flat = 0.0, []
    for i, p in enumerate(phones):
        length = 0.1 if i in vowel else p.duration
        f0 = 40000 / p.f0 if p.f0 else None  # mirrored around 200 Hz
        flat.append(replace(p, start=t, end=t + length, f0=f0))
        t += length
    d = distance.measure(compare(sample, replace(sample, phones=tuple(flat))))
    assert d["contrast"] is not None and d["contrast"] > 0.2
    assert d["intonation"] is not None and d["intonation"] > 1
    assert distance.measure(compare(sample, sample))["intonation"] == 0
