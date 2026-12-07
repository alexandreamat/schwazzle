from dataclasses import replace
from pathlib import Path

import numpy as np
import parselmouth
import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.compare import Comparison, compare
from schwazzle.measure import Analysis, analyze
from schwazzle.resynth import TAIL, VowelShift, correct, shift_formants, time_map

type Sample = tuple[Analysis, Comparison]


@pytest.fixture(scope="module")
def sample() -> Sample:
    a = analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID), accent=load())
    return a, compare(a, a, load())


def test_time_map_follows_paired_sounds(sample: Sample) -> None:
    a, c = sample
    to_you = time_map(c, 4.0, 4.0)
    p = a.phones[5]
    assert to_you(p.start) == pytest.approx(p.start) and to_you(2.0) == pytest.approx(2.0)


@pytest.mark.parametrize(
    "fixes", [(), ("duration",), ("intonation",), ("vowels",), ("duration", "intonation", "vowels")]
)
def test_correcting_toward_itself_changes_little(
    sample: Sample, tmp_path: Path, fixes: tuple[str, ...]
) -> None:
    a, c = sample
    dst = tmp_path / "out.wav"
    correct(SAMPLE_WAV, a, a, c, fixes, dst)
    out = parselmouth.Sound(str(dst))
    assert out.duration == pytest.approx(parselmouth.Sound(str(SAMPLE_WAV)).duration, abs=0.02)
    assert abs(out.values).max() <= 1.0


def test_unknown_fix(sample: Sample, tmp_path: Path) -> None:
    a, c = sample
    with pytest.raises(ValueError, match="unknown correction"):
        correct(SAMPLE_WAV, a, a, c, ["voicing"], tmp_path / "x.wav")


def test_correction_only_within_spans(sample: Sample, tmp_path: Path) -> None:
    """The reference holds "always" longer: corrected only where asked."""
    a, _ = sample
    word = [p for p in a.phones if p.word == "always"]
    longer = tuple(
        replace(p, end=p.start + 2 * p.duration) if p.word == "always" else p for p in a.phones
    )
    ref = replace(a, phones=longer)
    c = compare(ref, a, load())
    span = (word[0].start, word[-1].end)
    lengths = {}
    for name, spans in (("inside", [span]), ("outside", [(span[1] + 0.5, span[1] + 0.6)])):
        dst = tmp_path / f"{name}.wav"
        correct(SAMPLE_WAV, a, ref, c, ["duration"], dst, spans)
        lengths[name] = parselmouth.Sound(str(dst)).duration
    original = parselmouth.Sound(str(SAMPLE_WAV)).duration
    assert lengths["outside"] == pytest.approx(original, abs=0.03)
    assert lengths["inside"] > original + 0.15


def test_vowels_unchanged_without_a_shift(sample: Sample) -> None:
    a, _ = sample
    x = parselmouth.Sound(str(SAMPLE_WAV)).values[0]
    same = [
        VowelShift(
            p.start,
            p.end,
            ((p.formants[0], p.formants[1]),) * 2,
            ((p.formants[0], p.formants[1]),) * 2,
        )
        for p in a.phones
        if p.formants
    ]
    assert np.allclose(shift_formants(x, 16000, same, a.settings.formant_ceiling), x, atol=1e-9)


def test_vowels_moved(sample: Sample, tmp_path: Path) -> None:
    """F1 up a fifth, F2 down a sixth in every vowel: measured again, they moved about that
    much; outside the vowels (and the ringing after them), the same samples."""
    a, _ = sample
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x = sound.values[0]
    shifts = []
    for p in a.phones:
        if p.formants:
            f = (p.formants[0], p.formants[1])
            shifts.append(VowelShift(p.start, p.end, (f, f), ((1.2 * f[0], 0.85 * f[1]),) * 2))
    y = shift_formants(x, 16000, shifts, a.settings.formant_ceiling)
    dst = tmp_path / "moved.wav"
    parselmouth.Sound(y, 16000).save(str(dst), "WAV")
    b = analyze(
        dst,
        read_textgrid(SAMPLE_TEXTGRID),
        accent=load(),
        formant_ceiling=a.settings.formant_ceiling,
    )
    ratios = np.array(
        [
            (q.formants[0] / p.formants[0], q.formants[1] / p.formants[1])
            for p, q in zip(a.phones, b.phones, strict=True)
            if p.formants and q.formants and p.duration > 0.06
        ]
    )
    assert np.median(ratios[:, 0]) == pytest.approx(1.2, abs=0.06)
    assert np.median(ratios[:, 1]) == pytest.approx(0.85, abs=0.04)
    t = np.arange(len(x)) / 16000
    touched = np.zeros(len(x), bool)
    for v in shifts:
        touched |= (t >= v.start - 0.01) & (t <= v.end + TAIL + 0.01)
    assert np.allclose(y[~touched], x[~touched], atol=1e-9)
