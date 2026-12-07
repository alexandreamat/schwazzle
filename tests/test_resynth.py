from dataclasses import replace
from pathlib import Path

import parselmouth
import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.compare import Comparison, compare
from schwazzle.measure import Analysis, analyze
from schwazzle.resynth import correct, time_map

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


@pytest.mark.parametrize("fixes", [(), ("duration",), ("intonation",), ("duration", "intonation")])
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
        correct(SAMPLE_WAV, a, a, c, ["vowels"], tmp_path / "x.wav")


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
