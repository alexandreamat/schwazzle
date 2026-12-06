import numpy as np
import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.measure import analyze
from schwazzle.spectrum import _lpc, spectral_slice


def test_lpc_recovers_a_known_filter() -> None:
    rng = np.random.default_rng(1)
    a = np.array([1.0, -1.3, 0.8])  # one resonance
    x = np.zeros(4000)
    e = rng.normal(size=4000)
    for n in range(2, 4000):
        x[n] = e[n] - a[1] * x[n - 1] - a[2] * x[n - 2]
    got, gain = _lpc(x, 2)
    assert got == pytest.approx(a, abs=0.05) and gain > 0


def test_envelope_peaks_match_praat_formants() -> None:
    a = analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID), accent=load())
    vowels = [p for p in a.phones if p.formants and p.duration > 0.08][:5]
    for p in vowels:
        s = spectral_slice(SAMPLE_WAV, p.start, p.end, ceiling=a.settings.formant_ceiling)
        assert p.formants is not None
        assert min(abs(f - p.formants[0]) for f in s.peaks) < 60  # F1
        assert min(abs(f - p.formants[1]) for f in s.peaks) < 120  # F2
        assert max(s.spectrum_db) == pytest.approx(0)
