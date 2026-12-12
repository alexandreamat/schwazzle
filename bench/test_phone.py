from pathlib import Path

import numpy as np
import parselmouth
from conftest import SAMPLE_WAV

from bench.phone import phone
from schwazzle.measure import speech_time


def test_phone_recording(tmp_path: Path) -> None:
    """Same length, 16 kHz, quieter than full scale, noise in the pauses, and the same seed
    gives the same recording."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    phone(SAMPLE_WAV, a, seed=1)
    phone(SAMPLE_WAV, b, seed=1)
    x, y = parselmouth.Sound(str(SAMPLE_WAV)), parselmouth.Sound(str(a))
    assert y.sampling_frequency == 16000
    assert abs(y.duration - x.duration) < 0.1
    assert 0.2 < np.abs(y.values).max() < 0.9
    assert np.array_equal(y.values, parselmouth.Sound(str(b)).values)
    start = y.values[0, : int(0.05 * 16000)]  # before the first word: only noise
    assert np.sqrt(np.mean(start**2)) > 1e-4


def test_phone_speech_is_heard(tmp_path: Path) -> None:
    """The app's speech detector hears about as much speech through the phone: noise and
    room echo must not make it refuse the take as too short."""
    out = tmp_path / "phone.wav"
    for seed in range(5):
        phone(SAMPLE_WAV, out, seed=seed)
        assert speech_time(out) > 0.85 * speech_time(SAMPLE_WAV)
