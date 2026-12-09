import wave
from pathlib import Path

import numpy as np
from conftest import SAMPLE_WAV

from schwazzle import audio


def _samples(wav: Path) -> np.ndarray:
    with wave.open(str(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768


def _speech_level(x: np.ndarray) -> float:
    rms = np.sqrt((x[: len(x) // 800 * 800].reshape(-1, 800) ** 2).mean(axis=1))
    return float(20 * np.log10(np.sqrt((rms[rms > rms.max() / 10] ** 2).mean())))


def test_every_recording_comes_out_equally_loud(tmp_path: Path) -> None:
    """A quiet phone take (here 30 dB down) is raised to the same speech level as the rest."""
    loud, quiet = tmp_path / "loud.wav", tmp_path / "quiet.wav"
    audio.to_wav(SAMPLE_WAV, loud)
    with wave.open(str(loud)) as w:
        params = w.getparams()
    with wave.open(str(quiet), "wb") as w:
        w.setparams(params)
        w.writeframes((_samples(loud) * 10 ** (-30 / 20) * 32768).astype(np.int16).tobytes())
    out = tmp_path / "out.wav"
    audio.to_wav(quiet, out)
    for wav in (loud, out):
        x = _samples(wav)
        assert abs(_speech_level(x) - audio.SPEECH_LEVEL) < 0.5
        assert np.abs(x).max() <= 10 ** (audio.MAX_PEAK / 20) + 1e-3
