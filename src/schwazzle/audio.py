"""Audio file conversion. Browsers record WebM/Opus (Chrome, Android) or MP4/AAC (Safari,
iPhone); the pipeline wants WAV, so everything goes through ffmpeg first. Every recording is
then set to the same loudness, so yours and the native voice play equally loud (a phone's
microphone records some 25 dB below the synthesized voice)."""

import logging
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from schwazzle.problem import Problem

SAMPLE_RATE = 16_000
SPEECH_LEVEL = -20.0  # dB below full scale: the loudness of speech in every recording
MAX_PEAK = -1.0  # dB: the loudest sample, so nothing clips
MAX_GAIN = 40.0  # dB: a near-silent recording is not raised into noise


class AudioError(Problem):
    pass


def to_wav(src: Path, dst: Path, rate: int = SAMPLE_RATE) -> None:
    """Decode any audio file ffmpeg understands into mono 16-bit WAV."""
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error"]
    args += ["-i", str(src), "-ac", "1", "-ar", str(rate), "-sample_fmt", "s16", str(dst)]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dst.exists():
        logging.getLogger("schwazzle").warning("ffmpeg: %s", result.stderr.strip()[-300:])
        raise AudioError(
            "UNREADABLE-AUDIO",
            "I couldn't read that recording. Record again, or upload a common audio file "
            "(such as m4a, mp3 or wav).",
        )
    level(dst)


def level(wav: Path) -> None:
    """Set a 16-bit mono WAV to speech level: the loudness of its speech (the 50 ms frames
    within 20 dB of its loudest) to SPEECH_LEVEL, its peak at most MAX_PEAK."""
    with wave.open(str(wav)) as w:
        params, x = w.getparams(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    n = params.framerate // 20
    if len(x) < n:
        return
    y = x.astype(np.float64) / 32768
    rms = np.sqrt((y[: len(y) // n * n].reshape(-1, n) ** 2).mean(axis=1))
    speech = rms[rms > rms.max() / 10]
    if not speech.size or rms.max() == 0:
        return
    gain = SPEECH_LEVEL - 20 * np.log10(np.sqrt((speech**2).mean()))
    gain = min(gain, MAX_GAIN, MAX_PEAK - 20 * np.log10(np.abs(y).max()))
    out = np.clip(np.round(y * 10 ** (gain / 20) * 32768), -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())
