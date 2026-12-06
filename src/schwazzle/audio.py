"""Audio file conversion. Browsers record WebM/Opus (Chrome, Android) or MP4/AAC (Safari,
iPhone); the pipeline wants WAV, so everything goes through ffmpeg first."""

import logging
import subprocess
from pathlib import Path

import imageio_ffmpeg

SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    pass


def to_wav(src: Path, dst: Path, rate: int = SAMPLE_RATE) -> None:
    """Decode any audio file ffmpeg understands into mono 16-bit WAV."""
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-loglevel", "error"]
    args += ["-i", str(src), "-ac", "1", "-ar", str(rate), "-sample_fmt", "s16", str(dst)]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not dst.exists():
        logging.getLogger("schwazzle").warning("ffmpeg: %s", result.stderr.strip()[-300:])
        raise AudioError(
            "I couldn't read that recording. Record again, or upload a common audio file "
            "(such as m4a, mp3 or wav)."
        )
