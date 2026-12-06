"""Reference voice: Kokoro, an open text-to-speech model (Apache 2.0), run with onnxruntime.

Its files (about 350 MB) download from GitHub on first use into $SCHWAZZLE_MODELS
(default ~/.cache/schwazzle).
"""

import functools
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

MODELS_ENV = "SCHWAZZLE_MODELS"
_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
_MODEL, _VOICES = "kokoro-v1.0.onnx", "voices-v1.0.bin"


def model_dir() -> Path:
    return Path(os.environ.get(MODELS_ENV, Path.home() / ".cache" / "schwazzle"))


def synthesize(text: str, dst: Path, *, voice: str, lang: str, speed: float = 1.0) -> None:
    """Speak `text` with a Kokoro `voice` in language `lang` (e.g. "en-us"); write 16-bit
    WAV to `dst`. Voices and language come from the accent's accent.yaml."""
    samples, rate = _kokoro().create(text, voice=voice, speed=speed, lang=lang)
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    wavfile.write(dst, rate, pcm)


@functools.cache
def _kokoro() -> Any:
    from kokoro_onnx import Kokoro  # slow import; only when a reference is needed

    folder = model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name in (_MODEL, _VOICES):
        if not (folder / name).exists():
            part = folder / f"{name}.part"
            with urllib.request.urlopen(_URL + name) as r, part.open("wb") as f:
                shutil.copyfileobj(r, f)
            part.rename(folder / name)
    return Kokoro(str(folder / _MODEL), str(folder / _VOICES))
