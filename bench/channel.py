"""Random recording setups: how a clean recording would sound recorded on some device, in
some room, with some noise, through some codec, at some level. Each is drawn from a seed,
so any trial can be made again exactly.

- device: the microphone's response (what it loses below and above, where it lifts);
- room: echoes fading at RT60 (seconds to fade by 60 dB) and how loud the voice is over them
  (DRR, direct-to-reverberant ratio: high close to the mouth, low across a room);
- noise: steady (a fridge's hum, a fan), slowly swelling (a street) or other voices (a café),
  at SNR dB below the voice;
- codec: what the browser's recorder writes (AAC on iPhones, Opus elsewhere) at a bitrate;
- peak: the loudest moment, as a share of full scale; above 1 it is clipped.

The browser's own noise suppression, echo cancellation and gain control are off (live.js),
so none of them is simulated.
"""

import math
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth
from scipy.signal import butter, fftconvolve, sosfilt

from schwazzle import audio

RATE = 48000

# high-pass Hz, low-pass Hz (None: none), lifts (low Hz, high Hz, gain as a share)
DEVICES: dict[str, tuple[float, float | None, tuple[tuple[float, float, float], ...]]] = {
    "studio": (20.0, None, ()),
    "iphone": (100.0, 10000.0, ((2000.0, 5000.0, 0.4),)),
    "android": (200.0, 7000.0, ((1500.0, 3500.0, 0.8),)),
    "laptop": (250.0, 8000.0, ((3000.0, 6000.0, 0.5),)),
    "earbuds": (150.0, 6500.0, ((1000.0, 3000.0, 0.5),)),
}
NOISES = ("none", "hum", "fan", "street", "babble")
CODECS = ("wav", "aac-32k", "aac-64k", "aac-128k", "opus-24k", "opus-48k")


@dataclass(frozen=True)
class Channel:
    device: str
    rt60: float  # s
    drr: float  # dB; inf: no room
    noise: str
    snr: float  # dB; inf: no noise
    codec: str
    peak: float  # share of full scale; above 1, clipped

    def to_dict(self) -> dict[str, Any]:
        return {k: (None if isinstance(v, float) and math.isinf(v) else v)
                for k, v in asdict(self).items()}  # fmt: skip

    def describe(self) -> str:
        room = (
            "no room" if math.isinf(self.drr) else f"RT60 {self.rt60:.2f} s, DRR {self.drr:+.0f} dB"
        )
        noise = "no noise" if self.noise == "none" else f"{self.noise} at {self.snr:.0f} dB SNR"
        return f"{self.device}, {room}, {noise}, {self.codec}, peak {self.peak:.2f}"

    @property
    def tier(self) -> str:
        """good: what a phone in a quiet room gives; bad: what no one could judge an accent
        through (loud noise, heavy echo, clipping); fair: in between."""
        if self.snr < 10 or self.drr < -3 or self.peak > 2.5:
            return "bad"
        if self.snr >= 25 and self.drr >= 6 and self.peak <= 1.0:
            return "good"
        return "fair"


CLEAN = Channel("studio", 0.0, math.inf, "none", math.inf, "wav", 0.5)


def random_channel(rng: np.random.Generator) -> Channel:
    device = str(rng.choice(list(DEVICES)[1:]))
    # earbuds sit by the mouth: little room; a laptop sits further away than a phone
    drr = float(rng.uniform(12, 20) if device == "earbuds" else rng.uniform(-4, 14))
    if device == "laptop":
        drr -= 4
    noise = str(rng.choice(NOISES))
    return Channel(
        device=device,
        rt60=float(rng.uniform(0.2, 0.8)),
        drr=drr,
        noise=noise,
        snr=math.inf if noise == "none" else float(rng.uniform(5, 40)),
        codec=str(rng.choice(CODECS[1:])),
        peak=float(np.exp(rng.uniform(np.log(0.05), np.log(4.0)))),
    )


def apply(src: Path, dst: Path, channel: Channel, seed: int, babble: Sequence[Path] = ()) -> None:
    """Write to `dst` (16 kHz wav, as the server stores it) `src` recorded through `channel`.
    `babble`: other people's recordings, for the café noise."""
    rng = np.random.default_rng(seed)
    x = parselmouth.Sound(str(src)).resample(RATE).values[0]
    x = x / (np.abs(x).max() + 1e-9)
    y = _room(x, channel, rng)
    y = _device(y, channel.device)
    if channel.noise != "none":
        noise = _noise(channel.noise, y.size, rng, babble)
        noise = _device(noise, channel.device)
        speech = y[np.abs(y) > 0.05 * np.abs(y).max()]
        y = y + noise * np.sqrt(np.mean(speech**2) / np.mean(noise**2)) * 10 ** (-channel.snr / 20)
    y = np.clip(y * channel.peak / np.abs(y).max(), -1.0, 1.0)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp, "in.wav")
        parselmouth.Sound(y, RATE).save(str(wav), "WAV")
        if channel.codec == "wav":
            audio.to_wav(wav, dst)
            return
        codec, rate = channel.codec.split("-")
        coded = Path(tmp, "in.m4a" if codec == "aac" else "in.webm")
        args = ["-c:a", "aac"] if codec == "aac" else ["-c:a", "libopus"]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", *args]
        subprocess.run([*cmd, "-b:a", rate, str(coded)], check=True)
        audio.to_wav(coded, dst)


def _room(x: np.ndarray, c: Channel, rng: np.random.Generator) -> np.ndarray:
    if math.isinf(c.drr):
        return x
    n = int(c.rt60 * RATE)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)  # -60 dB at RT60
    tail[: int(0.003 * RATE)] = 0  # the first echo comes a few ms after the direct sound
    tail *= np.sqrt(10 ** (-c.drr / 10) / np.sum(tail**2))
    return np.asarray(fftconvolve(x, np.concatenate([[1.0], tail]))[: x.size], dtype=float)


def _device(y: np.ndarray, device: str) -> np.ndarray:
    low, high, lifts = DEVICES[device]
    y = _sos(butter(2, low, "highpass", fs=RATE, output="sos"), y)
    if high:
        y = _sos(butter(4, high, "lowpass", fs=RATE, output="sos"), y)
    for a, b, gain in lifts:
        y = y + gain * _sos(butter(2, [a, b], "bandpass", fs=RATE, output="sos"), y)
    return y


def _noise(kind: str, n: int, rng: np.random.Generator, babble: Sequence[Path]) -> np.ndarray:
    white = rng.standard_normal(n)
    if kind == "hum":  # a fridge, an air conditioner: mostly low
        return _sos(butter(1, 300, "lowpass", fs=RATE, output="sos"), white) + 0.05 * white
    if kind == "fan":  # broadband, falling with frequency
        return _sos(butter(1, 1000, "lowpass", fs=RATE, output="sos"), white) + 0.2 * white
    if kind == "street":  # traffic: low, swelling and fading over seconds
        low = _sos(butter(2, 800, "lowpass", fs=RATE, output="sos"), white)
        t = np.arange(n) / RATE
        swell = 1 + 0.8 * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t + rng.uniform(0, 6.3))
        return low * swell
    if kind == "babble":  # other voices: a few people talking at once, far off
        if not babble:
            raise ValueError("babble noise needs other recordings")
        out = np.zeros(n)
        for path in rng.choice(np.array(babble, dtype=object), size=min(5, len(babble))):
            v = parselmouth.Sound(str(path)).resample(RATE).values[0]
            v = np.tile(v, n // v.size + 1)
            start = int(rng.integers(0, v.size - n + 1))
            out += v[start : start + n] / (np.std(v) + 1e-9)
        return out
    raise ValueError(f"unknown noise: {kind}")


def _sos(sos: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.asarray(sosfilt(sos, y), dtype=float)
