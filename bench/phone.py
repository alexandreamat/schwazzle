"""A clean recording made to sound as if a phone recorded it in an ordinary room, through the
page (the browser's own noise suppression and gain control are off, as live.js asks):

- the room: the voice arrives with its echoes, a small furnished room (reverberation time
  0.35 s: how long a sound takes to fade by 60 dB), the phone 30-40 cm away, read from:
  the voice 6 dB above its echoes (well inside the distance where they are equal, about
  0.8 m in such a room for a voice facing the phone);
- the microphone: little below 120 Hz, a slight lift around 3 kHz, little above 8 kHz;
- background noise: a fridge or a street through the window, pink-ish (more low than high),
  25 dB below the voice;
- the recorder: iPhone Safari's MediaRecorder writes AAC; here 64 kbit/s, 48 kHz mono.

Seeded, so the same recording always gets the same room and noise.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
from scipy.signal import butter, fftconvolve, sosfilt

from schwazzle import audio

RATE = 48000
RT60, DIRECT = 0.35, 0.8  # s; share of the voice's energy that arrives directly (6 dB)
SNR = 25.0  # dB
BITRATE = "64k"


def phone(
    src: Path,
    dst: Path,
    seed: int,
    *,
    room: bool = True,
    mic: bool = True,
    noise: bool = True,
    codec: bool = True,
) -> None:
    """Write to `dst` (16 kHz wav, as the server stores it) `src` as a phone would record it.
    Each part (room, mic, noise, codec) can be left out, to see which one a measurement
    is sensitive to."""
    rng = np.random.default_rng(seed)
    x = parselmouth.Sound(str(src)).resample(RATE).values[0]
    x = x / (np.abs(x).max() + 1e-9)
    # the room: the direct sound, then echoes fading at RT60
    n = int(RT60 * RATE)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)  # -60 dB at RT60
    tail[: int(0.003 * RATE)] = 0  # the first echo comes a few ms after the direct sound
    tail *= np.sqrt((1 - DIRECT) / DIRECT / np.sum(tail**2))
    ir = np.concatenate([[1.0], tail])
    y = fftconvolve(x, ir)[: len(x)] if room else x
    if mic:
        y = sosfilt(butter(2, 120, "highpass", fs=RATE, output="sos"), y)
        y = sosfilt(butter(4, 8000, "lowpass", fs=RATE, output="sos"), y)
        presence = sosfilt(butter(2, [2000, 4500], "bandpass", fs=RATE, output="sos"), y)
        y = y + 0.4 * presence
    # the noise: white noise through a low-pass, steady, at SNR below the speech
    hum = sosfilt(butter(1, 400, "lowpass", fs=RATE, output="sos"), rng.standard_normal(len(y)))
    hum += 0.1 * rng.standard_normal(len(y))
    if noise:
        speech = y[np.abs(y) > 0.05 * np.abs(y).max()]
        gain = np.sqrt(np.mean(speech**2) / np.mean(hum**2)) * 10 ** (-SNR / 20)
        y = y + gain * hum
    y *= 0.5 / np.abs(y).max()  # a level a phone records at, not full scale
    with tempfile.TemporaryDirectory() as tmp:
        wav, m4a = Path(tmp, "in.wav"), Path(tmp, "in.m4a")
        parselmouth.Sound(y, RATE).save(str(wav), "WAV")
        args = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1"]
        if codec:
            subprocess.run([*args, "-c:a", "aac", "-b:a", BITRATE, str(m4a)], check=True)
        audio.to_wav(m4a if codec else wav, dst)
