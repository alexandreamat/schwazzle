"""A spectral slice: the spectrum of a short stretch of a vowel and its LPC envelope.

- FFT spectrum: how much energy there is at each frequency. In a vowel it is a row of
  narrow peaks, the harmonics of the voice (multiples of F0).
- spectral envelope: the smooth curve over those harmonics, the shape the vocal tract gives
  them. Its peaks are the formants (F1, F2, F3). It is computed by linear prediction (LPC):
  the frame is modeled as the output of an all-pole filter, whose frequency response is the
  envelope. Praat's Burg formant tracker (measure.py) is built on the same model.

A spectrogram is the spectrum over time, as an image: time across, frequency up, darker where
there is more energy. With a short window (WIDE, 5 ms) the harmonics blur into bands, the
formants; with a long one (NARROW, 40 ms) the harmonics show as separate lines, and the
lowest is the pitch (F0): a pitch track drawn over it must lie on it.

The slice's two curves are computed on the same 30 ms Hann-windowed frame at the middle of
the stretch, resampled to twice the formant ceiling and pre-emphasized (+6 dB per octave
above 50 Hz, as Praat does before formant analysis), so higher formants are not drowned by
the low ones.
"""

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth

FRAME = 0.03  # s
N_FFT = 1024
PRE_EMPHASIS_FROM = 50.0  # Hz
N_POLES_PER_KHZ = 2  # LPC order: two poles per kHz of bandwidth, plus two
WIDE, NARROW = 0.005, 0.04  # s, windows: wideband shows formants, narrowband harmonics
LOG_BOTTOM = 60.0  # Hz: the spectrogram's lowest row, on a log scale (below any voice's pitch)
STEP, BINS = 0.005, 200  # s between columns; rows in the image
DYNAMIC_RANGE = 50.0  # dB shown below each spectrogram's loudest point


@dataclass(frozen=True)
class Slice:
    time: float  # s, center of the frame
    freqs: tuple[float, ...]  # Hz
    spectrum_db: tuple[float, ...]  # FFT, dB relative to the frame's loudest bin
    envelope_db: tuple[float, ...]  # LPC envelope, same scale
    peaks: tuple[float, ...]  # Hz, envelope maxima, lowest first

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": round(self.time, 3),
            "freqs": [round(f) for f in self.freqs],
            "spectrum_db": [round(v, 1) for v in self.spectrum_db],
            "envelope_db": [round(v, 1) for v in self.envelope_db],
            "peaks": [round(f) for f in self.peaks],
        }


def spectral_slice(wav: Path, start: float, end: float, *, ceiling: float) -> Slice:
    """Spectrum and LPC envelope at the middle of [start, end] in `wav`, up to `ceiling` Hz
    (the speaker's formant ceiling)."""
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    sound = sound.resample(2 * ceiling)
    rate = sound.sampling_frequency
    mid = (start + end) / 2
    a = max(0, int(round((mid - FRAME / 2) * rate)))
    x = sound.values[0][a : a + int(round(FRAME * rate))].astype(float)
    if x.size < 32 or not np.any(x):
        raise ValueError("too little sound there to analyze")
    alpha = np.exp(-2 * np.pi * PRE_EMPHASIS_FROM / rate)
    x = np.append(x[0], x[1:] - alpha * x[:-1]) * np.hanning(x.size)

    freqs = np.fft.rfftfreq(N_FFT, 1 / rate)
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(x, N_FFT)) + 1e-12)

    order = int(2 + N_POLES_PER_KHZ * ceiling / 1000)
    coeffs, gain = _lpc(x, order)
    response = np.fft.rfft(coeffs, N_FFT)
    envelope = 20 * np.log10(gain / (np.abs(response) + 1e-12) + 1e-12)
    # The envelope's level is arbitrary; sit it on top of the harmonics.
    envelope += np.max(spectrum) - np.max(envelope)
    top = np.max(spectrum)
    keep = freqs <= ceiling
    peaks = _peaks(freqs, envelope)
    return Slice(
        float(mid),
        tuple(float(f) for f in freqs[keep]),
        tuple(float(v) for v in spectrum[keep] - top),
        tuple(float(v) for v in envelope[keep] - top),
        tuple(float(f) for f in peaks if 90 < f < ceiling - 50),
    )


def _lpc(x: np.ndarray, order: int) -> tuple[np.ndarray, float]:
    """LPC by the autocorrelation method (Levinson-Durbin): A(z) = 1 + a1 z^-1 + ... and
    the prediction error, whose square root is the filter's gain."""
    r = np.correlate(x, x, mode="full")[x.size - 1 : x.size + order]
    r[0] *= 1 + 1e-9  # a whisker of white noise keeps the recursion stable
    a = np.zeros(order + 1)
    a[0], err = 1.0, r[0]
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1 : 0 : -1])) / err
        a[1 : i + 1] = a[1 : i + 1] + k * a[i - 1 :: -1][:i]
        err *= 1 - k * k
    return a, float(np.sqrt(max(err, 1e-20)))


def _peaks(freqs: np.ndarray, envelope: np.ndarray) -> list[float]:
    """Local maxima of the envelope, refined by fitting a parabola through each."""
    out = []
    for i in range(1, envelope.size - 1):
        if envelope[i] > envelope[i - 1] and envelope[i] >= envelope[i + 1]:
            y0, y1, y2 = envelope[i - 1 : i + 2]
            shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if y0 - 2 * y1 + y2 else 0.0
            out.append(float(freqs[i] + shift * (freqs[1] - freqs[0])))
    return out


@dataclass(frozen=True)
class Spectrogram:
    """Energy in dB over time and frequency, as an image: `levels` rows of `columns` bytes,
    lowest frequency first: row i at bottom × (top / bottom)^(i / (rows − 1)) Hz on a log
    scale (bottom > 0), or centered on (i + 0.5) × top / rows Hz (bottom 0); 255 the loudest
    point, 0 DYNAMIC_RANGE dB or more below it."""

    start: float  # s, the first column's center
    step: float  # s between columns
    top: float  # Hz, the last row's frequency
    bottom: float  # Hz, the first row's on a log scale; 0: linear rows from 0
    columns: int
    rows: int
    levels: bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 4),
            "step": self.step,
            "top": self.top,
            "bottom": self.bottom,
            "columns": self.columns,
            "rows": self.rows,
            "levels": base64.b64encode(self.levels).decode("ascii"),
        }


def spectrogram(path: Path, *, top: float, window: float, bottom: float = 0.0) -> Spectrogram:
    """`path`'s spectrogram up to `top` Hz with a Gaussian window of `window` s (Praat's,
    pre-emphasized as for formants, so the higher ones show), BINS rows, a column per STEP:
    from `bottom` on a log scale, or from 0 on a linear one (bottom 0)."""
    sound = parselmouth.Sound(str(path))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    sound = sound.copy()
    sound.pre_emphasize(PRE_EMPHASIS_FROM)
    spec = sound.to_spectrogram(
        window_length=window,
        maximum_frequency=top,
        time_step=STEP,
        frequency_step=min(top / BINS, 10.0),
    )
    # Praat picks its own frequency step (at least the one asked for): resample its rows onto
    # BINS rows from 0 to `top`
    ys, power = np.asarray(spec.ys()), np.asarray(spec.values)  # frequency x time
    rows = np.geomspace(bottom, top, BINS) if bottom > 0 else (np.arange(BINS) + 0.5) * top / BINS
    db = 10 * np.log10(np.maximum(power, 1e-20))
    db = np.stack([np.interp(rows, ys, column) for column in db.T], axis=1)
    level = np.clip((db - (db.max() - DYNAMIC_RANGE)) / DYNAMIC_RANGE, 0, 1)
    image = np.round(level * 255).astype(np.uint8)
    return Spectrogram(
        float(spec.xs()[0]), STEP, top, bottom, image.shape[1], image.shape[0], image.tobytes()
    )
