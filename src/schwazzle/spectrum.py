"""A spectrogram: the spectrum over time, as an image: time across, frequency up, darker where
there is more energy. With a short window (WIDE, 5 ms) the harmonics blur into bands, the
formants; with a long one (NARROW, 40 ms) the harmonics show as separate lines, and the
lowest is the pitch (F0): a pitch track drawn over it must lie on it.
"""

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth

PRE_EMPHASIS_FROM = 50.0  # Hz: +6 dB per octave above it, as Praat does before formants
WIDE, NARROW = 0.005, 0.04  # s, windows: wideband shows formants, narrowband harmonics
LOG_BOTTOM = 60.0  # Hz: the spectrogram's lowest row, on a log scale (below any voice's pitch)
STEP, BINS = 0.005, 200  # s between columns; rows in the image
DYNAMIC_RANGE = 50.0  # dB shown below each spectrogram's loudest point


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
