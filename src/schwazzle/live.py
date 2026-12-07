"""Live analysis: pitch and vowel quality while you speak, for the practice screens.

The browser streams the microphone in small chunks; a `Tracker` measures each new stretch
with the same Praat algorithms as the full analysis (measure.py) and returns one `Frame`
every STEP seconds: loudness, F0, and F1/F2 as Lobanov z-scores.

Lobanov z-scores need the speaker's vowel space: the mean and spread of their F1 and F2.
A whole-text analysis takes them from that text's vowels. Live, there is no text, so they
come from a `Profile`, measured once on a short calibration list of words, one per vowel
(accent.yaml, `calibration`). The reference voice's profile comes from the same list, so
both speakers' vowels are normalised over the same vowels and land on the same chart.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import parselmouth

from schwazzle.accent import Accent
from schwazzle.measure import Analysis, Phone, default_formant_ceiling

STEP = 0.02  # s between frames
CONTEXT = 0.1  # s of earlier sound analysed with each new chunk (pitch needs a few periods)
LEVEL_WINDOW = 0.03  # s, for the loudness of a frame
MAX_BUFFER = 2.0  # s of sound kept
SMOOTH = 5  # frames: F1 and F2 are a trimmed mean of the last few voiced frames
# How close to a target (z-score distance) counts as on it, live: stricter than the 0.75 SD at
# which the full comparison notes a vowel difference, since here you are aiming for it.
ON_TARGET = 0.5
# A frame is speech if it is within this of the loudest so far, and above an absolute floor
# (the loudest so far is meaningless while there has only been room noise).
MIN_LEVEL_BELOW_PEAK, MIN_LEVEL = 30.0, -55.0  # dB; dB re full scale


@dataclass(frozen=True)
class Profile:
    """One speaker's vowel space and voice: what live z-scores and semitones are relative to."""

    mean: tuple[float, float]  # Hz, F1 and F2 over the calibration vowels
    sd: tuple[float, float]
    median_f0: float  # Hz
    formant_ceiling: float  # Hz

    def z(self, f1: float, f2: float) -> tuple[float, float]:
        return ((f1 - self.mean[0]) / self.sd[0], (f2 - self.mean[1]) / self.sd[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": [round(v, 1) for v in self.mean],
            "sd": [round(v, 1) for v in self.sd],
            "median_f0": round(self.median_f0, 1),
            "formant_ceiling": round(self.formant_ceiling),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Profile":
        mean, sd = [float(v) for v in d["mean"]], [float(v) for v in d["sd"]]
        f0, ceiling = float(d["median_f0"]), float(d["formant_ceiling"])
        ok = (
            len(mean) == len(sd) == 2
            and all(100 <= v <= 4000 for v in mean)
            and all(10 <= v <= 2000 for v in sd)
            and 40 <= f0 <= 800
            and 3000 <= ceiling <= 7000
        )
        if not ok:
            raise ValueError("that voice profile doesn't look right; calibrate again")
        return cls((mean[0], mean[1]), (sd[0], sd[1]), f0, ceiling)

    @classmethod
    def of(cls, analysis: Analysis) -> "Profile":
        """The profile of the speaker of `analysis` (a recording of the calibration words)."""
        vowels = np.array([p.formants[:2] for p in analysis.phones if p.formants is not None])
        if len(vowels) < 3:
            raise ValueError("too few vowels measured; say every word of the list, clearly")
        mean, sd = vowels.mean(axis=0), vowels.std(axis=0, ddof=1)
        f0 = analysis.median_f0
        if f0 is None:
            raise ValueError("no voice found in the recording; record again, a little closer")
        return cls(
            (float(mean[0]), float(mean[1])),
            (float(sd[0]), float(sd[1])),
            f0,
            analysis.settings.formant_ceiling,
        )


@dataclass(frozen=True)
class Frame:
    t: float  # s since the stream started
    level: float  # dB below the loudest frame so far (0 = as loud as that)
    f0: float | None  # Hz; None: unvoiced or silent
    st: float | None  # semitones from the speaker's median F0
    z: tuple[float, float] | None  # F1, F2 as z-scores (smoothed); None: no vowel here

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": round(self.t, 3),
            "level": round(self.level, 1),
            "f0": None if self.f0 is None else round(self.f0, 1),
            "st": None if self.st is None else round(self.st, 2),
            "z": None if self.z is None else [round(self.z[0], 2), round(self.z[1], 2)],
        }


class Tracker:
    """Feed it sound as it arrives; it returns the frames that sound completes."""

    def __init__(self, rate: float, profile: Profile | None = None) -> None:
        if not 8000 <= rate <= 96000:
            raise ValueError("unsupported sample rate")
        self.rate = rate
        self.profile = profile
        f0 = profile.median_f0 if profile else None
        self.pitch_floor = max(50.0, 0.6 * f0) if f0 else 75.0
        self.pitch_ceiling = min(800.0, 2.2 * f0) if f0 else 500.0
        self.formant_ceiling = profile.formant_ceiling if profile else default_formant_ceiling(f0)
        self._buf = np.zeros(0)
        self._buf_start = 0.0  # s, time of _buf[0]
        self._next = STEP  # s, time of the next frame to emit
        self._peak = -np.inf  # dB, loudest frame so far
        self._voiced_f0: list[float] = []  # for semitones without a profile
        self._recent: list[tuple[float, float]] = []  # last voiced F1, F2 (Hz)

    def feed(self, samples: np.ndarray) -> list[Frame]:
        x = np.asarray(samples, dtype=np.float64).ravel()
        self._buf = np.concatenate([self._buf, x])
        end = self._buf_start + self._buf.size / self.rate
        # The newest frame needs half a pitch window of sound after it.
        last = end - 1.5 / self.pitch_floor
        if last < self._next:
            return []
        start = max(self._buf_start, self._next - CONTEXT)
        seg = self._buf[int(round((start - self._buf_start) * self.rate)) :]
        frames = self._analyse(seg, start, last)
        self._trim(end)
        return frames

    def _analyse(self, seg: np.ndarray, start: float, last: float) -> list[Frame]:
        sound = parselmouth.Sound(seg, sampling_frequency=self.rate, start_time=start)
        pitch = sound.to_pitch_ac(
            time_step=STEP, pitch_floor=self.pitch_floor, pitch_ceiling=self.pitch_ceiling
        )
        formant = sound.to_formant_burg(
            time_step=STEP, max_number_of_formants=5, maximum_formant=self.formant_ceiling
        )
        out = []
        half = int(LEVEL_WINDOW * self.rate / 2)
        while self._next <= last:
            t = self._next
            self._next += STEP
            i = int(round((t - start) * self.rate))
            chunk = seg[max(0, i - half) : i + half]
            db = 10 * np.log10(np.mean(chunk**2) + 1e-12) if chunk.size else -120.0
            self._peak = max(self._peak, db)
            level = db - self._peak
            f0 = pitch.get_value_at_time(t)
            speech = level > -MIN_LEVEL_BELOW_PEAK and db > MIN_LEVEL
            f0v = float(f0) if speech and np.isfinite(f0) else None
            z = None
            if f0v is not None:
                self._voiced_f0.append(f0v)
                f1, f2 = formant.get_value_at_time(1, t), formant.get_value_at_time(2, t)
                if np.isfinite(f1) and np.isfinite(f2):
                    self._recent = [*self._recent[-(SMOOTH - 1) :], (float(f1), float(f2))]
                    if self.profile:
                        # the middle values only: robust to a frame where the tracker took
                        # one formant for another, without the steps a median makes
                        r = np.sort(np.array(self._recent), axis=0)
                        m = r[1:-1].mean(axis=0) if len(r) >= 3 else r.mean(axis=0)
                        z = self.profile.z(float(m[0]), float(m[1]))
            else:
                self._recent = []  # a pause: the next vowel starts afresh
            out.append(Frame(t, float(level), f0v, self._semitones(f0v), z))
        return out

    def _semitones(self, f0: float | None) -> float | None:
        if f0 is None:
            return None
        ref = self.profile.median_f0 if self.profile else float(np.median(self._voiced_f0))
        return float(12 * np.log2(f0 / ref))

    def _trim(self, end: float) -> None:
        keep = end - MAX_BUFFER
        if keep > self._buf_start:
            drop = int((keep - self._buf_start) * self.rate)
            self._buf = self._buf[drop:]
            self._buf_start += drop / self.rate


@dataclass(frozen=True)
class Target:
    """Where the reference voice puts one vowel, on the live chart."""

    ipa: str
    example: str  # a word with it
    diphthong: bool
    points: tuple[tuple[float, float], ...]  # F1, F2 z-scores: onset and offset, or one point
    start: float  # s, the example word in the reference recording
    end: float
    parts: tuple[str, ...] = ()  # a diphthong's symbol split at onset and offset: a, j

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipa": self.ipa,
            "example": self.example,
            "diphthong": self.diphthong,
            "points": [[round(a, 2), round(b, 2)] for a, b in self.points],
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "parts": list(self.parts) or [self.ipa],
        }


def targets(analysis: Analysis, accent: Accent, profile: Profile) -> tuple[Target, ...]:
    """Each vowel of `accent`, as the reference says it in its example word (a recording of
    the example words, `examples_text`), in the reference's z-scores."""
    out = []
    for info in dict.fromkeys(p for p in accent.phones.values() if p.vowel):
        for p in analysis.phones:
            if p.word.lower() != info.example.lower() or accent.phone(p.phone).ipa != info.ipa:
                continue
            if p.formants is None:
                continue
            out.append(_target(analysis, accent, profile, p))
            break
    return tuple(out)


def vowels(analysis: Analysis, accent: Accent, profile: Profile) -> tuple[Target, ...]:
    """The first of each vowel in `analysis` (e.g. your calibration recording), in the
    speaker's own z-scores; `example` is the word it was said in."""
    out: dict[str, Target] = {}
    for p in analysis.phones:
        info = accent.phone(p.phone)
        if info.vowel and p.formants is not None and info.ipa not in out:
            out[info.ipa] = _target(analysis, accent, profile, p)
    return tuple(out.values())


def _target(analysis: Analysis, accent: Accent, profile: Profile, p: Phone) -> Target:
    info = accent.phone(p.phone)
    assert p.formants is not None
    track = p.track if info.diphthong and p.track else (p.formants[:2],)
    word = [q for q in analysis.phones if q.word_index == p.word_index]
    glide = info.offglide
    split = glide and len(track) > 1 and info.ipa.endswith(glide) and len(info.ipa) > len(glide)
    parts = (info.ipa[: -len(glide)], glide) if split and glide else (info.ipa,)
    return Target(
        info.ipa,
        p.word.lower(),
        info.diphthong,
        tuple(profile.z(f1, f2) for f1, f2 in track),
        word[0].start,
        word[-1].end,
        parts,
    )


def examples_text(accent: Accent) -> str:
    """The example words of the accent's vowels, as one text for the reference voice."""
    words = dict.fromkeys(p.example for p in accent.phones.values() if p.vowel and p.example)
    return ", ".join(words)
