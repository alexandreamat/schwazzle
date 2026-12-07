"""Live analysis: pitch and vowel quality while you speak, for the practice screens.

The browser streams the microphone in small chunks; a `Tracker` measures each new stretch
with the same Praat algorithms as the full analysis (measure.py) and returns one `Frame`
every STEP seconds: loudness, F0, and F1/F2 as Lobanov z-scores.

Only your voice counts: a frame has a pitch only if it is loud enough, clearly periodic
(harmonics-to-noise ratio, HNR, at least MIN_HNR: most noise, hiss and clatter is not) and
within your pitch range; it has a vowel position only if that position is one a human vowel
can have (within MAX_Z of your mean). A tone, music or another voice far from yours is left
out.

When a stretch of voice ends, `nucleus` picks out its vowel: the loud, steady middle. The
consonants around a vowel are quieter (d, r, l, n) or unvoiced (s, t), and the glides into
and out of them move fast; scoring only the nucleus keeps "dress" from being judged on its
d and r.

Lobanov z-scores need the speaker's vowel space: the mean and spread of their F1 and F2.
A whole-text analysis takes them from that text's vowels. Live, there is no text, so they
come from a `Profile`, measured once on a short calibration list of words, one per vowel
(accent.yaml, `calibration`). The reference voice's profile comes from the same list, so
both speakers' vowels are normalised over the same vowels and land on the same chart.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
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
# How close to a target (z-score distance) counts as on it, live. Two native voices (Kokoro's
# af_heart and am_michael) land in each other's circles 65% of the time at 0.5, 70% at 0.65,
# 81% at 0.75; 0.65 still keeps apart the vowels Spanish speakers merge (KIT and FLEECE are
# about 1.1 apart, LOT and STRUT 0.64).
ON_TARGET = 0.65
# A frame is speech if it is within this of the loudest so far, and above an absolute floor
# (the loudest so far is meaningless while there has only been room noise).
MIN_LEVEL_BELOW_PEAK, MIN_LEVEL = 30.0, -55.0  # dB; dB re full scale
# Voice, not noise: harmonics-to-noise ratio (dB). 95% of vowel frames in running speech are
# above 4 dB; noise with a spurious pitch is far below 0.
MIN_HNR = 5.0
# A voice has many harmonics; a whistle or a pure tone has one (which the pitch tracker can
# read as a lower pitch). At least MIN_HARMONICS of the first ten must be within HARMONIC_DB
# of the strongest.
MIN_HARMONICS, HARMONIC_DB = 3, 25.0
# A vowel position further than this (z-scores) from your mean, on F1 or F2, is no vowel of
# yours: a mistracked formant, or not a voice.
MAX_Z = 3.5
# Vowels: a stretch of voice ends after GAP frames without a vowel position (0.12 s). Its
# vowel is the run around its loudest frame within NUCLEUS_DB of it, less TRIM of it (the
# glides into and out of the consonants).
GAP = 6
NUCLEUS_DB = 6.0
# Left out of that run at its start and end: more at the start, where a voiced consonant
# (n, m, l, r) usually is, and where the smoothing (SMOOTH) still carries it over.
TRIM = (0.3, 0.1)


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
    def from_dict(cls, d: dict[str, Any]) -> Profile:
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
    def of(cls, analysis: Analysis) -> Profile:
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

    def __init__(
        self, rate: float, profile: Profile | None = None, listen: Listen | None = None
    ) -> None:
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
        self._stretch: list[tuple[Frame, tuple[float, float]]] = []  # the current stretch of
        # voice: each frame with its own (unsmoothed) F1, F2 z-scores
        self._gap = 0  # frames since its last vowel position
        self._vowels: list[Vowel] = []  # ended stretches' vowels, not yet taken
        self._listen = listen
        self._expected: Expected | None = None
        # every frame with a vowel position, with its own (unsmoothed) one: for `vowel_path`
        self.trace: list[tuple[Frame, tuple[float, float]]] = []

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
        harmonicity = sound.to_harmonicity_cc(time_step=STEP / 2, minimum_pitch=self.pitch_floor)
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
            voice = (
                speech
                and np.isfinite(f0)
                and harmonicity.get_value(t) >= MIN_HNR
                and _harmonics(seg, i, float(f0), self.rate) >= MIN_HARMONICS
            )
            f0v = float(f0) if voice else None
            z = raw = None
            if f0v is not None:
                self._voiced_f0.append(f0v)
                f1, f2 = formant.get_value_at_time(1, t), formant.get_value_at_time(2, t)
                if np.isfinite(f1) and np.isfinite(f2):
                    self._recent = [*self._recent[-(SMOOTH - 1) :], (float(f1), float(f2))]
                    if self.profile:
                        raw = self.profile.z(float(f1), float(f2))
                        # the middle values only: robust to a frame where the tracker took
                        # one formant for another, without the steps a median makes
                        r = np.sort(np.array(self._recent), axis=0)
                        m = r[1:-1].mean(axis=0) if len(r) >= 3 else r.mean(axis=0)
                        z = self.profile.z(float(m[0]), float(m[1]))
                        if max(abs(z[0]), abs(z[1])) > MAX_Z:
                            z = None
            else:
                self._recent = []  # a pause: the next vowel starts afresh
            frame = Frame(t, float(level), f0v, self._semitones(f0v), z)
            out.append(frame)
            self._follow(frame, raw)
            if z is not None:
                self.trace.append((frame, raw or z))
        return out

    def _follow(self, frame: Frame, raw: tuple[float, float] | None) -> None:
        """Group frames into stretches of voice; when one ends, keep its vowel."""
        if frame.z is not None:
            self._stretch.append((frame, raw or frame.z))
            self._gap = 0
            return
        self._gap += 1
        if self._stretch and self._gap >= GAP:
            frames = _centred(self._stretch)
            v = self._by_word(frames) if self._expected and self._listen else nucleus(frames)
            if v is not None:
                self._vowels.append(v)
            self._stretch = []

    def expect(self, expected: Expected | None) -> None:
        """Words mode (needs `listen`): judge the vowel the recogniser places; None: by sound."""
        self._expected = expected

    def _by_word(self, frames: list[Frame]) -> Vowel | None:
        assert self._expected is not None and self._listen is not None
        # the stretch with room for the consonants around it (voiceless ones have no frames)
        a = max(0, int((frames[0].t - 0.3 - self._buf_start) * self.rate))
        b = min(self._buf.size, int((frames[-1].t + 0.2 - self._buf_start) * self.rate))
        if b - a < int(0.1 * self.rate):
            return nucleus(frames)
        t0 = self._buf_start + a / self.rate
        heard = [(h, s + t0, e + t0) for h, s, e in self._listen(self._buf[a:b], self.rate)]
        return by_word(frames, heard, self._expected)

    def vowels(self) -> list[Vowel]:
        """The vowels of the stretches of voice that have ended since the last call."""
        out, self._vowels = self._vowels, []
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
class Vowel:
    """The vowel of one stretch of voice, frame by frame: found by its sound (`nucleus`), or
    in Words mode by recognising the word (`Expected`)."""

    start: float  # s
    end: float
    points: tuple[tuple[float, float], ...]  # F1, F2 z-scores; empty: no vowel found
    by: str = "sound"  # "sound" or "word"
    heard: tuple[str, ...] = ()  # Words mode: the sounds the recogniser heard
    vowel: str = ""  # Words mode: the vowel heard where the expected one should be
    expected: bool = False  # Words mode: whether that is the expected vowel

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "points": [[round(a, 2), round(b, 2)] for a, b in self.points],
            "by": self.by,
            "heard": list(self.heard),
            "vowel": self.vowel,
            "expected": self.expected,
        }


# Words mode: a phone recogniser, given 16-bit-scaled samples and their rate, returns the
# sounds it hears: symbol, start and end (s from the start of the samples).
Listen = Callable[[np.ndarray, float], Sequence[tuple[str, float, float]]]


@dataclass(frozen=True)
class Expected:
    """Words mode: which vowel of the word to judge, in the recogniser's symbols."""

    vowel: frozenset[str]  # the symbols that are the target vowel
    index: int  # which vowel of the word it is (0: the first)
    vowels: frozenset[str]  # the symbols of every vowel of the accent


def by_word(
    frames: Sequence[Frame], heard: Sequence[tuple[str, float, float]], expected: Expected
) -> Vowel:
    """The target vowel of a stretch of voice (`frames`, smoothed around each frame), placed by
    what the recogniser heard (times on the frames' clock): the heard vowel that is the
    expected one, or failing that the one in its place in the word.

    The recogniser marks each sound by a spike at one moment, not by its start and end; so the
    vowel is the loud run of frames around its spike (within NUCLEUS_DB of the loudest near
    it), kept between the spikes of the sounds before and after it, less TRIM."""
    start, end = frames[0].t, frames[-1].t
    symbols = tuple(h[0] for h in heard)
    vowels = [h for h in heard if h[0] in expected.vowels]
    right = [h for h in vowels if h[0] in expected.vowel]
    if right:
        pick = min(right, key=lambda h: abs(vowels.index(h) - expected.index))
    elif expected.index < len(vowels):
        pick = vowels[expected.index]
    elif vowels:
        pick = vowels[-1]
    else:
        return Vowel(start, end, (), "word", symbols)
    k = list(heard).index(pick)
    lo = heard[k - 1][1] if k > 0 else -np.inf
    hi = heard[k + 1][1] if k + 1 < len(heard) else np.inf
    near = [f for f in frames if f.z is not None and lo <= f.t <= hi]
    if not near:  # nothing between its neighbours: the frames nearest its spike
        near = sorted((f for f in frames if f.z is not None), key=lambda f: abs(f.t - pick[1]))
        near = sorted(near[:2], key=lambda f: f.t)
    run = _run_around(near, pick[1] + STEP)
    points = tuple(f.z for f in run if f.z is not None)
    if not points:
        return Vowel(start, end, (), "word", symbols, pick[0], pick[0] in expected.vowel)
    return Vowel(run[0].t, run[-1].t, points, "word", symbols, pick[0], pick[0] in expected.vowel)


def _run_around(frames: list[Frame], t: float) -> list[Frame]:
    """The loud run of `frames` around time `t`, less TRIM."""
    anchor = min(range(len(frames)), key=lambda i: abs(frames[i].t - t))
    near = [f.level for f in frames if abs(f.t - frames[anchor].t) <= 2 * STEP]
    floor = max(near) - NUCLEUS_DB
    i = j = anchor
    while i > 0 and frames[i - 1].level >= floor:
        i -= 1
    while j < len(frames) - 1 and frames[j + 1].level >= floor:
        j += 1
    run = frames[i : j + 1]
    a, b = int(len(run) * TRIM[0]), int(len(run) * TRIM[1])
    return run[a : len(run) - b] if len(run) - a - b >= 3 else run


def _harmonics(x: np.ndarray, i: int, f0: float, rate: float) -> int:
    """How many of the first ten harmonics of `f0` are strong (within HARMONIC_DB of the
    strongest) in the sound around sample `i` (a window of three periods, at least 40 ms)."""
    half = int(max(0.04, 3 / f0) * rate / 2)
    chunk = x[max(0, i - half) : i + half]
    if chunk.size < 16:
        return 0
    spectrum = np.abs(np.fft.rfft(chunk * np.hanning(chunk.size), 8192))
    hz = rate / 8192
    peaks = []
    for k in range(1, 11):
        if k * f0 > rate / 2 - f0:
            break
        lo, hi = int((k - 0.2) * f0 / hz), int((k + 0.2) * f0 / hz) + 1
        peaks.append(spectrum[lo:hi].max())
    if not peaks:
        return 0
    db = 20 * np.log10(np.array(peaks) + 1e-12)
    return int(np.sum(db >= db.max() - HARMONIC_DB))


def _centred(stretch: list[tuple[Frame, tuple[float, float]]]) -> list[Frame]:
    """The stretch's frames with vowel positions smoothed around each frame (the median of it
    and its neighbours) rather than over the frames before it, as live: once a stretch has
    ended there is no need to lag, and a lag carries the consonant before a vowel into it."""
    raw = np.array([r for _, r in stretch])
    out = []
    for i, (f, _) in enumerate(stretch):
        m = np.median(raw[max(0, i - 1) : i + 2], axis=0)
        out.append(Frame(f.t, f.level, f.f0, f.st, (float(m[0]), float(m[1]))))
    return out


def nucleus(frames: Sequence[Frame]) -> Vowel | None:
    """The vowel of a stretch of voice: around its loudest frame, the frames within
    NUCLEUS_DB of it, less TRIM. None if too short to judge."""
    voiced = [f for f in frames if f.z is not None]
    if len(voiced) < 3:
        return None
    levels = [f.level for f in voiced]
    peak = int(np.argmax(levels))
    floor = levels[peak] - NUCLEUS_DB
    i = j = peak
    while i > 0 and levels[i - 1] >= floor:
        i -= 1
    while j < len(voiced) - 1 and levels[j + 1] >= floor:
        j += 1
    run = voiced[i : j + 1]
    a, b = int(len(run) * TRIM[0]), int(len(run) * TRIM[1])
    if len(run) - a - b >= 3:
        run = run[a : len(run) - b]
    points = tuple(f.z for f in run if f.z is not None)
    return Vowel(run[0].t, run[-1].t, points)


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


def targets(
    analysis: Analysis, accent: Accent, profile: Profile, wav: Path | None = None
) -> tuple[Target, ...]:
    """Each vowel of `accent`, as the reference says it in its example word (a recording of
    the example words, `examples_text`), in the reference's z-scores. With the recording
    (`wav`), measured as a live try is (`measured`), so that you and the reference are
    measured the same way."""
    x, rate = samples(wav)
    out = []
    for info in dict.fromkeys(p for p in accent.phones.values() if p.vowel):
        for p in analysis.phones:
            if p.word.lower() != info.example.lower() or accent.phone(p.phone).ipa != info.ipa:
                continue
            if p.formants is None:
                continue
            out.append(_target(analysis, accent, profile, p, x, rate))
            break
    return tuple(out)


def vowels(
    analysis: Analysis, accent: Accent, profile: Profile, wav: Path | None = None
) -> tuple[Target, ...]:
    """The first of each vowel in `analysis` (e.g. your calibration recording), in the
    speaker's own z-scores; `example` is the word it was said in. With the recording, measured
    as a live try is."""
    x, rate = samples(wav)
    out: dict[str, Target] = {}
    for p in analysis.phones:
        info = accent.phone(p.phone)
        if info.vowel and p.formants is not None and info.ipa not in out:
            out[info.ipa] = _target(analysis, accent, profile, p, x, rate)
    return tuple(out.values())


def measured(
    x: np.ndarray,
    rate: float,
    profile: Profile,
    word: tuple[float, float],
    vowel: tuple[float, float],
    diphthong: bool,
) -> tuple[tuple[float, float], ...] | None:
    """A vowel (`vowel`, start and end in s, in `word`) of recording `x`, measured as a live
    try: the word tracked, the nucleus that overlaps the vowel most; its median, or for a
    diphthong the medians of its first and last quarter. None if no nucleus overlaps it."""
    a, b = max(0, int((word[0] - 0.05) * rate)), min(x.size, int((word[1] + 0.05) * rate))
    seg = np.concatenate([x[a:b], np.zeros(int(0.3 * rate))])
    tracker, found, n = Tracker(rate, profile), [], int(0.05 * rate)
    for i in range(0, seg.size, n):
        tracker.feed(seg[i : i + n])
        found += tracker.vowels()
    t0 = a / rate  # the tracker's times start at the segment

    def overlap(v: Vowel) -> float:
        return min(v.end + t0, vowel[1]) - max(v.start + t0, vowel[0])

    found = [v for v in found if overlap(v) > 0]
    if not found:
        return None
    best = max(found, key=overlap)
    # only its frames inside the vowel: the alignment knows where a loud m or l ends
    times = best.start + t0 + STEP * np.arange(len(best.points))
    inside = [z for t, z in zip(times, best.points, strict=True) if vowel[0] <= t <= vowel[1]]
    pts = np.array(inside if len(inside) >= 2 else best.points)
    if diphthong and len(pts) >= 2:
        q = max(1, round(len(pts) / 4))
        ends = (np.median(pts[:q], axis=0), np.median(pts[-q:], axis=0))
        return tuple((float(m[0]), float(m[1])) for m in ends)
    m = np.median(pts, axis=0)
    return ((float(m[0]), float(m[1])),)


def samples(wav: Path | None) -> tuple[np.ndarray, float]:
    if wav is None:
        return np.zeros(0), 0.0
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    return sound.values[0], float(sound.sampling_frequency)


def _target(
    analysis: Analysis, accent: Accent, profile: Profile, p: Phone, x: np.ndarray, rate: float
) -> Target:
    info = accent.phone(p.phone)
    assert p.formants is not None
    word = [q for q in analysis.phones if q.word_index == p.word_index]
    span, own = (word[0].start, word[-1].end), (p.start, p.end)
    got = measured(x, rate, profile, span, own, info.diphthong) if rate else None
    if got is not None:
        points = got
    else:  # no recording, or no vowel found live: the full analysis's measurement
        track = p.track if info.diphthong and p.track else (p.formants[:2],)
        points = tuple(profile.z(f1, f2) for f1, f2 in track)
    glide = info.offglide
    split = glide and len(points) > 1 and info.ipa.endswith(glide) and len(info.ipa) > len(glide)
    parts = (info.ipa[: -len(glide)], glide) if split and glide else (info.ipa,)
    return Target(
        info.ipa,
        p.word.lower(),
        info.diphthong,
        points,
        word[0].start,
        word[-1].end,
        parts,
    )


def expectations(analysis: Analysis, accent: Accent) -> dict[str, Expected]:
    """Words mode, for each vowel of `accent`: which vowel of its example word it is (from a
    recording of the example words), and the recogniser's symbols for it and for vowels."""

    def symbols(ipa: str, recognised: str) -> frozenset[str]:
        same = accent.recognizer.alternatives(recognised) if accent.recognizer else frozenset()
        return frozenset({ipa, recognised}) | same

    vowels = frozenset().union(
        *(symbols(p.ipa, p.recognised) for p in accent.phones.values() if p.vowel)
    )
    out = {}
    for info in dict.fromkeys(p for p in accent.phones.values() if p.vowel):
        word = [q for q in analysis.phones if q.word.lower() == info.example.lower()]
        if not word:
            continue
        first = [q for q in word if q.word_index == word[0].word_index]  # its first time
        in_word = [q for q in first if accent.phone(q.phone).vowel]
        index = next((i for i, q in enumerate(in_word) if accent.phone(q.phone).ipa == info.ipa), 0)
        out[info.ipa] = Expected(symbols(info.ipa, info.recognised), index, vowels)
    return out


@dataclass(frozen=True)
class PathVowel:
    ipa: str
    word: str
    start: float  # s, as aligned
    end: float
    points: tuple[tuple[float, float], ...]  # F1, F2 z-scores of its frames

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipa": self.ipa,
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "points": [[round(a, 2), round(b, 2)] for a, b in self.points],
        }


@dataclass(frozen=True)
class VowelPath:
    """A recording's way through the vowel chart: every frame with a vowel position (smoothed
    around it, as a try's vowel is), and which stretches of it are the aligned vowels. The
    consonants and glides between vowels show as the way from one to the next."""

    frames: tuple[tuple[float, float, float], ...]  # t (s), F1 z, F2 z
    vowels: tuple[PathVowel, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": [[round(t, 3), round(a, 2), round(b, 2)] for t, a, b in self.frames],
            "vowels": [v.to_dict() for v in self.vowels],
        }


def vowel_path(
    x: np.ndarray,
    rate: float,
    profile: Profile,
    vowels: Sequence[tuple[str, str, float, float]],
) -> VowelPath:
    """The path of recording `x` through the vowel chart, measured as live (with `profile`),
    with `vowels` (symbol, word, start, end in s, from the alignment) marked on it."""
    tracker, n = Tracker(rate, profile), int(0.05 * rate)
    for i in range(0, x.size, n):
        tracker.feed(x[i : i + n])
    tracker.feed(np.zeros(int(0.3 * rate)))
    runs: list[list[tuple[Frame, tuple[float, float]]]] = []
    for f, raw in tracker.trace:
        if not runs or f.t - runs[-1][-1][0].t > 1.5 * STEP:
            runs.append([])
        runs[-1].append((f, raw))
    frames = [f for run in runs for f in _centred(run)]
    marked = []
    for ipa, word, start, end in vowels:
        inside = [f for f in frames if start <= f.t <= end]
        if not inside and frames:  # a short vowel: the frame nearest its middle, if close
            mid = (start + end) / 2
            nearest = min(frames, key=lambda f: abs(f.t - mid))
            inside = [nearest] if abs(nearest.t - mid) <= 2 * STEP else []
        if inside:
            points = tuple(f.z for f in inside if f.z is not None)
            marked.append(PathVowel(ipa, word, start, end, points))
    out = tuple((f.t, f.z[0], f.z[1]) for f in frames if f.z is not None)
    return VowelPath(out, tuple(marked))


def examples_text(accent: Accent) -> str:
    """The example words of the accent's vowels, as one text for the reference voice."""
    words = dict.fromkeys(p.example for p in accent.phones.values() if p.vowel and p.example)
    return ", ".join(words)
