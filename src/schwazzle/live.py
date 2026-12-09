"""Live practice: vowels and pitch, two ways.

Real time (streaming): the browser streams the microphone in small chunks; a `Tracker`
measures each new bit with the same algorithms as the full analysis (measure.py) and
returns one `Frame` every STEP seconds: loudness, F0, and F1/F2 as Lobanov z-scores. Nothing
is decided from them: the page just draws them.

Batch (record, then analyze): one word is recorded, the aligner finds its sounds, and the
vowel's formants are measured over its span (`word_vowel`), as for the reference's targets.

Only your voice counts live: a frame has a pitch only if it is loud enough, clearly periodic
(harmonics-to-noise ratio, HNR, at least MIN_HNR: most noise, hiss and clatter is not) and has
the many harmonics of a voice (a whistle or a tone has one); it has a vowel position only if
that position is one a human vowel can have (within MAX_Z of your mean).

Lobanov z-scores need the speaker's vowel space: the mean and spread of their F1 and F2.
A whole-text analysis takes them from that text's vowels. Live, there is no text, so they
come from a `Profile`: a reference voice's, measured on a short list of words, one per vowel
(accent.yaml, `calibration`). Each voice of the panel (accent.yaml, tts `panel`: every voice
the text-to-speech has for the accent) says them, is placed with its own profile, and the
vowel targets are where the panel agrees (`consensus`): one set for everyone, whichever voice
plays the examples. Your voice is placed with the profile of the panel voice nearest yours: a
lower voice has every resonance lower, and against a higher voice's profile all its vowels
land off target (the owner's FLEECE: none of 218 frames in its circle against the female
voice, 88 of 239 against the male one). Given every panel voice's profile, a Tracker picks
that voice itself (`nearest_voice`) after PICK_VOICE seconds of your voice. Until then it
places your vowels with the profile it was given (the voice last used), the pitch searched
over the whole human range: dots from the first word, even in a room too noisy to pick a
voice at all.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import parselmouth

from schwazzle.accent import Accent, PhoneInfo
from schwazzle.measure import Analysis, Phone, default_formant_ceiling, formants

Points = tuple[tuple[float, float], ...]  # F1, F2 z-scores: a vowel's middle, or onset and offset

STEP = 0.02  # s between frames
CONTEXT = 0.1  # s of earlier sound analyzed with each new chunk (pitch needs a few periods)
LEVEL_WINDOW = 0.03  # s, for the loudness of a frame
# Choosing the reference voice nearest yours: after PICK_VOICE seconds of your voice, counted
# only in unbroken runs of at least PICK_RUN frames (a room's noise passes as voice for a frame
# or two at a time, often far higher: 450-495 Hz in the owner's).
PICK_VOICE, PICK_RUN = 0.5, 3
# frames: F1 and F2 are the median of the last few voiced frames, so one frame the formant
# tracker misread does not move the dot
SMOOTH = 5
# Times each reference voice says the calibration words, in different orders (`calibration_takes`).
CALIBRATION_TAKES = 3
# How close to a target (z-score distance) counts as on it. Two native voices (Kokoro's
# af_heart and am_michael) land in each other's circles 65% of the time at 0.5, 70% at 0.65,
# 81% at 0.75; 0.65 still keeps apart the vowels Spanish speakers merge (KIT and FLEECE are
# about 1.1 apart, LOT and STRUT 0.64).
ON_TARGET = 0.65
# A frame can be voice if it is within this of the loudest so far. No absolute level: a quiet
# microphone (the owner's peaks at -60 to -30 dB re full scale) is still a voice.
MIN_LEVEL_BELOW_PEAK = 30.0  # dB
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
            raise ValueError("that voice profile doesn't look right")
        return cls((mean[0], mean[1]), (sd[0], sd[1]), f0, ceiling)

    @classmethod
    def of(cls, analysis: Analysis) -> Profile:
        """The profile of the speaker of `analysis` (a recording of the profile words)."""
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
        self,
        rate: float,
        profile: Profile | None = None,
        voices: Mapping[str, Profile] | None = None,
    ) -> None:
        """`profile`: the reference voice to place yours with; `voices`: every reference
        voice's profile, to switch to the one nearest yours (`voice`) once you've spoken."""
        if not 8000 <= rate <= 96000:
            raise ValueError("unsupported sample rate")
        self.rate = rate
        self.voices = dict(voices or {})
        self.voice: str | None = None
        self._use(profile, picking=bool(self.voices))
        self._buf = np.zeros(0)
        self._buf_start = 0.0  # s, time of _buf[0]
        self._next = STEP  # s, time of the next frame to emit
        self._peak = -np.inf  # dB, loudest frame so far
        self._voiced_f0: list[float] = []  # for semitones without a profile
        self._recent: list[tuple[float, float]] = []  # the last voiced F1, F2 (Hz)
        self._run: list[float] = []  # F0 of the current run of voice (Hz)
        self._heard: list[float] = []  # F0 in runs of at least PICK_RUN frames, to pick a voice

    def _use(self, profile: Profile | None, picking: bool = False) -> None:
        self.profile = profile
        # while picking a voice, hear any pitch: yours may be far from this profile's
        f0 = profile.median_f0 if profile and not picking else None
        self.pitch_floor = max(50.0, 0.6 * f0) if f0 else 75.0
        self.pitch_ceiling = min(800.0, 2.2 * f0) if f0 else 500.0
        self.formant_ceiling = profile.formant_ceiling if profile else default_formant_ceiling(f0)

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
        frames = self._analyze(seg, start, last)
        # keep only what the next frames need
        drop = int((self._next - 2 * CONTEXT - self._buf_start) * self.rate)
        if drop > 0:
            self._buf = self._buf[drop:]
            self._buf_start += drop / self.rate
        return frames

    def _analyze(self, seg: np.ndarray, start: float, last: float) -> list[Frame]:
        sound = parselmouth.Sound(seg, sampling_frequency=self.rate, start_time=start)
        pitch = sound.to_pitch_ac(
            time_step=STEP, pitch_floor=self.pitch_floor, pitch_ceiling=self.pitch_ceiling
        )
        formant = formants(sound, self.formant_ceiling, pitch)  # every 5 ms: steadier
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
            voice = (
                level > -MIN_LEVEL_BELOW_PEAK
                and np.isfinite(f0)
                and harmonicity.get_value(t) >= MIN_HNR
                and _harmonics(seg, i, float(f0), self.rate) >= MIN_HARMONICS
            )
            f0v = float(f0) if voice else None
            z = None
            if f0v is None:
                self._recent = []  # a pause: the next vowel starts afresh
                self._run = []
            else:
                self._voiced_f0.append(f0v)
                if self.voices and self.voice is None:
                    self._pick(f0v)
                f1, f2 = formant.get_value_at_time(1, t), formant.get_value_at_time(2, t)
                if self.profile and np.isfinite(f1) and np.isfinite(f2):
                    self._recent = [*self._recent[-(SMOOTH - 1) :], (float(f1), float(f2))]
                    m = np.median(self._recent, axis=0)
                    z = _bounded(self.profile.z(float(m[0]), float(m[1])))
            out.append(Frame(t, float(level), f0v, self._semitones(f0v), z))
        return out

    def _pick(self, f0: float) -> None:
        self._run.append(f0)
        if len(self._run) == PICK_RUN:
            self._heard += self._run
        elif len(self._run) > PICK_RUN:
            self._heard.append(f0)
        if len(self._heard) * STEP >= PICK_VOICE:
            self.voice = nearest_voice(self.voices, float(np.median(self._heard)))
            self._use(self.voices[self.voice])

    def _semitones(self, f0: float | None) -> float | None:
        if f0 is None:
            return None
        ref = self.profile.median_f0 if self.profile else float(np.median(self._voiced_f0))
        return float(12 * np.log2(f0 / ref))


def nearest_voice(voices: Mapping[str, Profile], f0: float) -> str:
    """The voice whose median pitch is nearest `f0` (Hz), in semitones."""
    return min(voices, key=lambda v: abs(math.log2(f0 / voices[v].median_f0)))


def _bounded(z: tuple[float, float]) -> tuple[float, float] | None:
    return z if max(abs(z[0]), abs(z[1])) <= MAX_Z else None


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


@dataclass(frozen=True)
class Target:
    """Where the reference voices agree to put one vowel, on the live chart (`consensus`)."""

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


def calibration_takes(accent: Accent) -> tuple[str, ...]:
    """The calibration words (accent.yaml) in CALIBRATION_TAKES orders, the first as written:
    a word said in different places of a list comes out a little different each time."""
    words = [w.strip() for w in accent.calibration.split(",")]
    takes = [", ".join(words)]
    for k in range(1, CALIBRATION_TAKES):
        w = words[:]
        random.Random(k).shuffle(w)
        takes.append(", ".join(w))
    return tuple(takes)


def vowel_places(
    takes: Sequence[Analysis],
    words: Mapping[str, Analysis],
    accent: Accent,
    profile: Profile,
) -> dict[str, Points]:
    """Where one reference voice says each vowel of `accent`, in its own z-scores: the median
    over its tokens in `takes` (recordings of `calibration_takes`) or, for a vowel not among
    them, in `words` (by IPA, a recording of the vowel's `target_words`). Each point (a
    diphthong's onset, offset) on its own."""
    out = {}
    for info in dict.fromkeys(p for p in accent.phones.values() if p.vowel):
        tokens = _tokens(takes, accent, profile, info.ipa)
        if not tokens and info.ipa in words:
            tokens = _tokens((words[info.ipa],), accent, profile, info.ipa)
        size = max((len(t) for t in tokens), default=0)
        tokens = [t for t in tokens if len(t) == size]  # a diphthong too short to track: out
        if tokens:
            median = np.median(np.array(tokens), axis=0)  # tokens x points x (F1, F2)
            out[info.ipa] = tuple((float(a), float(b)) for a, b in median)
    return out


def consensus(
    voices: Sequence[Mapping[str, Points]], apart: Sequence[Sequence[str]] = ()
) -> dict[str, Points]:
    """Each vowel where the reference voices agree to put it: the median over the voices
    (`vowel_places`), each placed in its own vowel space, so no one voice's way of saying it
    (or a misread formant) moves it. `apart`: groups of vowels (IPA) the accent keeps apart
    though many speakers merge them (accent.yaml, mergers): a voice that says two of a group
    within ON_TARGET of each other doesn't count for them, unless every voice does."""
    out = {}
    for ipa in dict.fromkeys(k for v in voices for k in v):
        median = np.median(np.array(_agreeing(voices, ipa, apart)), axis=0)
        out[ipa] = tuple((float(a), float(b)) for a, b in median)
    return out


def _agreeing(
    voices: Sequence[Mapping[str, Points]], ipa: str, apart: Sequence[Sequence[str]]
) -> list[Points]:
    """The places of vowel `ipa` that count for its consensus (see `consensus`)."""
    group = next((g for g in apart if ipa in g), ())
    having = [v for v in voices if ipa in v]
    pts = [v[ipa] for v in having if not _merges(v, group)] or [v[ipa] for v in having]
    size = max(len(p) for p in pts)
    return [p for p in pts if len(p) == size]


@dataclass(frozen=True)
class Cluster:
    """A cloud of vowels on the vowel chart as one circle: centered on their mean, its radius
    their standard deviation (of F1 and of F2 together: the root of the two variances' mean)."""

    center: tuple[float, float]  # F1, F2 z-scores
    radius: float

    def to_dict(self) -> dict[str, Any]:
        return {"center": [round(v, 3) for v in self.center], "radius": round(self.radius, 3)}


def cluster(points: Any) -> Cluster | None:
    """The circle of 3 or more [F1, F2] points (see Cluster); None for fewer."""
    a = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(a) < 3:
        return None
    center = a.mean(axis=0)
    radius = float(np.sqrt(a.var(axis=0, ddof=1).mean()))
    return Cluster((float(center[0]), float(center[1])), radius)


def scaled(profile: Profile, yours: Sequence[Phone], theirs: Sequence[Phone]) -> Profile:
    """`profile` (the vowel space of the speaker of `theirs`) for placing your vowels in it:
    your formants scaled by one factor for the length of the vocal tract, from the mean
    logarithm of F1 to F3 over the vowels of each (Nearey's log-mean normalization). Fair when
    both read the same text; it keeps how far apart your vowels are, unlike z-scoring yours
    in a vowel space of your own."""

    def log_mean(phones: Sequence[Phone]) -> float:
        return float(np.mean(np.log([p.formants[:3] for p in phones if p.formants])))

    k = float(np.exp(log_mean(theirs) - log_mean(yours)))  # yours times k is in their scale
    mean, sd = profile.mean, profile.sd
    return replace(profile, mean=(mean[0] / k, mean[1] / k), sd=(sd[0] / k, sd[1] / k))


@dataclass(frozen=True)
class Distortion:
    """How one vowel space differs from another as a whole: the one straight-line map
    (squeezed, stretched, slanted and shifted: an affine map, fitted by least squares) that
    carries each vowel of the first nearest to the same vowel of the second. A straight grid
    over the first stays a grid of straight lines over the second."""

    matrix: tuple[tuple[float, float], tuple[float, float]]  # [F1, F2] @ matrix + shift
    shift: tuple[float, float]

    @property
    def area(self) -> float:
        """The second space's area over the first's."""
        (a, b), (c, d) = self.matrix
        return abs(a * d - b * c)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix": [[round(v, 4) for v in row] for row in self.matrix],
            "shift": [round(v, 4) for v in self.shift],
            "area": round(self.area, 3),
        }


def distortion(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> Distortion | None:
    """The Distortion carrying `first`'s points to `second`'s (the same vowels, in order);
    None for fewer than 3 points or points on one line."""
    a = np.column_stack([np.asarray(first, dtype=float).reshape(-1, 2), np.ones(len(first))])
    if len(a) < 3 or np.linalg.matrix_rank(a) < 3:
        return None
    m = np.linalg.lstsq(a, np.asarray(second, dtype=float).reshape(-1, 2), rcond=None)[0]
    return Distortion(
        ((float(m[0, 0]), float(m[0, 1])), (float(m[1, 0]), float(m[1, 1]))),
        (float(m[2, 0]), float(m[2, 1])),
    )


@dataclass(frozen=True)
class Token:
    """One vowel said in a recording, on the vowel chart (see `tokens`)."""

    ipa: str
    word: str
    points: Points  # its middle, or a diphthong's onset and offset
    start: float  # s, its word in its recording
    end: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipa": self.ipa,
            "word": self.word,
            "points": [[round(a, 2), round(b, 2)] for a, b in self.points],
            "start": round(self.start, 3),
            "end": round(self.end, 3),
        }


def tokens(phones: Iterable[Phone], accent: Accent, profile: Profile) -> list[Token]:
    """The vowels of a recording (its `phones`) placed with `profile`, as the targets are:
    each stressed vowel, and each unstressed one the accent writes with a symbol of its own (/ə/ of
    "about"); other unstressed vowels are reduced, so not compared with a stressed target."""
    unstressed = accent.stress_marks[:1]
    phones = list(phones)
    words: dict[int, tuple[float, float]] = {}
    for p in phones:
        a, b = words.get(p.word_index, (p.start, p.end))
        words[p.word_index] = (min(a, p.start), max(b, p.end))
    out = []
    for p in phones:
        info = accent.phone(p.phone)
        reduced = bool(unstressed) and p.phone.endswith(unstressed) and p.phone not in accent.phones
        if info.vowel and p.formants is not None and not reduced:
            out.append(Token(info.ipa, p.word, points(p, accent, profile), *words[p.word_index]))
    return out


def _merges(places: Mapping[str, Points], group: Sequence[str]) -> bool:
    """Whether a voice says two vowels of `group` within ON_TARGET of each other."""
    pts = [np.array(places[g][0]) for g in group if g in places]
    return any(np.linalg.norm(a - b) < ON_TARGET for i, a in enumerate(pts) for b in pts[i + 1 :])


def targets(examples: Analysis, places: Mapping[str, Points], accent: Accent) -> tuple[Target, ...]:
    """Each vowel of `accent` at `places` (`consensus`), its example word played from
    `examples` (one voice's recording of the example words, `examples_text`)."""
    out = []
    for info in dict.fromkeys(p for p in accent.phones.values() if p.vowel):
        # the word to play; the aligner may have heard another vowel in it (a "thought" said
        # with the vowel of "lot"): it is only played
        said = [p for p in examples.phones if p.word.lower() == info.example.lower()]
        example = next((p for p in said if accent.phone(p.phone).ipa == info.ipa), None)
        example = example or next((p for p in said if p.formants is not None), None)
        if example is not None and info.ipa in places:
            out.append(_target(examples, info, example, places[info.ipa]))
    return tuple(out)


def calibrated(takes: Sequence[Analysis], accent: Accent) -> set[str]:
    """The vowels (IPA) the calibration words have: their targets come from them."""
    return {accent.phone(p.phone).ipa for a in takes for p in a.phones if p.formants is not None}


def _tokens(
    recordings: Sequence[Analysis], accent: Accent, profile: Profile, ipa: str
) -> list[tuple[tuple[float, float], ...]]:
    return [
        points(p, accent, profile)
        for a in recordings
        for p in a.phones
        if p.formants is not None and accent.phone(p.phone).ipa == ipa
    ]


def vowel_track(analysis: Analysis, profile: Profile) -> list[list[float] | None]:
    """The vowel quality at each pitch frame of `analysis` (None outside vowels), placed with
    `profile` as on the vowel chart (z-scores of F1, F2): to color the pitch line by."""
    return [[round(z, 2) for z in profile.z(*v)] if v else None for v in analysis.vowel]


def place(analysis: Analysis, profile: Profile) -> Analysis:
    """`analysis` with its vowels' z-scores (F1, F2, at the middle and through a diphthong)
    taken in `profile`'s vowel space, as on the vowel chart, instead of over the text's own
    vowels: a word or two has too few vowels for a mean and spread (two give ±0.71 whatever
    was said)."""
    phones = []
    for p in analysis.phones:
        if p.formants is not None and p.formants_z is not None:
            z = profile.z(p.formants[0], p.formants[1])
            p = replace(p, formants_z=(*z, *p.formants_z[2:]))
        if p.track is not None:
            p = replace(p, track_z=tuple(profile.z(f1, f2) for f1, f2 in p.track))
        phones.append(p)
    return replace(analysis, phones=tuple(phones))


def word_vowel(
    analysis: Analysis, accent: Accent, profile: Profile, ipa: str
) -> tuple[tuple[float, float], ...]:
    """A recording of one word (`analysis`, aligned): where its vowel `ipa` is on the chart,
    measured as the targets are. Empty if the word has no such vowel measured."""
    for p in analysis.phones:
        if p.formants is not None and accent.phone(p.phone).ipa == ipa:
            return points(p, accent, profile)
    return ()


def points(p: Phone, accent: Accent, profile: Profile) -> tuple[tuple[float, float], ...]:
    """A vowel's place on the chart: its middle, or a diphthong's onset and offset."""
    assert p.formants is not None
    track = p.track if accent.phone(p.phone).diphthong and p.track else (p.formants[:2],)
    return tuple(profile.z(f1, f2) for f1, f2 in track)


def _target(analysis: Analysis, info: PhoneInfo, p: Phone, pts: Points) -> Target:
    word = [q for q in analysis.phones if q.word_index == p.word_index]
    glide = info.offglide
    split = glide and len(pts) > 1 and info.ipa.endswith(glide) and len(info.ipa) > len(glide)
    parts = (info.ipa[: -len(glide)], glide) if split and glide else (info.ipa,)
    return Target(info.ipa, p.word.lower(), info.diphthong, pts, word[0].start, word[-1].end, parts)


def examples_text(accent: Accent) -> str:
    """The example words of the accent's vowels, as one text for the reference voice."""
    words = dict.fromkeys(p.example for p in accent.phones.values() if p.vowel and p.example)
    return ", ".join(words)
