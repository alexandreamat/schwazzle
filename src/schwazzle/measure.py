"""Per-phone acoustics: formants, pitch, intensity and duration (step 1, `analyze`).

Pitch and loudness are Praat's algorithms, through Parselmouth; formants are LPC fitted to
the cepstrally smoothed spectrum (`formants`).

Terms:
- formants (F1, F2, F3): resonances of the vocal tract. F1 rises as the jaw opens, F2 rises
  as the tongue moves forward, F3 drops for an English /r/. Measured for vowels only.
- formant ceiling: the highest frequency the tracker looks for 5 formants under. Too low
  and two formants merge, too high and noise counts as one. It scales with vocal-tract
  length, so it depends on the speaker.
- harmonics: a voice is a buzz at its pitch (F0) plus overtones at 2 x F0, 3 x F0... The
  mouth's resonances (formants) only show as which overtones are loud. LPC fitted straight
  to the sound (Praat's Burg method) tends to land on single overtones when they are far
  apart, as in a higher voice: a woman's /ɪ/ read F1 735 Hz, 4 x her F0, where American
  women average 483. So the overtones are smoothed out first: the spectrum's fine ripple
  (the cepstrum above 0.6 pitch periods) is dropped, and LPC is fitted to what is left, the
  outline of the resonances. Male and female voices then agree vowel for vowel (README).
- voicing: share of the phone during which the vocal folds vibrate (Praat finds a pitch).
  Pitch is only reported for a phone voiced at least half the time, so a voiceless /s/
  does not inherit the pitch of the vowel next to it.
- formant trajectory: F1 and F2 at the vowel's onset and offset (medians over 20-40% and
  60-80% of it, away from the transitions into the neighboring consonants). Vowels are not
  static: a diphthong (price, face) moves a lot, and even "pure" vowels drift (vowel-inherent
  spectral change), so onset and offset say more than one midpoint.
- Lobanov normalization: each formant as a z-score over the speaker's own vowels, so that a
  longer or shorter vocal tract does not read as accent. Over one phrase the mean depends on
  which vowels it has; that is fine for comparing two speakers saying the same phrase.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np
import parselmouth
from parselmouth.praat import call

from schwazzle.accent import Accent, load
from schwazzle.align import Alignment, Interval

# A phone voiced for less than this share of its frames gets no pitch.
MIN_VOICING = 0.5

N_FORMANTS = 3
# Formant trajectory: onset and offset of vowels at least this long (shorter ones move too
# little, over too few analysis frames, to measure), sampled every TRACK_STEP.
MIN_TRACK_DURATION, TRACK_STEP = 0.1, 0.005

type Track = tuple[tuple[float, float], ...]  # (F1, F2) at a vowel's onset and offset

# Formant tracker (`formants`): analysis window, pre-emphasis from this frequency up (as
# Praat), cepstral smoothing below LIFTER pitch periods, LPC poles kept as formants only
# within these frequency and bandwidth limits.
FORMANT_WINDOW, PRE_EMPHASIS, LIFTER = 0.03, 50.0, 0.6
MIN_FORMANT, MAX_BANDWIDTH = 150.0, 700.0
# The LPC model has a pole pair more than the formants under the ceiling, so that back
# vowels' close F1 and F2 get one each; in front vowels the spare pair can settle in the deep
# dip between F1 and F2 and be taken for F2 (FLEECE's F2 read as 900 Hz). A pole whose
# spectrum level is VALLEY dB under both its neighbors' and that is broad (a real formant is
# a sharp resonance; a weak schwa's F2 in noise is too, and is kept) is such a spare and is
# dropped. Set on 98 recordings (Kokoro and Speech Accent Archive voices, clean and through
# a phone): FLEECE's F2 under 1200 Hz in 70 of 1199 tokens before, 20 after; LOT/THOUGHT
# and TRAP misread in 31 of 1438 before, 37 after. Fewer poles instead: 3 FLEECE, but 144.
VALLEY, VALLEY_BANDWIDTH = 7.0, 250.0
# Steady background noise (a fridge, a street, a phone's own hiss) fills the dip between
# formants, most of all FLEECE's deep one between F1 and F2, and the tracker then finds a
# formant in it. So the noise's spectrum, measured where no word is said, is taken off each
# frame's first: NOISE_OVER times its average, as noise in any one frame is often above its
# average (twice is enough: four times did no better on noisy copies of Kokoro voices),
# leaving at least NOISE_FLOOR of the frame's power in every frequency band. The pauses must
# hold MIN_NOISE_FRAMES analysis frames, and a frame counts as pause only NOISE_MARGIN s
# away from words (the aligner's times are in 10 ms steps).
NOISE_OVER, NOISE_FLOOR, MIN_NOISE_FRAMES, NOISE_MARGIN = 2.0, 0.03, 5, 0.02

# dB above the noise floor for a frame to count as speech (`speech_time`); or, in noise,
# where quieter sounds sink under it, the voiced time over the share of speech that is voiced.
SPEECH_ABOVE_FLOOR, VOICED_SHARE = 12.0, 0.65
# A top is flat when FLAT_TOP samples in a row are within 1% of the peak (16 kHz): clipped
# speech through a phone's codec does so for 3-22, clean speech for 1-3.
FLAT_TOP, FLAT_LEVEL = 3, 0.99

# Hz: the pitch tracker's floor, above mains hum, below the lowest speaking voices.
LOWEST_PITCH = 65.0


@dataclass(frozen=True)
class Settings:
    pitch_floor: float
    pitch_ceiling: float
    formant_ceiling: float


@dataclass(frozen=True)
class Phone:
    word: str
    phone: str
    start: float
    end: float
    voicing: float  # 0..1, share of pitch frames that are voiced
    f0: float | None  # Hz, median over voiced frames; None if voicing < MIN_VOICING
    intensity: float | None  # dB, energy mean
    formants: tuple[float, ...] | None  # F1..F3 in Hz, vowels only
    formants_z: tuple[float, ...] | None  # Lobanov z-scores of the same
    word_index: int = -1  # position of `word` in the alignment's words
    track: Track | None = None  # F1, F2 in Hz through the vowel
    track_z: Track | None = None  # the same, Lobanov z-scores
    # voice onset time (s), consonants before a vowel: from the release (the burst, where
    # the noise above 2 kHz jumps most) to the vowel's voice. Long after an aspirated p, t, k
    vot: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @classmethod
    def of_row(cls, row: Mapping[str, Any]) -> Self:
        """A phone from its record (`Analysis.rows`), as saved with an attempt (rounded)."""

        def numbers(key: str) -> tuple[float, ...] | None:
            values = [row.get(f"f{i + 1}{key}") for i in range(N_FORMANTS)]
            found = tuple(float(v) for v in values if v is not None)
            return found if len(found) == N_FORMANTS else None

        def track(key: str) -> Track | None:
            t = row.get(key)
            return tuple((float(a), float(b)) for a, b in t) if t else None

        return cls(
            str(row["word"]),
            str(row["phone"]),
            float(row["start"]),
            float(row["end"]),
            float(row["voicing"]),
            None if row.get("f0_hz") is None else float(row["f0_hz"]),
            None if row.get("int_db") is None else float(row["int_db"]),
            numbers("_hz"),
            numbers("_z"),
            int(row.get("word_index", -1)),
            track("track_hz"),
            track("track_z"),
            None if row.get("vot_ms") is None else float(row["vot_ms"]) / 1000,
        )


@dataclass(frozen=True)
class Analysis:
    settings: Settings
    phones: tuple[Phone, ...]
    pitch: tuple[tuple[float, float], ...] = ()  # (time s, Hz) of every voiced frame
    loudness: tuple[float, ...] = ()  # dB at each of those frames, below the loudest (0)
    # F1, F2 (Hz) at each of those frames inside a vowel (None elsewhere): the vowel's quality
    # as it moves, to color the pitch line by
    vowel: tuple[tuple[float, float] | None, ...] = ()

    def rows(self) -> list[dict[str, Any]]:
        """One flat record per phone, for tables, CSV and JSON."""
        rows = []
        for p in self.phones:
            row: dict[str, Any] = {
                "word": p.word,
                "word_index": p.word_index,
                "phone": p.phone,
                "start": round(p.start, 3),
                "end": round(p.end, 3),
                "dur_ms": round(p.duration * 1000),
                "voicing": round(p.voicing, 2),
                "f0_hz": _round(p.f0, 1),
                "int_db": _round(p.intensity, 1),
            }
            for i in range(N_FORMANTS):
                row[f"f{i + 1}_hz"] = _round(p.formants[i], 0) if p.formants else None
            for i in range(N_FORMANTS):
                row[f"f{i + 1}_z"] = _round(p.formants_z[i], 2) if p.formants_z else None
            row["track_hz"] = [[round(a), round(b)] for a, b in p.track] if p.track else None
            row["track_z"] = (
                [[round(a, 2), round(b, 2)] for a, b in p.track_z] if p.track_z else None
            )
            row["vot_ms"] = None if p.vot is None else round(p.vot * 1000)
            rows.append(row)
        return rows

    @property
    def median_f0(self) -> float | None:
        """The speaker's usual pitch, in Hz."""
        return float(np.median([f for _, f in self.pitch])) if self.pitch else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "settings": asdict(self.settings),
            "phones": self.rows(),
            "pitch": [[round(t, 3), round(f, 1)] for t, f in self.pitch],
            "loudness": [round(x, 1) for x in self.loudness],
            "vowel": [[round(v[0]), round(v[1])] if v else None for v in self.vowel],
            "median_f0": _round(self.median_f0, 1),
        }


def analyze(
    audio: Path | parselmouth.Sound,
    alignment: Alignment,
    *,
    accent: Accent | None = None,
    formant_ceiling: float | None = None,
) -> Analysis:
    """Measure every phone of `alignment` in `audio`; `accent` says which phones are vowels."""
    is_vowel = (accent or load()).is_vowel
    sound = audio if isinstance(audio, parselmouth.Sound) else parselmouth.Sound(str(audio))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()

    pitch_floor, pitch_ceiling = pitch_range(sound)
    pitch = sound.to_pitch_ac(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    f0_t, f0 = pitch.xs(), pitch.selected_array["frequency"]
    if formant_ceiling is None:
        voiced = f0[f0 > 0]
        formant_ceiling = default_formant_ceiling(float(np.median(voiced)) if voiced.size else None)
    words = [(w.start, w.end) for w in alignment.words]
    edges = [sound.xmin, *[t for w in words for t in w], sound.xmax]
    gaps = zip(edges[::2], edges[1::2], strict=True)  # before, between and after the words
    pauses = [(a + NOISE_MARGIN, b - NOISE_MARGIN) for a, b in gaps]
    formant = formants(sound, formant_ceiling, pitch, pauses=pauses)
    intensity = sound.to_intensity(minimum_pitch=pitch_floor)
    db_t, db = intensity.xs(), intensity.values[0]

    onsets = voice_onsets(sound, alignment.phones, is_vowel, pitch_floor, pitch_ceiling)
    raw = []
    for k, iv in enumerate(alignment.phones):
        frames = f0[_frames(f0_t, iv.start, iv.end)]
        voiced_f0 = frames[frames > 0]
        voicing = voiced_f0.size / frames.size if frames.size else 0.0
        energy = 10 ** (db[_frames(db_t, iv.start, iv.end)] / 10)
        raw.append(
            Phone(
                word=alignment.word_at((iv.start + iv.end) / 2),
                word_index=alignment.word_index_at((iv.start + iv.end) / 2),
                phone=iv.label,
                start=iv.start,
                end=iv.end,
                voicing=voicing,
                f0=float(np.median(voiced_f0)) if voicing >= MIN_VOICING else None,
                intensity=float(10 * np.log10(energy.mean())) if energy.size else None,
                formants=_vowel_formants(formant, iv.start, iv.end) if is_vowel(iv.label) else None,
                formants_z=None,
                track=_formant_track(formant, iv.start, iv.end) if is_vowel(iv.label) else None,
                vot=onsets.get(k),
            )
        )
    settings = Settings(pitch_floor, pitch_ceiling, formant_ceiling)
    # the voice's pitch, only while a word is said: outside them it's noise or breath
    track = tuple(
        (float(t), float(f))
        for t, f in zip(f0_t, f0, strict=True)
        if f > 0 and any(w.start <= t < w.end for w in alignment.words)
    )
    finite = np.isfinite(db)
    level = np.interp([t for t, _ in track], db_t[finite], db[finite]) if finite.any() else []
    loudness = tuple(float(x) for x in np.asarray(level) - (max(level) if len(level) else 0))
    vowels = [(p.start, p.end) for p in raw if p.formants is not None]
    vowel = tuple(
        _formants_at(formant, t) if any(a <= t < b for a, b in vowels) else None for t, _ in track
    )
    return Analysis(settings, tuple(lobanov(raw)), track, loudness, vowel)


# Voice onset time: the noise band where a release bursts, the step of the voice and noise
# measures, and the longest onset taken as one (longer: the voice was never found).
BURST_BAND, ONSET_STEP, MAX_ONSET = (2000.0, 8000.0), 0.002, 0.2


def voice_onsets(
    sound: parselmouth.Sound,
    phones: Sequence[Interval],
    is_vowel: Callable[[str], bool],
    pitch_floor: float,
    pitch_ceiling: float,
) -> dict[int, float]:
    """Voice onset time of each consonant just before a vowel (by index in `phones`): from
    its release to the first voiced frame. The release is where the noise above 2 kHz rises
    most from one 2 ms step to the next, within the consonant (a stop's burst)."""
    wanted = [
        k
        for k, (p, q) in enumerate(zip(phones, phones[1:], strict=False))
        if not is_vowel(p.label) and is_vowel(q.label)
    ]
    if not wanted:
        return {}
    noise = call(sound, "Filter (pass Hann band)", *BURST_BAND, 100)
    level = noise.to_intensity(minimum_pitch=400, time_step=ONSET_STEP / 2)
    lt, lv = level.xs(), level.values[0]
    voice = sound.to_pitch_ac(
        time_step=ONSET_STEP, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling
    )
    vt, voiced = voice.xs(), voice.selected_array["frequency"] > 0
    out = {}
    for k in wanted:
        p = phones[k]
        inside = (lt >= p.start) & (lt <= p.end + 0.01)
        if inside.sum() < 3:
            continue
        t, v = lt[inside], lv[inside]
        burst = float(t[int(np.argmax(np.diff(v))) + 1])
        after = vt[(vt >= burst) & voiced]
        if after.size and after[0] - burst <= MAX_ONSET:
            out[k] = float(after[0] - burst)
    return out


class Formants:
    """Formant frequencies per analysis frame; NaN where a formant wasn't found."""

    def __init__(self, times: np.ndarray, values: np.ndarray) -> None:
        self.times, self.values = times, values  # values: frames x formants (Hz)

    def get_value_at_time(self, i: int, t: float) -> float:
        """Formant `i` (1 = F1) at `t`, between the two nearest frames (as Praat)."""
        if not self.times.size or not self.times[0] <= t <= self.times[-1]:
            return float("nan")
        return float(np.interp(t, self.times, self.values[:, i - 1]))


def formants(
    sound: parselmouth.Sound,
    ceiling: float,
    pitch: parselmouth.Pitch,
    time_step: float = 0.005,
    n_formants: int = 5,
    pauses: Sequence[tuple[float, float]] = (),
) -> Formants:
    """Track formants under `ceiling` Hz: per frame, LPC fitted to the spectrum with the pitch
    harmonics smoothed out (see "harmonics" above). `pitch` sets the smoothing per frame.
    `pauses`: stretches with no speech, where the background noise is measured to be taken
    off (see NOISE_FLOOR)."""
    x = sound.resample(2 * ceiling)
    rate = x.sampling_frequency
    y = x.values[0]
    y = np.append(y[:1], y[1:] - np.exp(-2 * np.pi * PRE_EMPHASIS / rate) * y[:-1])
    n = int(FORMANT_WINDOW * rate)
    times = np.arange(x.xmin + FORMANT_WINDOW / 2, x.xmax - FORMANT_WINDOW / 2 + 1e-9, time_step)
    if not times.size:
        return Formants(times, np.zeros((0, n_formants)))
    starts = np.round((times - x.xmin) * rate).astype(int) - n // 2
    idx = np.clip(starts[:, None] + np.arange(n), 0, y.size - 1)
    frames = y[idx] * np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(4 * n)))
    power = np.abs(np.fft.rfft(frames, nfft)) ** 2
    half = FORMANT_WINDOW / 2
    quiet = np.array([any(a <= t - half and t + half <= b for a, b in pauses) for t in times])
    if quiet.sum() >= MIN_NOISE_FRAMES:
        power = np.maximum(power - NOISE_OVER * power[quiet].mean(axis=0), NOISE_FLOOR * power)
    cep = np.fft.irfft(np.log(power + 1e-12), nfft)
    f0_t, f0 = pitch.xs(), pitch.selected_array["frequency"]
    voiced = f0 > 0
    f0 = np.interp(times, f0_t[voiced], f0[voiced]) if voiced.any() else np.full(times.size, 150.0)
    q = np.clip((LIFTER * rate / f0).astype(int), 2 * n_formants + 3, nfft // 2 - 1)
    k = np.arange(nfft)
    cep[(k[None, :] >= q[:, None]) & (k[None, :] <= nfft - q[:, None])] = 0
    envelope = np.exp(np.fft.rfft(cep, nfft).real)
    order = 2 * n_formants + 2
    autocorr = np.fft.irfft(envelope, nfft)[:, : order + 1]
    values = np.full((times.size, n_formants), np.nan)
    # every frame's LPC polynomial at once, its roots as the eigenvalues of its companion matrix
    # (what np.roots does, one frame at a time)
    coeffs = _levinson(autocorr, order)
    companion = np.zeros((times.size, order, order))
    companion[:, 0, :] = -coeffs[:, 1:]
    companion[:, np.arange(1, order), np.arange(order - 1)] = 1.0
    all_roots = np.linalg.eigvals(companion)
    for j, roots in enumerate(all_roots):
        roots = roots[roots.imag > 0]
        freq = np.angle(roots) * rate / (2 * np.pi)
        bandwidth = -np.log(np.abs(roots)) * rate / np.pi
        ok = (freq > MIN_FORMANT) & (freq < ceiling - 50) & (bandwidth < MAX_BANDWIDTH)
        by_freq = np.argsort(freq[ok])
        keep, width = freq[ok][by_freq], bandwidth[ok][by_freq]
        if keep.size > 2:  # drop a broad pole in the dip between two formants (see VALLEY)
            level = 10 * np.log10(envelope[j, np.round(keep * nfft / rate).astype(int)])
            depth = np.minimum(level[:-2], level[2:]) - level[1:-1]
            spare = (depth > VALLEY) & (width[1:-1] > VALLEY_BANDWIDTH)
            keep = np.delete(keep, 1 + np.flatnonzero(spare))
        values[j, : min(n_formants, keep.size)] = keep[:n_formants]
    return Formants(times, values)


def _levinson(r: np.ndarray, order: int) -> np.ndarray:
    """LPC coefficients from autocorrelations `r` (Levinson-Durbin recursion), one row per
    frame."""
    a = np.zeros((r.shape[0], order + 1))
    a[:, 0], err = 1.0, r[:, 0].copy()
    for i in range(1, order + 1):
        k = -(r[:, i] + np.einsum("fj,fj->f", a[:, 1:i], r[:, i - 1 : 0 : -1])) / err
        a[:, 1 : i + 1] += k[:, None] * np.c_[a[:, i - 1 : 0 : -1], np.ones(len(k))]
        err *= 1 - k * k
    return a


def _formants_at(formant: Any, t: float) -> tuple[float, float] | None:
    """F1, F2 at `t`: the median of three frames 10 ms apart, so one mistracked frame (F1
    taken for F2) doesn't show."""
    f = [
        np.median([formant.get_value_at_time(i, t + d) for d in (-0.01, 0.0, 0.01)]) for i in (1, 2)
    ]
    return (float(f[0]), float(f[1])) if np.all(np.isfinite(f)) else None


@dataclass(frozen=True)
class Quality:
    """What a recording lets through, before any analysis."""

    snr: float  # dB from the quietest moments (5th percentile) to the loudest (95th)
    clipped: float  # share of samples within 10% of the peak, if its tops are flat; else 0


def quality(audio: Path | parselmouth.Sound) -> Quality:
    """How far the voice stands above the background, and whether it was clipped. The SNR
    reads about 5 dB above the true one (speech over noise) with steady noise, more with
    noise that comes and goes. Clipping shows even after the level is set (audio.to_wav):
    clipped speech has flat tops and many samples near its peak. Either alone is not enough:
    a speaker with a very even voice can have many samples near the peak (0.9%), and clean
    speech can touch its peak for up to 3 samples in a row (randomised bench, 475 takes)."""
    sound = _sound(audio)
    if sound is None:
        return Quality(0.0, 0.0)
    db = sound.to_intensity(minimum_pitch=100, time_step=0.01).values[0]
    db = db[np.isfinite(db)]
    x = np.abs(sound.values[0])
    peak = x.max()
    clipped = float(np.mean(x >= 0.9 * peak)) if peak > 0 and _flat_top(x) else 0.0
    if not db.size:
        return Quality(0.0, clipped)
    return Quality(float(np.percentile(db, 95) - np.percentile(db, 5)), clipped)


def _flat_top(x: np.ndarray) -> bool:
    """Whether `x` (magnitudes) stays at its peak for FLAT_TOP samples in a row."""
    at = np.flatnonzero(x >= FLAT_LEVEL * x.max())
    if at.size < FLAT_TOP:
        return False
    return bool(np.any(at[FLAT_TOP - 1 :] - at[: 1 - FLAT_TOP] == FLAT_TOP - 1))


def _sound(audio: Path | parselmouth.Sound) -> parselmouth.Sound | None:
    """Mono, at least 0.1 s; None for an empty or unreadable recording."""
    try:
        sound = audio if isinstance(audio, parselmouth.Sound) else parselmouth.Sound(str(audio))
    except parselmouth.PraatError:  # no sound at all: an empty recording (a phone sent one)
        return None
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    return sound if sound.duration >= 0.1 else None


def speech_time(audio: Path | parselmouth.Sound) -> float:
    """Seconds of `audio` loud enough to be speech rather than room noise.

    A frame counts if it is well above the recording's quietest twentieth (the noise floor)
    and within 30 dB of its loudest moments. Not the quietest tenth: in a reverberant room
    with steady noise (a phone), echo fills the short pauses and the tenth is echo, not
    noise. A recording with no frame clearly above the floor has no speech.

    In noise, quieter sounds sink under that threshold (a native reading 69 words through a
    phone was heard as 6.5 s of speech), but the voice's buzz still shows: the voiced time
    over VOICED_SHARE, if that is more. Noise alone, mains hum included, has none.
    """
    sound = _sound(audio)
    if sound is None:
        return 0.0
    step = 0.01
    db = sound.to_intensity(minimum_pitch=100, time_step=step).values[0]
    db = db[np.isfinite(db)]
    if not db.size:
        return 0.0
    floor, peak = np.percentile(db, [5, 99])
    if peak - floor < SPEECH_ABOVE_FLOOR:
        return 0.0
    threshold = max(floor + SPEECH_ABOVE_FLOOR, peak - 30)
    loud = float((db > threshold).sum() * step)
    pitch = sound.to_pitch_ac(time_step=step, pitch_floor=LOWEST_PITCH, pitch_ceiling=600)
    voiced = float((pitch.selected_array["frequency"] > 0).sum() * step)
    return max(loud, voiced / VOICED_SHARE)


def pitch_range(sound: parselmouth.Sound) -> tuple[float, float]:
    """Speaker-specific pitch floor and ceiling, two-pass (De Looze & Hirst 2008): track with
    a wide range, then set floor = 0.75 x 1st quartile and ceiling = 1.5 x 3rd quartile. A
    tight range keeps the tracker from jumping an octave. Never below LOWEST_PITCH: under it
    is mains hum (50 or 60 Hz), which a phone mic picks up and the tracker takes for a voice."""
    wide = sound.to_pitch_ac(pitch_floor=LOWEST_PITCH, pitch_ceiling=700)
    f0 = wide.selected_array["frequency"]
    f0 = f0[f0 > 0]
    if f0.size < 10:
        return 75.0, 500.0
    q1, q3 = np.percentile(f0, [25, 75])
    return float(round(max(LOWEST_PITCH, 0.75 * q1))), float(round(min(800.0, 1.5 * q3)))


def default_formant_ceiling(median_f0: float | None) -> float:
    """Praat's usual defaults: 5000 Hz for a low voice (typically an adult male, longer vocal
    tract), 5500 Hz otherwise. A rough guess; pass the ceiling explicitly when it matters."""
    return 5000.0 if median_f0 is not None and median_f0 < 165 else 5500.0


def lobanov(phones: list[Phone]) -> list[Phone]:
    """Fill `formants_z` with each formant's z-score over all vowels in `phones`."""
    vowels = [p.formants for p in phones if p.formants is not None]
    if len(vowels) < 2:
        return phones
    table = np.array(vowels)
    mean, sd = table.mean(axis=0), table.std(axis=0, ddof=1)
    out = []
    for p in phones:
        if p.formants is not None:
            z = tuple(float(v) for v in (np.array(p.formants) - mean) / sd)
            p = replace(p, formants_z=z)
        if p.track is not None:
            tz = (np.array(p.track) - mean[:2]) / sd[:2]
            p = replace(p, track_z=tuple((float(a), float(b)) for a, b in tz))
        out.append(p)
    return out


def _vowel_formants(formant: Any, start: float, end: float) -> tuple[float, ...] | None:
    """Median of F1..F3 over the middle third of the vowel, away from the transitions into
    and out of neighboring consonants."""
    third = (end - start) / 3
    times = np.linspace(start + third, end - third, 5)
    values = []
    for i in range(1, N_FORMANTS + 1):
        track = np.array([formant.get_value_at_time(i, t) for t in times])
        track = track[np.isfinite(track)]
        if not track.size:
            return None
        values.append(float(np.median(track)))
    return tuple(values)


def _formant_track(formant: Any, start: float, end: float) -> Track | None:
    """F1, F2 at the vowel's onset and offset: the medians over 20-40% and 60-80% of it. A
    median over several frames, not single frames, because the tracker can briefly take one
    formant for another (F1 and F2 lie close together in back vowels). None for a vowel too
    short for its movement to be measured."""
    if end - start < MIN_TRACK_DURATION - 1e-6:  # aligner times are in 10 ms steps: 0.1 passes
        return None
    points = []
    for a, b in ((0.2, 0.4), (0.6, 0.8)):
        times = np.arange(start + a * (end - start), start + b * (end - start), TRACK_STEP)
        point = []
        for i in (1, 2):
            v = np.array([formant.get_value_at_time(i, t) for t in times], dtype=float)
            v = v[np.isfinite(v)]
            if not v.size:
                return None
            point.append(float(np.median(v)))
        points.append((point[0], point[1]))
    return tuple(points)


def _frames(times: np.ndarray, start: float, end: float) -> np.ndarray:
    """Frames inside [start, end); for a phone shorter than one frame, the nearest one."""
    inside = (times >= start) & (times < end)
    if not inside.any() and times.size:
        inside[np.argmin(np.abs(times - (start + end) / 2))] = True
    return inside


def _round(x: float | None, digits: int) -> float | None:
    return None if x is None else round(x, digits)
