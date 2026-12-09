"""Step 4: your own recording, corrected toward the reference one aspect at a time.

Praat's PSOLA (pitch-synchronous overlap-add) cuts the recording into one-pitch-period slices
and re-spaces, repeats or drops them. That changes timing and pitch while the voice stays
yours, and it sounds clean for moderate changes:

- duration: each sound held for the reference's share of the speaking time, at your overall
  speed (a slow speaker stays slow, only the rhythm changes);
- intonation: the reference's F0 contour, in semitones from its median F0, moved to your
  median F0 and time-aligned to your words.

Vowel quality is the shape of the mouth, a filter on the sound the vocal folds make, so it is
changed on the filter (before PSOLA):

- vowels: each vowel's first two formants (F1: how open, F2: how front) moved to where the
  reference's vowel sits among the reference's vowels, in your voice: the target is the
  reference's z-score (Lobanov) turned into Hz with your own vowels' mean and spread, so a
  low voice stays low. A diphthong gets its start and its end moved. Linear prediction (LPC)
  splits the sound, 5 ms at a time, into the filter (resonances: the roots of a polynomial)
  and what goes through it; the roots nearest F1 and F2 are turned to the new frequencies,
  by the ratio target / yours so your own movement within the vowel stays, and the sound is
  filtered again. Unchanged roots give back exactly the original, so only the vowels differ.

Times are matched through the comparison's paired sounds (see `time_map`).

A correction can be limited to stretches of your recording (`spans`): only the sounds there
take the reference's durations (and pauses there shrink), only there the F0 contour becomes
the reference's; the rest stays yours. That is how one habit at a time is corrected
(api.Practice.habits_diagnosis).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter, lfiltic

from schwazzle.compare import Comparison
from schwazzle.measure import Analysis, Phone

FIXES = ("duration", "intonation", "vowels")

# Stretch limits: beyond these PSOLA artifacts dominate, and an aligner error would turn
# into a grotesque sound rather than a small one.
MIN_STRETCH, MAX_STRETCH = 0.4, 2.5
EDGE = 0.001  # s; DurationTier points sit just inside each sound, so factors change stepwise
PAUSE = 0.04  # s; a pause inside a corrected stretch shrinks toward this (no shorter than
# MIN_STRETCH of itself)

type Spans = Sequence[tuple[float, float]]
# a vowel space: the mean and standard deviation of F1 and F2 (Hz)
type Norms = tuple[Sequence[float], Sequence[float]]

# Vowels: LPC frames (step and window, s), pre-emphasis (tilts the spectrum so the upper
# formants are found too), how far a formant may move (ratio), how long the change takes
# to set in at each end of a vowel (s), and the most a root may be from the formant it is
# taken for (share) or wide (Hz) to count as that formant.
LPC_STEP, LPC_WINDOW, PRE_EMPHASIS = 0.005, 0.025, 0.97
MIN_RATIO, MAX_RATIO, RAMP = 0.67, 1.5, 0.02
TAIL, FADE = 0.05, 0.005  # s: filtering goes on after a vowel while the change rings out,
# then fades back to the original
ROOT_DISTANCE, ROOT_BANDWIDTH = 0.35, 700.0


def correct(
    wav: Path,
    you: Analysis,
    ref: Analysis,
    comparison: Comparison,
    fixes: Iterable[str],
    dst: Path,
    spans: Spans | None = None,
    norms: Norms | None = None,
) -> None:
    """Write to `dst` the recording `wav` (analyzed as `you`) with `fixes` applied, each one
    of FIXES, only within `spans` of it (seconds) if given. No fixes gives the plain
    resynthesis, the fair baseline for comparing. `norms`: your vowel space, the mean and
    standard deviation of F1 and F2 the z-scores were taken in (else your text's vowels')."""
    fixes = set(fixes)
    if unknown := fixes - set(FIXES):
        raise ValueError(f"unknown correction {', '.join(sorted(unknown))}")
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    s = you.settings
    if "vowels" in fixes:
        shifts = vowel_shifts(you, ref, comparison, spans, norms)
        if shifts:
            rate = int(sound.sampling_frequency)
            values = shift_formants(sound.values[0], rate, shifts, s.formant_ceiling)
            sound = parselmouth.Sound(values, rate)
    manipulation = call(sound, "To Manipulation", 0.01, s.pitch_floor, s.pitch_ceiling)
    if "intonation" in fixes:
        tier = _pitch_tier(sound.duration, you, ref, comparison, spans)
        if tier is not None:
            call([tier, manipulation], "Replace pitch tier")
    if "duration" in fixes:
        call([_duration_tier(sound.duration, you, ref, comparison, spans), manipulation],
             "Replace duration tier")  # fmt: skip
    out = call(manipulation, "Get resynthesis (overlap-add)")
    peak = float(np.abs(out.values).max())
    if peak > 0.99:  # overlap-add can add up past full scale
        out.values *= 0.99 / peak
    out.save(str(dst), "WAV")


def time_map(comparison: Comparison, ref_end: float, you_end: float) -> Callable[[float], float]:
    """Reference time -> your time, piecewise linear between the boundaries of sounds the two
    recordings share. Pauses and unmatched sounds are stretched between their neighbors."""
    points = [(0.0, 0.0)]
    for p in comparison.pairs:
        if p.ref is not None and p.you is not None:
            points += [(p.ref.start, p.you.start), (p.ref.end, p.you.end)]
    points.append((ref_end, you_end))
    kept = [points[0]]
    for r, y in sorted(points[1:]):
        if r > kept[-1][0] and y > kept[-1][1]:
            kept.append((r, y))
    xs, ys = np.array([k[0] for k in kept]), np.array([k[1] for k in kept])
    return lambda t: float(np.interp(t, xs, ys))


def _within(spans: Spans | None, start: float, end: float) -> bool:
    """Whether [start, end] overlaps one of `spans` (everything does without spans)."""
    return spans is None or any(a < end and start < b for a, b in spans)


def _pitch_tier(
    duration: float, you: Analysis, ref: Analysis, comparison: Comparison, spans: Spans | None
) -> object:
    ref_median, you_median = ref.median_f0, you.median_f0
    if not ref.pitch or ref_median is None or you_median is None:
        return None
    ref_end = max([t for t, _ in ref.pitch] + [p.end for p in ref.phones]) + 0.01
    you_end = max([p.end for p in you.phones], default=duration)
    to_you = time_map(comparison, ref_end, you_end)
    tier = call("Create PitchTier", "corrected", 0, duration)
    for t, f in ref.pitch[::2]:  # every other 10 ms frame is plenty for an F0 contour
        u = to_you(t)
        if _within(spans, u, u):
            call(tier, "Add point", u, you_median * f / ref_median)
    if spans is not None:  # elsewhere, your own contour
        for t, f in you.pitch[::2]:
            if not _within(spans, t, t):
                call(tier, "Add point", t, f)
    return tier


def _duration_tier(
    duration: float, you: Analysis, ref: Analysis, comparison: Comparison, spans: Spans | None
) -> object:
    you_time = sum(p.duration for p in you.phones) or 1.0
    ref_time = sum(p.duration for p in ref.phones) or 1.0
    tempo = you_time / ref_time  # keep your overall speed
    tier = call("Create DurationTier", "corrected", 0, duration)
    pairs = sorted(
        (p for p in comparison.pairs if p.ref is not None and p.you is not None),
        key=lambda p: p.you.start if p.you else 0.0,
    )
    previous_end = 0.0
    for p in pairs:
        assert p.ref is not None and p.you is not None
        if p.you.duration <= 2 * EDGE:
            continue
        gap = p.you.start - previous_end
        if gap > 2 * EDGE:  # a pause (or the start): left as it is, unless corrected
            shrink = previous_end > 0 and spans is not None
            shrink = shrink and _within(spans, previous_end, p.you.start)
            pause = float(np.clip(PAUSE / gap, MIN_STRETCH, 1.0)) if shrink else 1.0
            call(tier, "Add point", previous_end + EDGE, pause)
            call(tier, "Add point", p.you.start - EDGE, pause)
        factor = float(np.clip(p.ref.duration * tempo / p.you.duration, MIN_STRETCH, MAX_STRETCH))
        if not _within(spans, p.you.start, p.you.end):
            factor = 1.0
        call(tier, "Add point", p.you.start + EDGE, factor)
        call(tier, "Add point", p.you.end - EDGE, factor)
        previous_end = p.you.end
    call(tier, "Add point", previous_end + EDGE, 1.0)
    return tier


# ---------- vowels ----------


@dataclass(frozen=True)
class VowelShift:
    """Where one of your vowels is, and where its F1 and F2 should go: at its onset and its
    offset (the same for a single vowel), in Hz."""

    start: float
    end: float
    yours: tuple[tuple[float, float], tuple[float, float]]
    target: tuple[tuple[float, float], tuple[float, float]]

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Your F1, F2 and their ratios to the target at time `t`: onset values up to 30% of
        the vowel, offset values from 70%, in between a straight line; the ratios ease in
        and out over RAMP at the ends."""
        k = float(np.clip(((t - self.start) / (self.end - self.start) - 0.3) / 0.4, 0, 1))
        yours = (1 - k) * np.array(self.yours[0]) + k * np.array(self.yours[1])
        target = (1 - k) * np.array(self.target[0]) + k * np.array(self.target[1])
        ratio = np.clip(target / yours, MIN_RATIO, MAX_RATIO)
        ease = float(np.clip(min(t - self.start, self.end - t) / RAMP, 0, 1))
        return yours, 1 + (ratio - 1) * ease


def vowel_shifts(
    you: Analysis,
    ref: Analysis,
    comparison: Comparison,
    spans: Spans | None = None,
    norms: Norms | None = None,
) -> list[VowelShift]:
    """Your paired vowels (within `spans`) with targets from the reference's (see above),
    turned into your Hz with `norms` (your vowel space), else your text's vowels'."""
    norms = norms or _norms(you.phones)
    if norms is None:
        return []
    mean, sd = (np.asarray(v, dtype=float) for v in norms)
    out = []
    for p in comparison.pairs:
        r, y = p.ref, p.you
        if r is None or y is None or not _within(spans, y.start, y.end):
            continue
        if r.formants_z is None or y.formants is None:
            continue
        if r.track_z and y.track:  # its start and its end
            yours = (y.track[0], y.track[-1])
            ends = (r.track_z[0], r.track_z[-1])
        else:
            yours = ((y.formants[0], y.formants[1]),) * 2
            ends = ((r.formants_z[0], r.formants_z[1]),) * 2
        target = tuple((float(mean[0] + z[0] * sd[0]), float(mean[1] + z[1] * sd[1])) for z in ends)
        out.append(VowelShift(y.start, y.end, yours, (target[0], target[1])))
    return out


def _norms(phones: Sequence[Phone]) -> Norms | None:
    """Mean and standard deviation of F1 and F2 over the vowels (as measure.lobanov)."""
    table = np.array([p.formants[:2] for p in phones if p.formants is not None])
    if len(table) < 2:
        return None
    return table.mean(axis=0).tolist(), table.std(axis=0, ddof=1).tolist()


def shift_formants(
    x: np.ndarray, rate: int, shifts: Sequence[VowelShift], ceiling: float
) -> np.ndarray:
    """`x` with F1 and F2 moved in each of `shifts` (see the module's doc); elsewhere the
    same samples."""
    order = 2 * round(rate / 2 / ceiling * 5) + 2  # 5 formants under the ceiling, and room
    hop, window = int(LPC_STEP * rate), int(LPC_WINDOW * rate)
    pre = np.concatenate([x[:1], x[1:] - PRE_EMPHASIS * x[:-1]])
    out = pre.copy()
    taper = np.hanning(window)
    fade = int(FADE * rate)
    shifts = sorted(shifts, key=lambda v: v.start)
    for i, v in enumerate(shifts):
        first = max(order, int(v.start * rate))
        last = min(len(x), int(np.ceil((v.end + TAIL) * rate)))
        for s in range(first, last, hop):
            stop = min(s + hop, last)
            center = s + hop // 2
            a = _lpc(pre[max(0, center - window // 2) : center + window // 2], taper, order)
            residual = np.convolve(pre[s - order : stop], a)[order : order + stop - s]
            t = (s + hop / 2) / rate
            b, gain = a, 1.0
            if v.start < t < v.end:
                yours, ratio = v.at(t)
                b, gain = _moved(a, rate, yours, ratio)
            zi = lfiltic([1.0], b, out[s - 1 :: -1][:order])
            out[s:stop] = lfilter([1.0], b, residual * gain, zi=zi)[0]
        if i + 1 == len(shifts) or shifts[i + 1].start * rate > last:
            k = np.linspace(1, 0, min(fade, last))
            out[last - len(k) : last] = (
                k * out[last - len(k) : last] + (1 - k) * pre[last - len(k) : last]
            )
    return np.asarray(lfilter([1.0], [1.0, -PRE_EMPHASIS], out))


def _lpc(segment: np.ndarray, taper: np.ndarray, order: int) -> np.ndarray:
    """Prediction coefficients [1, -a1, ...] of a frame (autocorrelation method)."""
    w = segment * taper[: len(segment)]
    r = np.correlate(w, w, "full")[len(w) - 1 : len(w) + order]
    if len(r) <= order or r[0] <= 0:
        return np.concatenate([[1.0], np.zeros(order)])
    r[0] *= 1.0001  # a little white noise keeps it stable
    return np.concatenate([[1.0], -solve_toeplitz(r[:order], r[1 : order + 1])])


def _moved(
    a: np.ndarray, rate: int, yours: np.ndarray, ratio: np.ndarray
) -> tuple[np.ndarray, float]:
    """The filter `a` with the roots nearest your F1 and F2 turned by `ratio`, and the gain
    that keeps its loudness."""
    roots = np.roots(a)
    freqs = np.angle(roots) * rate / (2 * np.pi)
    widths = -np.log(np.abs(roots) + 1e-12) * rate / np.pi
    moved = roots.copy()
    taken: set[int] = set()
    for f, r in zip(yours, ratio, strict=True):
        near = [
            k
            for k in range(len(roots))
            if freqs[k] > 90 and widths[k] < ROOT_BANDWIDTH and k not in taken
        ]
        if not near:
            continue
        k = min(near, key=lambda k: abs(freqs[k] - f))
        if abs(freqs[k] - f) > ROOT_DISTANCE * f:
            continue
        taken.add(k)
        new = min(freqs[k] * r, 0.95 * rate / 2)
        moved[k] = np.abs(roots[k]) * np.exp(2j * np.pi * new / rate)
        twin = int(np.argmin(np.abs(roots - np.conj(roots[k]))))
        moved[twin] = np.conj(moved[k])
    b = np.real(np.poly(moved))
    w = np.exp(-1j * np.linspace(0, np.pi, 256))
    before = np.abs(1 / np.polyval(a[::-1], w)) ** 2
    after = np.abs(1 / np.polyval(b[::-1], w)) ** 2
    return b, float(np.sqrt(before.sum() / after.sum()))
