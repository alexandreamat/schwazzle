"""Step 4: your own recording, corrected toward the reference one aspect at a time.

Praat's PSOLA (pitch-synchronous overlap-add) cuts the recording into one-pitch-period slices
and re-spaces, repeats or drops them. That changes timing and pitch while the voice stays
yours, and it sounds clean for moderate changes. Vowel quality and voicing cannot be changed
this way (they need the vocal-tract filter itself changed), so they are not offered yet.

- duration: each sound held for the reference's share of the speaking time, at your overall
  speed (a slow speaker stays slow, only the rhythm changes);
- intonation: the reference's F0 contour, in semitones from its median F0, moved to your
  median F0 and time-aligned to your words.

Times are matched through the comparison's paired sounds (see `time_map`).

A correction can be limited to stretches of your recording (`spans`): only the sounds there
take the reference's durations (and pauses there shrink), only there the F0 contour becomes
the reference's; the rest stays yours. That is how one habit at a time is corrected
(api.Practice.habits_diagnosis).
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

from schwazzle.compare import Comparison
from schwazzle.measure import Analysis

FIXES = ("duration", "intonation")

# Stretch limits: beyond these PSOLA artifacts dominate, and an aligner error would turn
# into a grotesque sound rather than a small one.
MIN_STRETCH, MAX_STRETCH = 0.4, 2.5
EDGE = 0.001  # s; DurationTier points sit just inside each sound, so factors change stepwise
PAUSE = 0.04  # s; a pause inside a corrected stretch shrinks toward this (no shorter than
# MIN_STRETCH of itself)

type Spans = Sequence[tuple[float, float]]


def correct(
    wav: Path,
    you: Analysis,
    ref: Analysis,
    comparison: Comparison,
    fixes: Iterable[str],
    dst: Path,
    spans: Spans | None = None,
) -> None:
    """Write to `dst` the recording `wav` (analysed as `you`) with `fixes` applied, each one
    of FIXES, only within `spans` of it (seconds) if given. No fixes gives the plain
    resynthesis, the fair baseline for comparing."""
    fixes = set(fixes)
    if unknown := fixes - set(FIXES):
        raise ValueError(f"unknown correction {', '.join(sorted(unknown))}")
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    s = you.settings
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
    recordings share. Pauses and unmatched sounds are stretched between their neighbours."""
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
