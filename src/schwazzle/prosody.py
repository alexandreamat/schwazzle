"""Prosody of a phrase, the same steps for each speaker: its strong syllables, the shape of
its pitch (intonation) and how short its weak syllables are next to the strong ones (rhythm).

A strong syllable is the main-stressed vowel of a content word: the dictionary's primary
stress, in a word not in the accent's list of function words (accent.yaml, function_words;
"the", "is", "to" carry the dictionary's stress but are weak in a sentence).

Intonation. Each strong syllable is a peak of pitch, in semitones from the speaker's median
F0. The nucleus is the last strong syllable: in a statement the pitch makes its big move there,
falling to the bottom of the voice by the end (`fall`: the end's pitch, over the last
END_WINDOW of voice, minus the nucleus's peak). The peaks before it step down; on the owner's
takes (133 statements) the native voice's did in 92%, by about 1.4 semitones each.

Rhythm. In a stress-timed language like English the weak vowels between strong ones are said
quickly; in a syllable-timed one each syllable keeps its time. `squeeze`: the median length of
the weak vowels over that of the strong ones (the native voice: about 0.45 on the owner's
takes; theirs 0.56). How evenly the strong syllables are spaced is not measured: the native
voice's gaps vary by about 45% too, as lab measurements of English speech generally find.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from schwazzle.accent import Accent
from schwazzle.measure import Analysis

END_WINDOW = 0.15  # s of voice at the end of the phrase
MIN_FRAMES = 3  # pitch frames for a peak


@dataclass(frozen=True)
class Syllable:
    word: str
    word_index: int
    start: float  # s, its vowel's span
    end: float
    strong: bool
    peak: tuple[float, float] | None  # (s, semitones) of its highest pitch; None: too little voice

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "word_index": self.word_index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "strong": self.strong,
            "peak": [round(self.peak[0], 3), round(self.peak[1], 2)] if self.peak else None,
        }


@dataclass(frozen=True)
class Prosody:
    syllables: tuple[Syllable, ...]
    end: float | None  # semitones, the pitch at the end (over END_WINDOW of voice)

    @property
    def nucleus(self) -> int | None:
        """The last strong syllable (its index), if any."""
        strong = [i for i, s in enumerate(self.syllables) if s.strong]
        return strong[-1] if strong else None

    @property
    def fall(self) -> float | None:
        """Semitones from the nucleus's peak to the end (negative: a fall)."""
        n = self.nucleus
        peak = self.syllables[n].peak if n is not None else None
        return None if peak is None or self.end is None else self.end - peak[1]

    @property
    def squeeze(self) -> float | None:
        """The weak vowels' median length over the strong ones'."""
        weak = [s.end - s.start for s in self.syllables if not s.strong]
        strong = [s.end - s.start for s in self.syllables if s.strong]
        return float(np.median(weak) / np.median(strong)) if weak and strong else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "syllables": [s.to_dict() for s in self.syllables],
            "nucleus": self.nucleus,
            "end": _round(self.end),
            "fall": _round(self.fall),
            "squeeze": _round(self.squeeze),
        }


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 2)


def prosody(a: Analysis, accent: Accent) -> Prosody:
    """The prosody of one speaker's recording of a phrase."""
    pitch = np.array(a.pitch, dtype=float).reshape(-1, 2)
    median = a.median_f0

    def st(f: float) -> float:
        assert median is not None
        return float(12 * np.log2(f / median))

    syllables = []
    for p in a.phones:
        if p.word_index < 0 or not accent.is_vowel(p.phone):
            continue
        content = p.word.lower().strip(".,;:!?\"'") not in accent.function_words
        strong = bool(accent.primary_stress) and p.phone.endswith(accent.primary_stress) and content
        inside = pitch[(pitch[:, 0] >= p.start) & (pitch[:, 0] < p.end)]
        peak = None
        if median and len(inside) >= MIN_FRAMES:
            t, f = inside[int(np.argmax(inside[:, 1]))]
            peak = (float(t), st(float(f)))
        syllables.append(Syllable(p.word, p.word_index, p.start, p.end, strong, peak))
    end = None
    if median and len(pitch) >= MIN_FRAMES:
        last = pitch[pitch[:, 0] >= pitch[-1, 0] - END_WINDOW, 1]
        end = st(float(np.median(last)))
    return Prosody(tuple(syllables), end)
