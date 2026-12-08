"""Stress: which syllable of a word stands out, and which word of a sentence.

A stressed syllable is longer, louder and higher than its neighbours, together (no one cue
decides it). Each vowel of a word is measured against the word's mean: duration per two
octaves (doublings), loudness (intensity) per 6 dB and pitch (F0) per 4 semitones; its
prominence is their sum. The most prominent vowel is the stressed one. Words of one vowel
have no stress to compare.

Two effects of saying a word on its own are allowed for: its last vowel is drawn out (final
lengthening), so duration counts half; and pitch drifts down over it (declination), so later
vowels get back PITCH_DECLINATION units over the word. Checked on Kokoro's two American
voices saying 42 words against the dictionary's stress: 40 of 55 tokens right as first
built, 44 with these. Words with a secondary stress before the main one (af-ter-NOON) are
still often heard as stressed early: their first pitch peak is the higher.

Sentence stress (the main emphasis, or nucleus): the word on which the pitch moves most, its
range of F0 (10th to 90th percentile, in semitones). Only in a sentence of MIN_WORDS words or
more, and only when clear: at least CLEAR_EMPHASIS times the next word's movement.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from schwazzle.accent import Accent
from schwazzle.measure import Analysis, Phone

# How much of each cue counts as one unit of prominence.
DURATION_UNIT, LOUDNESS_UNIT, PITCH_UNIT = 2.0, 6.0, 4.0  # octaves, dB, semitones
PITCH_DECLINATION = 0.5  # units of pitch given back from a word's first vowel to its last
MIN_WORDS, MIN_FRAMES, CLEAR_EMPHASIS = 4, 5, 1.3


@dataclass(frozen=True)
class Cues:
    """One vowel against its word's mean, each cue in units of prominence."""

    duration: float
    loudness: float
    pitch: float  # 0 where the vowel has no pitch; allowing for declination

    @property
    def prominence(self) -> float:
        return self.duration + self.loudness + self.pitch

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration": round(self.duration, 2),
            "loudness": round(self.loudness, 2),
            "pitch": round(self.pitch, 2),
            "prominence": round(self.prominence, 2),
        }


@dataclass(frozen=True)
class WordStress:
    """A word of two or more vowels, said by both speakers: each vowel's cues and which
    vowel is stressed."""

    index: int  # the word's index in the text
    word: str
    vowels: tuple[str, ...]  # the reference's vowel labels, in order
    ref: tuple[Cues, ...]
    you: tuple[Cues, ...]
    dictionary: int | None  # the vowel with the main stress in the dictionary, if marked
    ref_time: tuple[float, float]
    you_time: tuple[float, float]

    @property
    def ref_top(self) -> int:
        return _top(self.ref)

    @property
    def you_top(self) -> int:
        return _top(self.you)

    def to_dict(self, accent: Accent) -> dict[str, Any]:
        return {
            "index": self.index,
            "word": self.word,
            "vowels": [accent.phone(v).ipa for v in self.vowels],
            "ref": [c.to_dict() for c in self.ref],
            "you": [c.to_dict() for c in self.you],
            "ref_top": self.ref_top,
            "you_top": self.you_top,
            "dictionary": self.dictionary,
            "ref_time": [round(t, 3) for t in self.ref_time],
            "you_time": [round(t, 3) for t in self.you_time],
        }


def cues(vowels: Sequence[Phone], a: Analysis) -> tuple[Cues, ...]:
    """Each of a word's `vowels` (measured in `a`) against the word's mean."""
    dur = np.log2([max(v.duration, 1e-3) for v in vowels])
    loud = np.array([v.intensity or 0.0 for v in vowels])
    median = a.median_f0
    st = np.array([12 * math.log2(v.f0 / median) if v.f0 and median else math.nan for v in vowels])
    pitched = np.isfinite(st)
    st = np.where(pitched, st - (st[pitched].mean() if pitched.any() else 0.0), 0.0)
    position = np.linspace(-0.5, 0.5, len(vowels))
    st = st + np.where(pitched, PITCH_DECLINATION * PITCH_UNIT * position, 0.0)
    return tuple(
        Cues(
            float(d / DURATION_UNIT),
            float(lo / LOUDNESS_UNIT),
            float(s / PITCH_UNIT),
        )
        for d, lo, s in zip(dur - dur.mean(), loud - loud.mean(), st, strict=True)
    )


def word_stress(ref: Analysis, you: Analysis, accent: Accent) -> tuple[WordStress, ...]:
    """Every word of two or more vowels that both speakers said with as many vowels."""
    out = []
    ref_words, you_words = _words(ref), _words(you)
    for w, rp in ref_words.items():
        yp = you_words.get(w, [])
        rv = [p for p in rp if accent.is_vowel(p.phone)]
        yv = [p for p in yp if accent.is_vowel(p.phone)]
        if len(rv) < 2 or len(yv) != len(rv):
            continue
        marked = [
            i
            for i, p in enumerate(rv)
            if accent.primary_stress and p.phone.endswith(accent.primary_stress)
        ]
        out.append(
            WordStress(
                w,
                rp[0].word,
                tuple(p.phone for p in rv),
                cues(rv, ref),
                cues(yv, you),
                marked[0] if len(marked) == 1 else None,
                (rp[0].start, rp[-1].end),
                (yp[0].start, yp[-1].end),
            )
        )
    return tuple(out)


def transcription(a: Analysis, accent: Accent) -> list[list[tuple[str, bool]]]:
    """Each word as its sounds in IPA, each marked if it is the vowel with the dictionary's
    main stress (in a word of two or more vowels)."""
    mark, out = accent.primary_stress, []
    for phones in _words(a).values():
        several = sum(accent.is_vowel(p.phone) for p in phones) > 1
        main = [bool(mark) and several and p.phone.endswith(mark) for p in phones]
        out.append([(accent.phone(p.phone).ipa, m) for p, m in zip(phones, main, strict=True)])
    return out


def movements(a: Analysis) -> dict[int, float]:
    """How much the pitch moves on each word (semitones; 0 with too little voice)."""
    out = {}
    for w, phones in _words(a).items():
        t0, t1 = phones[0].start, phones[-1].end
        f = np.array([f for t, f in a.pitch if t0 <= t < t1])
        st = 12 * np.log2(f) if f.size >= MIN_FRAMES else None
        out[w] = 0.0 if st is None else float(np.subtract(*np.percentile(st, [90, 10])))
    return out


def emphasis(a: Analysis) -> int | None:
    """The word of a sentence that stands out most (its index), or None if none clearly does."""
    m = movements(a)
    if len(m) < MIN_WORDS:
        return None
    first, second = sorted(m.values(), reverse=True)[:2]
    if first <= 0 or first < CLEAR_EMPHASIS * second:
        return None
    return max(m, key=lambda w: m[w])


def _top(c: Sequence[Cues]) -> int:
    return int(np.argmax([x.prominence for x in c]))


def _words(a: Analysis) -> dict[int, list[Phone]]:
    out: dict[int, list[Phone]] = {}
    for p in a.phones:
        if p.word_index >= 0:
            out.setdefault(p.word_index, []).append(p)
    return out
