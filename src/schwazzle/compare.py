"""Step 2: your phones set against the reference's, with notes in plain words.

Every feature is made relative to its own speaker first, so that a deeper voice, a longer
vocal tract or a slower tempo do not count as accent:
- duration: share of the phrase's speaking time;
- pitch: semitones above or below the speaker's median (a semitone is one piano key);
- vowel quality: Lobanov z-scores of F1 and F2 (see measure.py).
"""

import difflib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from schwazzle.accent import Accent, load
from schwazzle.measure import Analysis, Phone

# Thresholds for a note. Vowel shifts are in standard deviations of the speaker's own vowels.
VOWEL_SHIFT = 0.75
LONG, SHORT = 1.6, 0.6
PITCH_ST = 3.0

# What a note is about; the page has one tab for each, plus one for the alignment.
ASPECTS = ("sounds", "length", "vowels", "pitch", "voicing")


@dataclass(frozen=True)
class Pair:
    word: str
    ref: Phone | None
    you: Phone | None
    duration_ratio: float | None = None  # >1: you hold it longer, relative to your tempo
    pitch_st: float | None = None  # your relative pitch minus the reference's, semitones
    vowel_shift: tuple[float, float] | None = None  # your F1, F2 z-scores minus reference's
    notes: tuple[str, ...] = ()
    severity: float = 0.0
    aspects: tuple[str, ...] = ()  # from ASPECTS, one per note

    @property
    def phone(self) -> str:
        p = self.ref or self.you
        assert p is not None
        return p.phone

    def to_dict(self, accent: Accent) -> dict[str, Any]:
        i = accent.phone(self.phone)
        r, y = self.ref, self.you
        return {
            "word": self.word,
            "word_index": (r or y or _NO_PHONE).word_index,
            "phone": self.phone,
            "ipa": i.ipa,
            "example": i.example,
            "vowel": i.vowel,
            "you_phone": y.phone if y else None,
            "ref_time": [round(r.start, 3), round(r.end, 3)] if r else None,
            "you_time": [round(y.start, 3), round(y.end, 3)] if y else None,
            "ref_voicing": round(r.voicing, 2) if r else None,
            "you_voicing": round(y.voicing, 2) if y else None,
            "ref_z": _z(r),
            "you_z": _z(y),
            "ref_ms": round(self.ref.duration * 1000) if self.ref else None,
            "you_ms": round(self.you.duration * 1000) if self.you else None,
            "duration_ratio": _round(self.duration_ratio, 2),
            "pitch_st": _round(self.pitch_st, 1),
            "f1_shift": _round(self.vowel_shift[0], 2) if self.vowel_shift else None,
            "f2_shift": _round(self.vowel_shift[1], 2) if self.vowel_shift else None,
            "ref_formants": _hz(self.ref),
            "you_formants": _hz(self.you),
            "notes": list(self.notes),
            "aspects": list(self.aspects),
            "severity": round(self.severity, 2),
        }


_NO_PHONE = Phone("", "", 0, 0, 0, None, None, None, None)


@dataclass(frozen=True)
class Comparison:
    pairs: tuple[Pair, ...]
    accent: Accent

    def top(self, n: int = 5) -> list[Pair]:
        """The phones that differ most, worst first."""
        noted = [p for p in self.pairs if p.notes]
        return sorted(noted, key=lambda p: -p.severity)[:n]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": [p.to_dict(self.accent) for p in self.pairs],
            "top": [self.pairs.index(p) for p in self.top()],
        }


def compare(ref: Analysis, you: Analysis, accent: Accent | None = None) -> Comparison:
    accent = accent or load()
    is_vowel = accent.is_vowel
    ref_tempo, you_tempo = _speaking_time(ref), _speaking_time(you)
    ref_median, you_median = _median_f0(ref), _median_f0(you)
    pairs = []
    for r, y in _pair_phones(ref, you, accent.base):
        word = (r or y or _NO_PHONE).word
        if r is None or y is None:
            what = "missing" if y is None else "extra sound"
            pairs.append(Pair(word, r, y, notes=(what,), severity=1.0, aspects=("sounds",)))
            continue
        notes, aspects, severity = [], [], 0.0

        ratio = (y.duration / you_tempo) / (r.duration / ref_tempo)
        if ratio >= LONG or ratio <= SHORT:
            notes.append(
                f"{'longer' if ratio > 1 else 'shorter'} than the reference (×{ratio:.1f})"
            )
            severity += abs(math.log2(ratio))
            aspects.append("length")

        shift = None
        if r.formants_z and y.formants_z:
            shift = (y.formants_z[0] - r.formants_z[0], y.formants_z[1] - r.formants_z[1])
            if note := _vowel_note(*shift):
                notes.append(note)
                severity += math.hypot(*shift)
                aspects.append("vowels")

        pitch = None
        if is_vowel(r.phone) and r.f0 and y.f0 and ref_median and you_median:
            pitch = _semitones(y.f0, you_median) - _semitones(r.f0, ref_median)
            if abs(pitch) >= PITCH_ST:
                notes.append(
                    f"pitch {'higher' if pitch > 0 else 'lower'} than in the reference's "
                    f"melody ({pitch:+.0f} semitones)"
                )
                severity += abs(pitch) / PITCH_ST
                aspects.append("pitch")

        if not is_vowel(r.phone):
            if r.voicing >= 0.5 and y.voicing < 0.3:
                notes.append("voice off: may sound like its voiceless partner")
                severity += 1.0
                aspects.append("voicing")
            elif r.voicing < 0.3 and y.voicing >= 0.5:
                notes.append("voiced where the reference is not")
                severity += 1.0
                aspects.append("voicing")

        pairs.append(Pair(word, r, y, ratio, pitch, shift, tuple(notes), severity, tuple(aspects)))
    return Comparison(tuple(pairs), accent)


def _vowel_note(d1: float, d2: float) -> str | None:
    """F1 follows how open the mouth is; F2 how far forward the tongue is."""
    parts = []
    if abs(d1) >= VOWEL_SHIFT:
        parts.append("mouth more open" if d1 > 0 else "mouth more closed")
    if abs(d2) >= VOWEL_SHIFT:
        parts.append("tongue further forward" if d2 > 0 else "tongue further back or lips rounder")
    return "vowel differs: " + " and ".join(parts) + " than the reference" if parts else None


def _pair_phones(
    ref: Analysis, you: Analysis, base: Callable[[str], str]
) -> list[tuple[Phone | None, Phone | None]]:
    """Word by word (both said the same text), then phone by phone within each word. The
    aligner may pick another dictionary pronunciation for one speaker; difflib lines up
    what matches."""
    ref_words, you_words = _by_word(ref), _by_word(you)
    out: list[tuple[Phone | None, Phone | None]] = []
    for w in sorted(set(ref_words) | set(you_words)):
        rs, ys = ref_words.get(w, []), you_words.get(w, [])
        matcher = difflib.SequenceMatcher(
            None, [base(p.phone) for p in rs], [base(p.phone) for p in ys], autojunk=False
        )
        for _, i1, i2, j1, j2 in matcher.get_opcodes():
            a, b = rs[i1:i2], ys[j1:j2]
            n = min(len(a), len(b))
            out += list(zip(a[:n], b[:n], strict=True))
            out += [(p, None) for p in a[n:]] + [(None, p) for p in b[n:]]
    return out


def _by_word(a: Analysis) -> dict[int, list[Phone]]:
    words: dict[int, list[Phone]] = {}
    for p in a.phones:
        words.setdefault(p.word_index, []).append(p)
    return words


def _speaking_time(a: Analysis) -> float:
    return sum(p.duration for p in a.phones) or 1.0


def _median_f0(a: Analysis) -> float | None:
    f0 = [p.f0 for p in a.phones if p.f0]
    return float(np.median(f0)) if f0 else None


def _semitones(f0: float, reference: float) -> float:
    return 12 * math.log2(f0 / reference)


def _hz(p: Phone | None) -> list[float] | None:
    return [round(f) for f in p.formants[:2]] if p and p.formants else None


def _z(p: Phone | None) -> list[float] | None:
    """F1, F2 as Lobanov z-scores: where the vowel sits among the speaker's own vowels."""
    return [round(z, 2) for z in p.formants_z[:2]] if p and p.formants_z else None


def _round(x: float | None, digits: int) -> float | None:
    return None if x is None else round(x, digits)
