"""How far a take is from the native model, one number per dimension of pronunciation.

The model is the native voice reading the same text (compare.py pairs its sounds with yours).
Each dimension is a raw distance in its own units, 0 when you match the model; the bench
page (benchview.py, bench.js) puts them on one scale by dividing by how much the bench's
real natives differ among themselves, and combines them.

The dimensions follow how pronunciation research splits an accent: segments (vowels,
consonants: substituted, dropped, added), prosody (rhythm, intonation, word stress) and
fluency (pace).
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from schwazzle.compare import Comparison, Pair

# id, name, unit: what one point of the raw distance is
DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    (
        "vowels",
        "Vowel quality",
        "how unlike the model's each vowel sounds to the recognizer's network (0 same)",
    ),
    (
        "formants",
        "Vowel chart",
        "how far each vowel sits from the model's on the vowel chart, within each voice's range",
    ),
    (
        "consonants",
        "Consonant quality",
        "your worst consonant sound: the share of its tokens heard as another sound",
    ),
    ("dropped", "Dropped consonants", "share of consonants not heard"),
    ("added", "Added sounds", "added sounds per word"),
    ("rhythm", "Rhythm", "how much longer or shorter each vowel is than the model's (1 = twice)"),
    (
        "intonation",
        "Intonation",
        "how unlike the model's the melody is, word by word (1 − correlation of word pitch)",
    ),
    ("stress", "Word stress", "share of words stressed on another vowel"),
    (
        "contrast",
        "Stress contrast",
        "how much less stressed vowels outlast the others than in the model (1 = half as much)",
    ),
    ("pace", "Pace", "how much slower or faster than the model (1 = twice)"),
)


def measure(c: Comparison) -> dict[str, float | None]:
    """Each dimension's raw distance from the model; None where it can't be measured (no
    such sounds, or no phone recognizer for the dimensions that need it)."""
    both = [p for p in c.pairs if p.ref is not None and p.you is not None]
    is_vowel = c.accent.is_vowel
    vowels = [p for p in both if is_vowel(p.ref.phone)]  # type: ignore[union-attr]
    consonants = [p for p in both if p.checked and not is_vowel(p.ref.phone)]  # type: ignore[union-attr]
    words = {p.word for p in both if p.heard is not None}
    out: dict[str, float | None] = {
        "vowels": _mean([p.unlike for p in vowels if p.unlike is not None]),
        "formants": _mean([d for p in vowels if (d := _vowel(p, c)) is not None]),
        "consonants": _worst(consonants, lambda p: "substituted" in p.codes, c),
        "dropped": _share(consonants, lambda p: "deleted" in p.codes),
        "added": (
            sum(("inserted-before" in p.codes) + ("inserted-after" in p.codes) for p in both)
            / len(words)
            if words
            else None
        ),
        "rhythm": _rms([math.log2(p.duration_ratio) for p in vowels if p.duration_ratio]),
        "intonation": _melody(vowels),
        "stress": (
            sum(w.ref_top != w.you_top for w in c.stress) / len(c.stress) if c.stress else None
        ),
        "contrast": _contrast(vowels, c),
        "pace": _pace(both),
    }
    return {k: None if v is None else round(v, 4) for k, v in out.items()}


def to_dict() -> list[dict[str, Any]]:
    return [{"id": i, "name": n, "unit": u} for i, n, u in DIMENSIONS]


def _vowel(p: Pair, c: Comparison) -> float | None:
    """How far your vowel sits from the native's, in standard deviations of each speaker's
    own vowels (Lobanov z-scores of F1 and F2): a diphthong at its start and its end."""
    r, y = p.ref, p.you
    assert r is not None and y is not None
    if c.accent.phone(r.phone).diphthong and r.track_z and y.track_z:
        return (math.dist(r.track_z[0], y.track_z[0]) + math.dist(r.track_z[-1], y.track_z[-1])) / 2
    if r.formants_z and y.formants_z:
        return math.dist(r.formants_z[:2], y.formants_z[:2])
    return None


# Words with a pitch in both takes that a melody needs to be compared.
MIN_WORDS = 4


def _melody(vowels: Sequence[Pair]) -> float | None:
    """1 − the correlation of the two melodies, word by word: each word's pitch (its vowels'
    median, in semitones from the speaker's own median). 0: the same rises and falls; 1:
    unrelated. Each voice against its own median, so a deep voice compares with a high one."""
    voiced = [p for p in vowels if p.ref and p.you and p.ref.f0 and p.you.f0]
    if not voiced:
        return None
    mine = float(np.median([p.you.f0 for p in voiced]))  # type: ignore[union-attr]
    theirs = float(np.median([p.ref.f0 for p in voiced]))  # type: ignore[union-attr]
    words: dict[int, tuple[list[float], list[float]]] = {}
    for p in voiced:
        assert p.ref and p.you and p.ref.f0 and p.you.f0
        y, r = words.setdefault(p.ref.word_index, ([], []))
        y.append(12 * math.log2(p.you.f0 / mine))
        r.append(12 * math.log2(p.ref.f0 / theirs))
    if len(words) < MIN_WORDS:
        return None
    a = [float(np.median(y)) for y, _ in words.values()]
    b = [float(np.median(r)) for _, r in words.values()]
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return 1 - float(np.corrcoef(a, b)[0, 1])


def _contrast(vowels: Sequence[Pair], c: Comparison) -> float | None:
    """How much less your stressed vowels (the dictionary's main stress) outlast the others
    than the model's do, in octaves: log2 of the model's stressed/unstressed duration ratio
    over yours, 0 if yours contrast as much or more. Learners often give every vowel the same
    length ("ba-na-na"), where natives shorten the weak ones."""
    primary = c.accent.primary_stress
    if not primary:
        return None

    def ratio(side: Callable[[Pair], float]) -> float | None:
        stressed = [side(p) for p in vowels if _mark(p, c) == primary]
        weak = [side(p) for p in vowels if _mark(p, c) != primary]
        if not stressed or not weak or not sum(weak):
            return None
        return float(np.mean(stressed) / np.mean(weak))

    mine = ratio(lambda p: p.you.duration)  # type: ignore[union-attr]
    theirs = ratio(lambda p: p.ref.duration)  # type: ignore[union-attr]
    if mine is None or theirs is None or mine <= 0:
        return None
    return max(0.0, math.log2(theirs / mine))


def _mark(p: Pair, c: Comparison) -> str:
    assert p.ref is not None
    return p.ref.phone[len(c.accent.base(p.ref.phone)) :]


def _pace(both: Sequence[Pair]) -> float | None:
    mine = sum(p.you.duration for p in both if p.you)
    theirs = sum(p.ref.duration for p in both if p.ref)
    return abs(math.log2(mine / theirs)) if mine > 0 and theirs > 0 else None


# Tokens a consonant sound needs in a take for its share to count toward the worst one.
MIN_TOKENS = 3


def _worst(pairs: Sequence[Pair], hit: Callable[[Pair], bool], c: Comparison) -> float | None:
    """The share of `hit` in the sound where it's highest, over sounds with MIN_TOKENS or
    more: one sound always said wrong (every r) gives itself away however many others are
    right; averaged over all consonants it would hardly show."""
    by: dict[str, list[Pair]] = {}
    for p in pairs:
        assert p.ref is not None
        by.setdefault(c.accent.base(p.ref.phone), []).append(p)
    shares = [_share(ps, hit) or 0.0 for ps in by.values() if len(ps) >= MIN_TOKENS]
    return max(shares) if shares else _share(pairs, hit)


def _share(pairs: Sequence[Pair], hit: Callable[[Pair], bool]) -> float | None:
    return sum(map(hit, pairs)) / len(pairs) if pairs else None


def _mean(xs: Sequence[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def _rms(xs: Sequence[float]) -> float | None:
    return float(np.sqrt(np.mean(np.square(xs)))) if xs else None
