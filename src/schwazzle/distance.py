"""How far a take is from the native model, one number per dimension of pronunciation.

The model is the native voice reading the same text (compare.py pairs its sounds with yours).
Each dimension is a raw distance in its own units, 0 when you match the model; the bench
page (benchview.py, bench.js) puts them on one scale by dividing by how much the bench's
real natives differ among themselves, and combines them.

The dimensions follow how pronunciation research splits an accent (segments, prosody,
fluency), each one thing to hear and train. The sounds are judged by the phone recognizer:
what it heard in place of each expected sound (recognize.py, mdd.py).
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from schwazzle.compare import Comparison, Pair

# id, name, unit: what one point of the raw distance is. In the anatomy of an accent
# (anatomy.yaml): segments, then prosody, then fluency. Each measures one thing you can hear
# and train, against the model voice reading the same text.
DIMENSIONS: tuple[tuple[str, str, str], ...] = (
    (
        "vowels",
        "Vowels",
        "your worst stressed vowel: the share of its tokens heard as another vowel",
    ),
    (
        "consonants",
        "Consonants",
        "your worst consonant: the share of its tokens heard as another sound",
    ),
    ("added", "Added sounds", "sounds heard that the text doesn't have, per word"),
    ("dropped", "Dropped consonants", "share of consonants not heard"),
    (
        "stress",
        "Word stress",
        "how much less stressed vowels outlast the others than in the model (1 = half as much)",
    ),
    (
        "weak",
        "Weak vowels",
        "share of unstressed vowels said full, heard as another vowel instead of reduced",
    ),
    (
        "intonation",
        "Intonation",
        "how unlike the model's the melody is, word by word (1 − correlation of word pitch)",
    ),
    ("pace", "Pace", "how much faster or slower than the model (1 = twice or half)"),
    ("pauses", "Pauses", "pauses between words where the model has none, per word"),
)


def measure(c: Comparison) -> dict[str, float | None]:
    """Each dimension's raw distance from the model; None where it can't be measured (no
    such sounds, or no phone recognizer for the dimensions that need it)."""
    both = [p for p in c.pairs if p.ref is not None and p.you is not None]
    is_vowel = c.accent.is_vowel
    vowels = [p for p in both if is_vowel(p.ref.phone)]  # type: ignore[union-attr]
    consonants = [p for p in both if p.checked and not is_vowel(p.ref.phone)]  # type: ignore[union-attr]
    words = {p.word for p in both if p.heard is not None}
    weak = [p for p in vowels if p.checked and _mark(p, c) == c.accent.weak_stress]
    full = [p for p in vowels if p.checked and _mark(p, c) != c.accent.weak_stress]
    out: dict[str, float | None] = {
        "vowels": _worst(full, substituted, c),
        "consonants": _worst(consonants, substituted, c),
        "added": (
            sum(("inserted-before" in p.codes) + ("inserted-after" in p.codes) for p in both)
            / len(words)
            if words
            else None
        ),
        "dropped": _share(consonants, lambda p: "deleted" in p.codes),
        "stress": _contrast(vowels, c),
        "weak": _share(weak, substituted) if c.accent.weak_stress else None,
        "intonation": _melody(vowels),
        "pace": _pace(both),
        "pauses": _pauses(both),
    }
    return {k: None if v is None else round(v, 4) for k, v in out.items()}


def to_dict() -> list[dict[str, Any]]:
    return [{"id": i, "name": n, "unit": u} for i, n, u in DIMENSIONS]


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


# A silence between words longer than this is a pause (s): the usual threshold in fluency
# research (250 ms; de Jong & Bosker 2013).
PAUSE = 0.25


def _pauses(both: Sequence[Pair]) -> float | None:
    """Pauses between words where the model makes none, per word: a gap of PAUSE or more
    between the end of one word and the start of the next in yours, under PAUSE in the
    model's (its pauses at commas and full stops are the text's, not yours to avoid)."""
    spans: dict[int, list[float]] = {}  # word -> ref start, ref end, your start, your end
    for p in both:
        assert p.ref is not None and p.you is not None
        s = spans.setdefault(p.ref.word_index, [math.inf, -math.inf, math.inf, -math.inf])
        s[0], s[1] = min(s[0], p.ref.start), max(s[1], p.ref.end)
        s[2], s[3] = min(s[2], p.you.start), max(s[3], p.you.end)
    if not spans:
        return None
    order = [spans[w] for w in sorted(spans)]
    extra = sum(
        b[2] - a[3] >= PAUSE and b[0] - a[1] < PAUSE for a, b in zip(order, order[1:], strict=False)
    )
    return extra / len(order)


def _mark(p: Pair, c: Comparison) -> str:
    assert p.ref is not None
    return p.ref.phone[len(c.accent.base(p.ref.phone)) :]


def _pace(both: Sequence[Pair]) -> float | None:
    mine = sum(p.you.duration for p in both if p.you)
    theirs = sum(p.ref.duration for p in both if p.ref)
    return abs(math.log2(mine / theirs)) if mine > 0 and theirs > 0 else None


def substituted(p: Pair) -> bool:
    return "substituted" in p.codes


# Tokens a sound needs in a take for its share to count toward the worst one.
MIN_TOKENS = 3


def _worst(pairs: Sequence[Pair], hit: Callable[[Pair], bool], c: Comparison) -> float | None:
    """The share of `hit` in the sound where it's highest, over sounds with MIN_TOKENS or
    more: one sound always said wrong (every r) gives itself away however many others are
    right; averaged over all of them it would hardly show."""
    by: dict[str, list[Pair]] = {}
    for p in pairs:
        assert p.ref is not None
        by.setdefault(c.accent.base(p.ref.phone), []).append(p)
    shares = [_share(ps, hit) or 0.0 for ps in by.values() if len(ps) >= MIN_TOKENS]
    return max(shares) if shares else _share(pairs, hit)


def _share(pairs: Sequence[Pair], hit: Callable[[Pair], bool]) -> float | None:
    return sum(map(hit, pairs)) / len(pairs) if pairs else None
