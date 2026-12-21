"""What to practice today: words and phrases dense in the focus sound.

The focus is one habit of a test's makeup (distance.makeup, `habits`): a sound said as
another, dropped, or a part with no single sound (word stress, pauses). Words come from the
accent's common words, most frequent first, mixing where in the word the sound falls; phrases
from its sentences, the densest in the sound first. With no sound, phrases only. Nothing here
knows a language: sounds are matched by their symbol through the accent's phones and the
aligner's dictionary.
"""

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from schwazzle.accent import Accent

WORDS = 6
PHRASES = 6
LONGEST = 14  # words in a phrase: short enough to say in one go
POSITIONS = ("initial", "middle", "final")

Variants = Mapping[str, Sequence[Sequence[str]]]  # word -> its pronunciations (phone labels)


@dataclass(frozen=True)
class Material:
    sound: str | None  # the IPA symbol practiced, if a single sound
    words: tuple[str, ...] = ()
    phrases: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)  # tokens of the sound per phrase

    def to_dict(self) -> dict[str, Any]:
        return {
            "sound": self.sound,
            "words": list(self.words),
            "phrases": list(self.phrases),
            "counts": self.counts,
        }


def tokens(text: str, sound: str, accent: Accent, variants: Variants) -> int | None:
    """How many times `sound` (an IPA symbol) is in `text`; None if a word isn't known or its
    pronunciations disagree on it."""
    n = 0
    for w in re.findall(r"[a-z']+", text.lower()):
        counts = {sum(accent.phone(x).ipa == sound for x in p) for p in variants.get(w, ())}
        if len(counts) != 1:
            return None
        n += counts.pop()
    return n


def _position(ps: Sequence[Sequence[str]], sound: str, accent: Accent) -> str | None:
    """Where `sound` is in the word, the same in every pronunciation; None if not."""
    places = set()
    for labels in ps:
        at = [i for i, x in enumerate(labels) if accent.phone(x).ipa == sound]
        if not at:
            return None
        places.add("initial" if at[0] == 0 else "final" if at[-1] == len(labels) - 1 else "middle")
    return places.pop() if len(places) == 1 else None


def material(
    accent: Accent,
    variants: Variants,
    sound: str | None,
    seed: str,
    sentences: Sequence[str] = (),
) -> Material:
    """Words and phrases for practicing `sound` (None: phrases only), varied by `seed` (a
    day, so each day brings others). `sentences`: where phrases come from (default: the
    accent's session sentences)."""
    rng = random.Random(seed)
    pool = [
        s
        for s in sentences or (accent.session.sentences if accent.session else ())
        if len(s.split()) <= LONGEST
    ]
    if sound is None:
        picked = rng.sample(pool, min(PHRASES, len(pool)))
        return Material(None, (), tuple(picked))
    by_place: dict[str, list[str]] = {p: [] for p in POSITIONS}
    for w in accent.words:
        ps = variants.get(w)
        place = _position(ps, sound, accent) if ps else None
        if place and len(by_place[place]) < 4 * WORDS:
            by_place[place].append(w)
    for ws in by_place.values():
        rng.shuffle(ws)
    words: list[str] = []
    while len(words) < WORDS and any(by_place.values()):
        for p in POSITIONS:
            if by_place[p] and len(words) < WORDS:
                words.append(by_place[p].pop(0))
    scored = []
    for s in pool:
        n = tokens(s, sound, accent, variants)
        if n:
            scored.append((n / len(s.split()), rng.random(), s, n))
    scored.sort(reverse=True)
    best = scored[: 3 * PHRASES]
    rng.shuffle(best)
    best = sorted(best[:PHRASES], key=lambda x: -x[0])
    phrases = tuple(s for _, _, s, _ in best)
    return Material(sound, tuple(words), phrases, {s: n for _, _, s, n in best})


CONFIRM = 5  # words said once each to confirm a habit
PAIRS = 8  # minimal pairs for a duel


@dataclass(frozen=True)
class Duel:
    sound: str  # the IPA symbol practiced
    other: str  # the one you say instead
    confirm: tuple[str, ...]  # words with the sound, said once each: is it a habit?
    pairs: tuple[tuple[str, str], ...]  # (word with the sound, the same word with the other)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sound": self.sound,
            "other": self.other,
            "confirm": list(self.confirm),
            "pairs": [list(p) for p in self.pairs],
        }


SHORTEST = 3  # letters: shorter entries are mostly interjections and abbreviations
COMMON = 3.5  # the least Zipf frequency (wordfreq: 3 = once per million words) of a partner


def pairs(
    accent: Accent, variants: Variants, sound: str, other: str, seed: str
) -> tuple[tuple[str, str], ...]:
    """Minimal pairs: one of the accent's common words with `sound`, and a word said alike
    but with `other` in its place (very, berry), in every pronunciation of both. The partner
    comes from the whole dictionary if common enough (wordfreq), a common word first, else
    the most frequent. Varied by `seed`."""
    from wordfreq import zipf_frequency

    lang = accent.code.split("-")[0]
    common = set(accent.words)

    def said(ps: Sequence[Sequence[str]]) -> frozenset[tuple[str, ...]]:
        return frozenset(tuple(accent.phone(x).ipa for x in p) for p in ps)

    alike: dict[frozenset[tuple[str, ...]], list[str]] = {}
    for w, ps in variants.items():
        if w.isalpha() and len(w) >= SHORTEST and w not in accent.avoid and ps:
            alike.setdefault(said(ps), []).append(w)
    found: dict[str, str] = {}
    for w in accent.words:
        mine = said(variants.get(w, ()))
        if not mine or not all(sound in p for p in mine):
            continue
        swapped = frozenset(tuple(other if x == sound else x for x in p) for p in mine)
        ranked = sorted(
            ((v in common, zipf_frequency(v, lang), v) for v in alike.get(swapped, ()) if v != w),
            reverse=True,
        )
        if ranked and (ranked[0][0] or ranked[0][1] >= COMMON):
            found[w] = ranked[0][2]
    out = sorted(found.items())
    random.Random(seed).shuffle(out)
    return tuple(out[:PAIRS])


def duel(accent: Accent, variants: Variants, sound: str, other: str, seed: str) -> Duel:
    """What a duel between `sound` and `other` needs: words to confirm the habit first, then
    the pairs."""
    words = material(accent, variants, sound, seed).words[:CONFIRM]
    return Duel(sound, other, words, pairs(accent, variants, sound, other, seed))
