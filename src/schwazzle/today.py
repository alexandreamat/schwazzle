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

Pronunciations = Mapping[str, Sequence[str]]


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


def tokens(text: str, sound: str, accent: Accent, pronunciations: Pronunciations) -> int | None:
    """How many times `sound` (an IPA symbol) is in `text`; None if a word isn't known."""
    n = 0
    for w in re.findall(r"[a-z']+", text.lower()):
        labels = pronunciations.get(w)
        if labels is None:
            return None
        n += sum(accent.phone(x).ipa == sound for x in labels)
    return n


def _position(labels: Sequence[str], sound: str, accent: Accent) -> str | None:
    at = [i for i, x in enumerate(labels) if accent.phone(x).ipa == sound]
    if not at:
        return None
    if at[0] == 0:
        return "initial"
    return "final" if at[-1] == len(labels) - 1 else "middle"


def material(
    accent: Accent,
    pronunciations: Pronunciations,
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
        labels = pronunciations.get(w)
        place = _position(labels, sound, accent) if labels else None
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
        n = tokens(s, sound, accent, pronunciations)
        if n:
            scored.append((n / len(s.split()), rng.random(), s, n))
    scored.sort(reverse=True)
    best = scored[: 3 * PHRASES]
    rng.shuffle(best)
    best = sorted(best[:PHRASES], key=lambda x: -x[0])
    phrases = tuple(s for _, _, s, _ in best)
    return Material(sound, tuple(words), phrases, {s: n for _, _, s, n in best})
