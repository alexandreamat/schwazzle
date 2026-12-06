"""Mispronunciation detection: the expected phones (from the aligner) set against the phones
a recogniser heard (recognize.py), by edit distance.

The two sequences are lined up with the fewest edits: keeping a phone (free when it matches
or is equivalent), a substitution, a deletion (expected, not heard) or an insertion (heard,
not expected). A vowel for a consonant costs more than a deletion plus an insertion, so the
lining-up never pairs sounds of different kinds.

A recogniser makes mistakes of its own, so a phone is only judged where the same recogniser,
on the native reference, heard what it should (see compare.py).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from schwazzle.recognize import Heard

# The vowel letters of the IPA chart (plus the r-coloured schwas): a symbol starting with
# one is a vowel or a diphthong, in any language.
IPA_VOWELS = frozenset("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ")


def is_vowel(ipa: str) -> bool:
    return bool(ipa) and ipa[0] in IPA_VOWELS


@dataclass(frozen=True)
class Verdict:
    heard: Heard | None  # what was heard in its place; None: nothing (a deletion)
    before: tuple[Heard, ...] = ()  # heard just before it, not expected (insertions)
    after: tuple[Heard, ...] = ()


def match(
    expected: Sequence[str],
    heard: Sequence[Heard],
    same: Callable[[str, str], bool],
) -> list[Verdict]:
    """One verdict per expected phone (IPA symbols, in order). An insertion between two
    expected phones goes to the one the recogniser wrote it in a word with: "eSpain" is
    [e] before /s/, "bigə street" is [ə] after /ɡ/."""
    n, m = len(expected), len(heard)
    if not n:
        return []

    def sub(i: int, j: int) -> float:
        e, h = expected[i], heard[j].ipa
        if same(e, h):
            return 0.0
        return 1.0 if is_vowel(e) == is_vowel(h) else 3.0

    cost = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = float(i)
    for j in range(1, m + 1):
        cost[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + sub(i - 1, j - 1),
                cost[i - 1][j] + 1,  # deletion
                cost[i][j - 1] + 1,  # insertion
            )
    # Walk back: kept[i] is the heard index for expected i (or None); extra[i] are the heard
    # indices inserted just before expected i (extra[n]: after the last).
    kept: list[int | None] = [None] * n
    extra: list[list[int]] = [[] for _ in range(n + 1)]
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + sub(i - 1, j - 1):
            kept[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            extra[i].insert(0, j - 1)
            j -= 1

    before: list[list[Heard]] = [[] for _ in range(n)]
    after: list[list[Heard]] = [[] for _ in range(n)]
    for i, inserted in enumerate(extra):
        prev = next((kept[k] for k in range(i - 1, -1, -1) if kept[k] is not None), None)
        for j in inserted:
            h = heard[j]
            same_word_as_prev = prev is not None and heard[prev].word == h.word
            if i > 0 and (i == n or same_word_as_prev):
                after[i - 1].append(h)
            else:
                before[i].append(h)
    return [
        Verdict(heard[k] if k is not None else None, tuple(before[i]), tuple(after[i]))
        for i, k in enumerate(kept)
    ]
