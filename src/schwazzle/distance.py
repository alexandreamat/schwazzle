"""How far a take is from the native model, one number per dimension of pronunciation, and
the evidence behind each number.

The model is the native voice reading the same text (compare.py pairs its sounds with yours).
Each dimension is a raw distance in its own units, 0 when you match the model. Its evidence
is what was measured (the sounds, words or pauses it counted, with their times, to hear them)
and the calculation with the take's own numbers, so the page can show how each number came
about. scoring.py turns the raw distances into scores.

The dimensions follow how pronunciation research splits speech: segments (the single sounds),
prosody (stress and melody) and fluency (speed and pauses); each is one thing to hear and to
train. Sounds are judged by the phone recognizer: what it heard in place of each expected
sound (recognize.py, mdd.py), counted as substitutions, deletions and insertions, the usual
terms of mispronunciation detection.
"""

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from schwazzle.compare import Comparison, Pair
from schwazzle.measure import Analysis, Phone


@dataclass(frozen=True)
class Dimension:
    id: str
    name: str
    group: str  # GROUPS id it belongs to
    unit: str  # what one point of the raw distance is
    formula: str  # how the raw distance is calculated


# The tree the scores add up along: id, name, what it covers, parent ("": the top).
GROUPS: tuple[tuple[str, str, str, str], ...] = (
    ("segments", "Segments", "the single sounds", ""),
    ("vowels", "Vowels", "", "segments"),
    ("consonants", "Consonants", "", "segments"),
    ("prosody", "Prosody", "stress and melody, over several sounds", ""),
    ("fluency", "Fluency", "speed and pauses", ""),
)

DIMENSIONS: tuple[Dimension, ...] = (
    Dimension(
        "vowel_substitutions",
        "Vowel substitutions",
        "vowels",
        "share of your worst stressed vowel's tokens heard as another vowel",
        "max over vowel sounds (3 tokens or more) of: substituted ÷ tokens",
    ),
    Dimension(
        "weak_vowels",
        "Weak vowels said full",
        "vowels",
        "share of unstressed vowels heard as another vowel instead of reduced",
        "substituted ÷ unstressed vowels",
    ),
    Dimension(
        "consonant_substitutions",
        "Consonant substitutions",
        "consonants",
        "share of your worst consonant's tokens heard as another sound",
        "max over consonant sounds (3 tokens or more) of: substituted ÷ tokens",
    ),
    Dimension(
        "consonant_deletions",
        "Consonant deletions",
        "consonants",
        "share of consonants not heard",
        "deleted ÷ consonants",
    ),
    Dimension(
        "insertions",
        "Insertions",
        "segments",
        "sounds heard that the text doesn't have, per word",
        "insertions ÷ words",
    ),
    Dimension(
        "word_stress",
        "Word stress",
        "prosody",
        "how much less your stressed vowels outlast the others than the model's (octaves)",
        "max(0, log₂(model's ratio ÷ your ratio)), ratio = mean stressed ÷ mean unstressed "
        "vowel length",
    ),
    Dimension(
        "intonation",
        "Intonation",
        "prosody",
        "how far your pitch moves from native melodies, word by word (standard deviations "
        "of each voice's pitch)",
        "mean over words of: root mean square gap between your word's pitch curve and the "
        "nearest native voice's, 25 points per word (Cheng 2011)",
    ),
    Dimension(
        "pace",
        "Pace",
        "fluency",
        "how much faster or slower you speak than the model (octaves: 1 = twice or half)",
        "|log₂(your speaking time ÷ the model's)|, pauses left out",
    ),
    Dimension(
        "pauses",
        "Pauses",
        "fluency",
        "pauses between words where the model has none, per word",
        "pauses of 250 ms or more where the model's gap is shorter ÷ words",
    ),
)

type Span = tuple[float, float]


@dataclass(frozen=True)
class Row:
    cells: tuple[str, ...]
    hit: bool = False  # counted against you
    you: Span | None = None  # where to hear it (s)
    ref: Span | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cells": list(self.cells),
            "hit": self.hit,
            "you": _span(self.you),
            "ref": _span(self.ref),
        }


@dataclass(frozen=True)
class Measure:
    raw: float | None  # None: nothing here to measure (or no phone recognizer)
    steps: tuple[str, ...] = ()  # the calculation, with this take's numbers
    columns: tuple[str, ...] = ()
    rows: tuple[Row, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": None if self.raw is None else round(self.raw, 4),
            "steps": list(self.steps),
            "columns": list(self.columns),
            "rows": [r.to_dict() for r in self.rows],
        }


def measure(c: Comparison) -> dict[str, float | None]:
    """Each dimension's raw distance from the model; None where it can't be measured."""
    return {k: None if m.raw is None else round(m.raw, 4) for k, m in explain(c).items()}


def explain(c: Comparison) -> dict[str, Measure]:
    """Each dimension's raw distance with its evidence."""
    both = [p for p in c.pairs if p.ref is not None and p.you is not None]
    is_vowel = c.accent.is_vowel
    vowels = [p for p in both if is_vowel(_ref(p).phone)]
    consonants = [p for p in both if p.checked and not is_vowel(_ref(p).phone)]
    weak_mark = c.accent.weak_stress
    full = [p for p in vowels if p.checked and _mark(p, c) != weak_mark]
    weak = [p for p in vowels if p.checked and weak_mark and _mark(p, c) == weak_mark]
    return {
        "vowel_substitutions": _worst(full, c, "vowel"),
        "weak_vowels": _share(weak, c, substituted, "unstressed vowels", "heard as another"),
        "consonant_substitutions": _worst(consonants, c, "consonant"),
        "consonant_deletions": _share(consonants, c, deleted, "consonants", "not heard"),
        "insertions": _insertions(both, c),
        "word_stress": _stress(vowels, c),
        "intonation": _melody(c),
        "pace": _pace(both),
        "pauses": _pauses(both),
    }


def tree() -> dict[str, list[str]]:
    """Each group's dimensions, its subgroups' included."""

    def under(g: str) -> list[str]:
        subs = [i for i, _, _, parent in GROUPS if parent == g]
        return [d.id for d in DIMENSIONS if d.group == g] + [x for s in subs for x in under(s)]

    return {g: under(g) for g, _, _, _ in GROUPS}


def report(c: Comparison) -> dict[str, Any]:
    """The evidence of every dimension, and the score with every step to it (None until the
    accent's scoring is fitted)."""
    measures = explain(c)
    raw = {k: m.raw for k, m in measures.items()}
    model = c.accent.scoring
    grade = model.grade(raw, tree()) if model else None
    return {
        "dimensions": to_dict(),
        "evidence": {k: m.to_dict() for k, m in measures.items()},
        "grade": grade,
        "makeup": makeup(grade, measures, c) if grade else None,
    }


def makeup(grade: dict[str, Any], measures: dict[str, Measure], c: Comparison) -> dict[str, Any]:
    """What the take's gap to the natives is made of. Each dimension's gap: its cost above a
    typical native's (none below); a group's: the sum of its dimensions'; each with its share
    of the whole gap. And each dimension's findings: the sounds or words it counted against
    you, grouped by what was heard (a sound said as another, in how many of its tokens), the
    most frequent first."""
    gaps = {k: max(0.0, v["cost"] - v["typical"]) for k, v in grade["dimensions"].items()}
    whole = sum(gaps.values())

    def share(g: float) -> float:
        return round(g / whole, 4) if whole > 0 else 0.0

    groups = {g: sum(gaps[d] for d in ds if d in gaps) for g, ds in tree().items()}
    tokens = Counter(
        _sound(p, c) for p in c.pairs if p.ref is not None and p.you is not None and p.checked
    )
    dims = {
        k: {"gap": round(x, 4), "share": share(x), "findings": _findings(measures[k], tokens)}
        for k, x in gaps.items()
    }
    return {
        "gap": round(whole, 4),
        "groups": {g: {"gap": round(x, 4), "share": share(x)} for g, x in groups.items()},
        "dimensions": dims,
        "habits": _habits(dims),
    }


def _habits(dims: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The single things to practice, the costliest first: each finding of a dimension, with
    the dimension's share of the gap split among its findings by how often each showed (a
    dimension with a gap and no finding counts as one habit)."""
    out = []
    for k, d in dims.items():
        if d["share"] <= 0:
            continue
        fs = d["findings"] or [{"expected": None, "heard": None, "count": 1}]
        total = sum(int(f["count"]) for f in fs)
        for f in fs:
            out.append(
                {
                    "dimension": k,
                    "expected": f["expected"],
                    "heard": f["heard"],
                    "share": round(d["share"] * int(f["count"]) / total, 4),
                }
            )
    return sorted(out, key=lambda h: -float(h["share"]))


def _findings(m: Measure, tokens: Counter[str]) -> list[dict[str, Any]]:
    """The rows counted against you, grouped: by expected and heard sound for single sounds
    (with how many tokens that sound had), by what was heard for insertions, else as one
    group of words."""
    hits = [r for r in m.rows if r.hit]
    if not hits:
        return []
    by_sound = m.columns == TOKEN_COLUMNS or m.columns[:1] == ("word",) and len(m.columns) == 2
    groups: dict[tuple[str, ...], list[Row]] = {}
    for r in hits:
        groups.setdefault(tuple(r.cells[1:]) if by_sound else (), []).append(r)
    out = []
    for key, rows in groups.items():
        out.append(
            {
                "expected": key[0] if len(key) == 2 else None,
                "heard": key[-1] if key else None,
                "count": len(rows),
                "of": tokens.get(key[0]) if len(key) == 2 else None,
                "rows": [r.to_dict() for r in rows],
            }
        )
    return sorted(out, key=lambda f: -int(f["count"]))


def to_dict() -> dict[str, Any]:
    return {
        "groups": [{"id": i, "name": n, "about": a, "parent": p} for i, n, a, p in GROUPS],
        "dimensions": [asdict(d) for d in DIMENSIONS],
    }


def substituted(p: Pair) -> bool:
    return "substituted" in p.codes


def deleted(p: Pair) -> bool:
    return "deleted" in p.codes


def _ref(p: Pair) -> Phone:
    assert p.ref is not None
    return p.ref


def _you(p: Pair) -> Phone:
    assert p.you is not None
    return p.you


def _span(t: Span | None) -> list[float] | None:
    return None if t is None else [round(t[0], 3), round(t[1], 3)]


def _mark(p: Pair, c: Comparison) -> str:
    return _ref(p).phone[len(c.accent.base(_ref(p).phone)) :]


def _sound(p: Pair, c: Comparison) -> str:
    return "/" + c.accent.phone(_ref(p).phone).ipa + "/"


def _times(p: Pair) -> tuple[Span, Span]:
    return (_you(p).start, _you(p).end), (_ref(p).start, _ref(p).end)


def _token(p: Pair, c: Comparison, hit: bool) -> Row:
    heard = f"[{p.heard}]" if p.heard else "nothing"
    return Row((p.word, _sound(p, c), heard), hit, *_times(p))


TOKEN_COLUMNS = ("word", "expected", "heard")

# Tokens a sound needs in a take for its share to count toward the worst one.
MIN_TOKENS = 3


def _worst(pairs: Sequence[Pair], c: Comparison, kind: str) -> Measure:
    """The share of substitutions in the sound where it's highest, over sounds with
    MIN_TOKENS or more: one sound always said wrong (every r) gives itself away however many
    others are right; averaged over all of them it would hardly show. With no such sound, the
    share over all of them."""
    if not pairs:
        return Measure(None, (f"No {kind} judged: needs the phone recognizer.",))
    by: dict[str, list[Pair]] = {}
    for p in pairs:
        by.setdefault(c.accent.base(_ref(p).phone), []).append(p)
    counted = {k: ps for k, ps in by.items() if len(ps) >= MIN_TOKENS}
    if not counted:
        m = _share(pairs, c, substituted, f"{kind}s", "heard as another")
        note = f"No {kind} sound has {MIN_TOKENS} tokens: the share over all of them."
        return Measure(m.raw, (note, *m.steps), m.columns, m.rows)
    shares = {k: sum(map(substituted, ps)) / len(ps) for k, ps in counted.items()}
    order = sorted(shares, key=lambda k: -shares[k])
    steps = [
        f"{_sound(counted[k][0], c)}: {sum(map(substituted, counted[k]))} of {len(counted[k])}"
        f" heard as another = {shares[k]:.2f}"
        for k in order
        if shares[k] > 0
    ]
    worst = order[0]
    steps.append(
        f"Worst: {_sound(counted[worst][0], c)} = {shares[worst]:.2f}"
        if shares[worst]
        else f"Every {kind} sound with {MIN_TOKENS} tokens or more was heard right: 0"
    )
    shown = [p for p in pairs if substituted(p) or c.accent.base(_ref(p).phone) == worst]
    rows = tuple(_token(p, c, substituted(p)) for p in shown)
    return Measure(shares[worst], tuple(steps), TOKEN_COLUMNS, rows)


def _share(
    pairs: Sequence[Pair], c: Comparison, hit: Callable[[Pair], bool], what: str, verb: str
) -> Measure:
    if not pairs:
        return Measure(None, (f"No {what} judged: needs the phone recognizer.",))
    hits = [p for p in pairs if hit(p)]
    step = f"{len(hits)} of {len(pairs)} {what} {verb} = {len(hits) / len(pairs):.2f}"
    rows = tuple(_token(p, c, True) for p in hits)
    return Measure(len(hits) / len(pairs), (step,), TOKEN_COLUMNS, rows)


def _insertions(both: Sequence[Pair], c: Comparison) -> Measure:
    words = {_ref(p).word_index for p in both if p.heard is not None}
    if not words:
        return Measure(None, ("Needs the phone recognizer.",))
    rows = [
        Row((p.word, f"[{sound}] {where} {_sound(p, c)}"), True, *_times(p))
        for p in both
        for where, sound in (("before", p.inserted_before), ("after", p.inserted_after))
        if f"inserted-{where}" in p.codes
    ]
    step = f"{len(rows)} insertions ÷ {len(words)} words = {len(rows) / len(words):.2f}"
    columns = ("word", "heard, not in the text")
    return Measure(len(rows) / len(words), (step,), columns, tuple(rows))


def _stress(vowels: Sequence[Pair], c: Comparison) -> Measure:
    """How much less your stressed vowels (the dictionary's main stress) outlast the others
    than the model's do, in octaves: log2 of the model's stressed/unstressed length ratio over
    yours, 0 if yours contrast as much or more. Learners often give every vowel the same
    length ("ba-na-na"), where natives shorten the weak ones."""
    primary = c.accent.primary_stress
    stressed = [p for p in vowels if _mark(p, c) == primary]
    others = [p for p in vowels if _mark(p, c) != primary]
    if not primary or not stressed or not others:
        return Measure(None, ("Needs stressed and unstressed vowels.",))

    def ms(ps: Sequence[Pair], side: Callable[[Pair], Phone]) -> float:
        return 1000 * float(np.mean([side(p).duration for p in ps]))

    mine = ms(stressed, _you) / ms(others, _you)
    theirs = ms(stressed, _ref) / ms(others, _ref)
    raw = max(0.0, math.log2(theirs / mine))
    steps = (
        f"Model: stressed vowels {ms(stressed, _ref):.0f} ms ÷ unstressed "
        f"{ms(others, _ref):.0f} ms = {theirs:.2f}",
        f"You: stressed vowels {ms(stressed, _you):.0f} ms ÷ unstressed "
        f"{ms(others, _you):.0f} ms = {mine:.2f}",
        f"max(0, log₂({theirs:.2f} ÷ {mine:.2f})) = {raw:.2f}",
    )
    rows = tuple(
        Row(
            (
                p.word,
                _sound(p, c),
                "stressed" if _mark(p, c) == primary else "unstressed",
                f"{1000 * _ref(p).duration:.0f}",
                f"{1000 * _you(p).duration:.0f}",
            ),
            False,
            *_times(p),
        )
        for p in vowels
    )
    return Measure(raw, steps, ("word", "vowel", "stress", "model ms", "you ms"), rows)


# The melody (Cheng 2011, Pearson's read-aloud scoring): each word's pitch curve, sampled at
# POINTS even steps across the word, each voice in its own standard deviations around its own
# mean (semitones), so a deep voice compares with a high one and a lively with a flat one.
POINTS = 25
# Your words need this many voiced frames to have a curve.
MIN_VOICED = 3


def _curves(a: Analysis) -> dict[int, tuple[str, Span, np.ndarray]]:
    """Each word's pitch curve: word index -> word, span, POINTS values. The pitch between
    voiced frames (in s, t, k...) is drawn straight from one to the next, so only the pitch
    counts, not where the voice stops."""
    if len(a.pitch) < 2:
        return {}
    t = np.array([p[0] for p in a.pitch])
    st = 12 * np.log2(np.array([p[1] for p in a.pitch]))
    if st.std() == 0:
        return {}
    z = (st - st.mean()) / st.std()
    words: dict[int, list[Any]] = {}
    for ph in a.phones:
        if ph.word_index >= 0:
            w = words.setdefault(ph.word_index, [ph.word, ph.start, ph.end])
            w[1], w[2] = min(w[1], ph.start), max(w[2], ph.end)
    out = {}
    for i, (word, s, e) in words.items():
        if np.sum((t >= s) & (t <= e)) >= MIN_VOICED:
            out[i] = (word, (s, e), np.interp(np.linspace(s, e, POINTS), t, z))
    return out


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def _melody(c: Comparison) -> Measure:
    """The mean, over words, of how far your word's pitch curve is from the nearest native
    voice's (root mean square of the POINTS gaps, in standard deviations of each voice's
    pitch). Several native voices, the nearest per word: natives say a sentence with several
    valid melodies."""
    if c.yours is None or not c.natives:
        return Measure(None, ("Record the phrase again to measure this.",))
    mine = _curves(c.yours)
    theirs = [_curves(a) for a in c.natives]
    rows, gaps = [], []
    for i, (word, span, y) in mine.items():
        near = [
            (float(np.sqrt(np.mean((y - n[i][2]) ** 2))), k) for k, n in enumerate(theirs) if i in n
        ]
        if not near:
            continue
        gap, k = min(near)
        gaps.append(gap)
        ref = theirs[0][i][1] if i in theirs[0] else None
        rows.append(Row((word, f"voice {k + 1}", f"{gap:.2f}"), False, span, ref))
    if not gaps:
        return Measure(None, ("No word with a pitch in both.",))
    raw = float(np.mean(gaps))
    steps = (
        f"Each word's pitch at {POINTS} even steps, in standard deviations around each "
        f"voice's own mean; compared with {len(c.natives)} native voices (voice 1: the model)",
        "Per word: the root mean square gap to the nearest voice's curve",
        f"Mean over {len(gaps)} words = {raw:.2f}",
    )
    return Measure(raw, steps, ("word", "nearest", "gap (SD)"), tuple(rows))


def _pace(both: Sequence[Pair]) -> Measure:
    mine = sum(_you(p).duration for p in both)
    theirs = sum(_ref(p).duration for p in both)
    if mine <= 0 or theirs <= 0:
        return Measure(None, ("Nothing said.",))
    raw = abs(math.log2(mine / theirs))
    steps = (
        f"Your speaking time {mine:.2f} s, the model's {theirs:.2f} s (the sounds only, "
        "pauses left out)",
        f"|log₂({mine:.2f} ÷ {theirs:.2f})| = {raw:.2f}",
    )
    return Measure(raw, steps)


# A silence between words longer than this is a pause (s): the usual threshold in fluency
# research (250 ms; de Jong & Bosker 2013).
PAUSE = 0.25


def _pauses(both: Sequence[Pair]) -> Measure:
    """Pauses between words where the model makes none, per word: a gap of PAUSE or more
    between the end of one word and the start of the next in yours, under PAUSE in the
    model's (its pauses at commas and full stops are the text's, not yours to avoid)."""
    words: dict[int, list[Pair]] = {}
    for p in both:
        words.setdefault(_ref(p).word_index, []).append(p)
    if not words:
        return Measure(None, ("Nothing said.",))
    spans = [
        (ps[0].word, min(_ref(p).start for p in ps), max(_ref(p).end for p in ps),
         min(_you(p).start for p in ps), max(_you(p).end for p in ps))
        for _, ps in sorted(words.items())
    ]  # fmt: skip
    rows = []
    for a, b in zip(spans, spans[1:], strict=False):
        mine, theirs = b[3] - a[4], b[1] - a[2]
        if mine >= PAUSE:
            cells = (f"{a[0]} | {b[0]}", f"{1000 * max(0, theirs):.0f}", f"{1000 * mine:.0f}")
            rows.append(Row(cells, theirs < PAUSE, (a[4], b[3]), (a[2], b[1])))
    extra = sum(r.hit for r in rows)
    steps = (
        f"Pauses of {1000 * PAUSE:.0f} ms or more between your words: {len(rows)}; where "
        f"the model's gap is shorter: {extra}",
        f"{extra} ÷ {len(spans)} words = {extra / len(spans):.2f}",
    )
    return Measure(extra / len(spans), steps, ("between", "model ms", "you ms"), tuple(rows))
