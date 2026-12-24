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
    ("segmentals", "Segmentals", "the single sounds", ""),
    ("prosody", "Prosody", "stress, rhythm and melody, over several sounds", ""),
    ("fluency", "Fluency", "speed and pauses", ""),
    ("connected", "Connected speech", "how words run together", ""),
)

DIMENSIONS: tuple[Dimension, ...] = (
    Dimension(
        "vowels",
        "Vowels",
        "segmentals",
        "share of your vowels said wrong (heard as another or not heard), extra vowels included",
        "(vowels said wrong + extra vowels) ÷ vowels",
    ),
    Dimension(
        "consonants",
        "Consonants",
        "segmentals",
        "share of your consonants said wrong (heard as another or not heard), extra "
        "consonants included",
        "(consonants said wrong + extra consonants) ÷ consonants",
    ),
    Dimension(
        "word_stress",
        "Word stress",
        "prosody",
        "share of words whose strong syllable you put elsewhere",
        "content words where another vowel outweighs the stressed one in yours ÷ content "
        "words of 2 vowels or more the model stresses clearly (weight: log of length × "
        "loudness × pitch)",
    ),
    Dimension(
        "rhythm",
        "Rhythm",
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
        "how much slower you speak than the model (octaves: 1 = twice as long)",
        "max(0, log₂(your speaking time ÷ the model's)), pauses left out",
    ),
    Dimension(
        "pauses",
        "Pauses",
        "fluency",
        "pauses between words where the model has none, per word",
        "pauses of 250 ms or more where the model's gap is shorter ÷ words",
    ),
    Dimension(
        "connected",
        "Connected speech",
        "connected",
        "share of the places where the model runs sounds together and you don't",
        "(sounds said full where the model reduces them + words cut off from the one before "
        "where the model links them) ÷ such places in the model",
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
    # what the raw distance is over (sounds, words, places): its weight when lines are pooled
    chances: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": None if self.raw is None else round(self.raw, 4),
            "chances": self.chances,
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
    checked = [p for p in vowels if p.checked]
    extra = _extras(both, c)
    breaks = [e for e in extra if _breaks(e, c)]
    extra = [e for e in extra if not _breaks(e, c)]
    return {
        "vowels": _sounds(checked, [e for e in extra if e[2]], c, "vowel"),
        "consonants": _sounds(consonants, [e for e in extra if not e[2]], c, "consonant"),
        "word_stress": _placement(vowels, c),
        "rhythm": _rhythm(vowels, c),
        "intonation": _melody(c),
        "pace": _pace(both),
        "pauses": _pauses(both),
        "connected": _connected(both, breaks, c),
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
    return _makeup(grade, findings(measures, c))


def findings(measures: dict[str, Measure], c: Comparison) -> dict[str, list[dict[str, Any]]]:
    """Each dimension's findings in one take (makeup)."""
    tokens = Counter(
        _sound(p, c) for p in c.pairs if p.ref is not None and p.you is not None and p.checked
    )
    return {k: _findings(m, tokens) for k, m in measures.items()}


def _makeup(grade: dict[str, Any], found: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    gaps = {
        k: max(0.0, v["cost"] - v["typical"])
        for k, v in grade["dimensions"].items()
        if k in found  # a scoring fitted on other dimensions: only the shared ones
    }
    whole = sum(gaps.values())

    def share(g: float) -> float:
        return round(g / whole, 4) if whole > 0 else 0.0

    groups = {g: sum(gaps[d] for d in ds if d in gaps) for g, ds in tree().items()}
    dims = {
        k: {"gap": round(x, 4), "share": share(x), "findings": found[k]} for k, x in gaps.items()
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
    dimension with a gap and no finding counts as one habit). Findings of several lines that
    showed in one line only aren't habits (pooled_makeup)."""
    out = []
    for k, d in dims.items():
        if d["share"] <= 0:
            continue
        fs = d["findings"] or [{"expected": None, "heard": None, "count": 1}]
        total = sum(int(f["count"]) for f in fs)
        for f in fs:
            if f.get("sure") is False:
                continue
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


# Several lines read (the Accentometer), pooled into one take's worth. A line of random words,
# said one by one, shows only the single sounds and each word's stress: a list has no phrase
# to give rhythm, melody, pace, pauses or links.
IN_A_LIST = ("vowels", "consonants", "word_stress")
# A finding is sure, worth showing as an example and practicing, when it showed in this many
# lines: one slip in one line may be a slip, or the recognizer's.
SURE_LINES = 2

type Counted = dict[str, tuple[float | None, int]]  # dimension -> (raw, chances)


def counted(measures: dict[str, Measure]) -> Counted:
    return {k: (m.raw, m.chances) for k, m in measures.items()}


def pool(lines: Sequence[tuple[Counted, bool]]) -> dict[str, float | None]:
    """Each dimension's raw distance over several lines (each: its measures, and whether it
    is a list of words): the lines' own, averaged with their chances as weights, so a share
    becomes all the hits over all the chances. None where no line measured it."""
    out: dict[str, float | None] = {}
    for d in DIMENSIONS:
        num = den = 0.0
        for m, listed in lines:
            raw, n = m.get(d.id, (None, 0))
            if raw is None or n <= 0 or (listed and d.id not in IN_A_LIST):
                continue
            num, den = num + raw * n, den + n
        out[d.id] = num / den if den else None
    return out


def pooled_makeup(
    grade: dict[str, Any], lines: Sequence[tuple[int, dict[str, list[dict[str, Any]]]]]
) -> dict[str, Any]:
    """makeup over several lines (each: its index, its findings): the same sound said as
    the same other merged, its rows marked with their line, and sure when it showed in
    SURE_LINES lines or more."""
    merged: dict[str, dict[tuple[Any, Any], dict[str, Any]]] = {}
    for i, found in lines:
        for k, fs in found.items():
            for f in fs:
                m = merged.setdefault(k, {}).setdefault(
                    (f["expected"], f["heard"]),
                    {"expected": f["expected"], "heard": f["heard"], "count": 0, "of": None,
                     "rows": [], "lines": set()},
                )  # fmt: skip
                m["count"] += int(f["count"])
                if f["of"] is not None:
                    m["of"] = (m["of"] or 0) + int(f["of"])
                m["rows"] += [r | {"line": i} for r in f["rows"]]
                m["lines"].add(i)
    out: dict[str, list[dict[str, Any]]] = {}
    for d in DIMENSIONS:
        fs = [
            f | {"lines": len(f["lines"]), "sure": len(f["lines"]) >= SURE_LINES}
            for f in merged.get(d.id, {}).values()
        ]
        out[d.id] = sorted(fs, key=lambda f: (not f["sure"], -int(f["count"])))
    return _makeup(grade, out)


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

# IPA's vowel letters, to tell an extra sound's kind when the accent has no such phone.
IPA_VOWELS = frozenset("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ")

# An extra sound: the expected sound it came next to, before or after it, vowel, symbol.
type Extra = tuple[Pair, str, bool, str]


def wrong(p: Pair) -> bool:
    return substituted(p) or deleted(p)


def _extras(both: Sequence[Pair], c: Comparison) -> list[Extra]:
    """Every sound heard that the text doesn't have, one by one, with its kind."""
    out: list[Extra] = []
    for p in both:
        for where, heard in (("before", p.inserted_before), ("after", p.inserted_after)):
            if f"inserted-{where}" in p.codes:
                out += [(p, where, vowel, sym) for sym, vowel in _symbols(heard, c)]
    return out


def _symbols(heard: str, c: Comparison) -> list[tuple[str, bool]]:
    """`heard` (symbols run together) split into the accent's symbols, longest first, with
    whether each is a vowel."""
    known = {i.ipa: i.vowel for i in c.accent.phones.values() if i.ipa}
    out, i = [], 0
    while i < len(heard):
        sym = next((k for k in sorted(known, key=len, reverse=True) if heard.startswith(k, i)),
                   heard[i])  # fmt: skip
        out.append((sym, known.get(sym, sym[0] in IPA_VOWELS)))
        i += len(sym)
    return out


def _sounds(pairs: Sequence[Pair], extra: Sequence[Extra], c: Comparison, kind: str) -> Measure:
    """The sounds of one kind said wrong (heard as another sound, or not heard) and the extra
    ones, over all the sounds of that kind: a share, so one slip weighs as one sound."""
    if not pairs:
        return Measure(None, (f"No {kind} judged: needs the phone recognizer.",))
    hits = sum(map(wrong, pairs))
    raw = (hits + len(extra)) / len(pairs)
    steps = (
        f"{hits} {kind}s said wrong + {len(extra)} extra = {hits + len(extra)}",
        f"{hits + len(extra)} ÷ {len(pairs)} {kind}s = {raw:.2f}",
    )
    rows = [_token(p, c, True) for p in pairs if wrong(p)]
    rows += [
        Row((p.word, "nothing", f"[{sym}] {where} {_sound(p, c)}"), True, *_times(p))
        for p, where, _, sym in extra
    ]
    return Measure(raw, steps, TOKEN_COLUMNS, tuple(rows), len(pairs))


def _breaks(e: Extra, c: Comparison) -> bool:
    """An extra sound that cuts a word off from the one before: one of the accent's link
    breaks, heard just before a word's first sound (not the text's first word)."""
    p, where, _, sym = e
    first = p.ref is not None and p.ref.word_index > 0 and _first_in_word(p, c)
    return where == "before" and first and sym in c.accent.link_breaks


def _first_in_word(p: Pair, c: Comparison) -> bool:
    i = _ref(p).word_index
    return next(q for q in c.pairs if q.ref is not None and q.ref.word_index == i) is p


# A silence between words longer than this (s), shorter than a pause, cuts them apart; the
# aligner can't place silences shorter than 3 frames of 10 ms.
CUT = 0.04


def _connected(both: Sequence[Pair], breaks: Sequence[Extra], c: Comparison) -> Measure:
    """Where the model runs sounds together and you don't: a sound it says in a reduced form
    (accent.yaml, connected: a tapped t) that you say full, and a word it links to the one
    before (no silence) that you cut off (a silence of CUT to PAUSE, longer is a pause, or a
    link break such as a glottal stop)."""
    reduced = c.accent.reduced
    places = [
        p
        for p in both
        if p.ref_symbol and p.ref_symbol in reduced.get(c.accent.base(_ref(p).phone), ())
    ]
    rows = [
        Row((p.word, f"{_sound(p, c)} as [{p.ref_symbol}]", f"[{p.symbol or '-'}]"),
            True, *_times(p))
        for p in places
        if p.symbol and p.symbol not in reduced[c.accent.base(_ref(p).phone)]
    ]  # fmt: skip
    words: dict[int, list[Pair]] = {}
    for p in both:
        words.setdefault(_ref(p).word_index, []).append(p)
    order = sorted(words)
    broken = {_ref(e[0]).word_index for e in breaks}
    links = 0
    for i, j in zip(order, order[1:], strict=False):
        a, b = words[i], words[j]
        theirs = min(_ref(p).start for p in b) - max(_ref(p).end for p in a)
        if theirs > 0.001:
            continue  # the model doesn't link them
        links += 1
        mine = min(_you(p).start for p in b) - max(_you(p).end for p in a)
        if j in broken or CUT <= mine < PAUSE:
            how = f"{1000 * mine:.0f} ms" if j not in broken else "[ʔ]"
            you = (max(_you(p).end for p in a), min(_you(p).start for p in b))
            ref = (max(_ref(p).end for p in a), min(_ref(p).start for p in b))
            rows.append(Row((f"{a[0].word} | {b[0].word}", "linked", how), True, you, ref))
    total = len(places) + links
    if not total:
        return Measure(None, ("Nothing the model runs together here.",))
    raw = len(rows) / total
    steps = (
        f"The model reduces {len(places)} sounds and links {links} pairs of words",
        f"You don't in {len(rows)}: {len(rows)} ÷ {total} = {raw:.2f}",
    )
    return Measure(raw, steps, ("where", "the model", "you"), tuple(rows), total)


# A word's strong syllable is clear when its weight beats the next vowel's by this much (the
# log of 1.25: a quarter longer, louder or higher, or a mix): only words the model stresses
# clearly are counted, so a native's free choice isn't counted against you.
CLEAR = math.log(1.25)


def _placement(vowels: Sequence[Pair], c: Comparison) -> Measure:
    """Words whose strong syllable you put elsewhere: in yours another vowel of the word
    outweighs the one with the dictionary's main stress, where the model's stressed vowel
    clearly outweighs the others. A vowel's weight: the log of its length × loudness
    (amplitude) × pitch, the three cues of stress. Content words only: function words are
    weak in a sentence (accent.yaml)."""
    primary = c.accent.primary_stress
    if not primary:
        return Measure(None, ("The accent has no stress marks.",))
    words: dict[int, list[Pair]] = {}
    for p in vowels:
        if p.word.lower().strip(".,;:!?\"'") not in c.accent.function_words:
            words.setdefault(_ref(p).word_index, []).append(p)

    def weight(ph: Phone) -> float:
        loud = (ph.intensity or 0.0) / 8.686  # dB -> log amplitude
        return math.log(max(ph.duration, 1e-3)) + loud + (math.log(ph.f0) if ph.f0 else 0.0)

    def voiced(ps: Sequence[Pair]) -> bool:
        return all(_ref(p).f0 and _you(p).f0 for p in ps)

    counted, rows = 0, []
    for ps in words.values():
        main = [p for p in ps if _mark(p, c) == primary]
        if len(ps) < 2 or len(main) != 1 or not voiced(ps):
            continue
        others = [p for p in ps if p is not main[0]]
        if weight(_ref(main[0])) - max(weight(_ref(p)) for p in others) < CLEAR:
            continue
        counted += 1
        top = max(others, key=lambda p: weight(_you(p)))
        if weight(_you(top)) > weight(_you(main[0])):
            cells = (ps[0].word, _sound(main[0], c), _sound(top, c))
            rows.append(Row(cells, True, *_times(top)))
    if not counted:
        return Measure(None, ("No content word of 2 vowels or more stressed clearly here.",))
    steps = (
        f"Content words of 2 vowels or more the model stresses clearly: {counted}",
        f"Your strong syllable is another in {len(rows)}: {len(rows)} ÷ {counted} = "
        f"{len(rows) / counted:.2f}",
    )
    columns = ("word", "stressed", "your strongest")
    return Measure(len(rows) / counted, steps, columns, tuple(rows), counted)


def _rhythm(vowels: Sequence[Pair], c: Comparison) -> Measure:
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
    return Measure(raw, steps, ("word", "vowel", "stress", "model ms", "you ms"), rows, len(vowels))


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
    return Measure(raw, steps, ("word", "nearest", "gap (SD)"), tuple(rows), len(gaps))


def _pace(both: Sequence[Pair]) -> Measure:
    """How much slower than the model you speak, in octaves of speaking time: 0 at its pace
    or faster. Faster isn't counted: natives read faster than the model as often as not, and
    listeners hear slow, effortful speech as accented (Munro & Derwing 1998)."""
    mine = sum(_you(p).duration for p in both)
    theirs = sum(_ref(p).duration for p in both)
    if mine <= 0 or theirs <= 0:
        return Measure(None, ("Nothing said.",))
    raw = max(0.0, math.log2(mine / theirs))
    steps = (
        f"Your speaking time {mine:.2f} s, the model's {theirs:.2f} s (the sounds only, "
        "pauses left out)",
        f"Slower by log₂({mine:.2f} ÷ {theirs:.2f}), 0 if faster, = {raw:.2f}",
    )
    return Measure(raw, steps, chances=len(both))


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
    columns = ("between", "model ms", "you ms")
    return Measure(extra / len(spans), steps, columns, tuple(rows), len(spans))
