"""Speech habits: patterns in how you speak, found over many lines rather than in one take.

One take says "this a was long". A habit says "you keep your weak vowels long": the same
difference from the native speaker, again and again, across different words. The habits
session (api.Practice.habits_*) gives you lines to read: random common words, and whole
sentences for rhythm and intonation. Each line is compared with the reference voice
(compare.py), and every habit of the accent (habits.yaml) gets its chances from it:

- a chance is a word or a line where the habit could show: a th sound the recognizer could
  check, a vowel before a final b, d, g..., a statement whose pitch the native lets fall;
- a hit is a chance where it did show.

Whether a habit is yours is a question of rate, not of single hits: natives differ from
each other too, and measurements are noisy. So each habit has a tolerance, how often a
native speaker would show the same difference, and the rate of hits is estimated with a
beta-binomial model: starting from "any rate is equally likely", every chance makes the
rate's distribution narrower. The habit is

- found when the rate is above the tolerance with `confidence` (95%),
- cleared when it is below it with the same confidence,
- occasional when the rate is known well enough (its `confidence` interval narrower than
  PRECISION) but sits too near the tolerance for either: more likely above it than below;
  cleared if more likely below,

and a session must end: the confidence asked for eases as lines are read, down to EASED at
the last line (`progress` 1), where a habit still undecided is settled as occasional or
cleared, whichever is more likely. A habit never seen stays not seen.

each only once it was seen in `min_items` different words or sentences, so that one word
said oddly over and over does not make a habit. An outlier, one odd take, moves the rate a
little and decides nothing.

Prosodic measures, per line:
- word stress: the most prominent vowel of a word (longest, loudest and highest together);
- rhythm: nPVI, the average difference in length between one vowel and the next, as a
  share of their mean (0: all the same length; English about 60, Spanish about 30);
- pitch range: the spread of F0 (10th to 90th percentile) in semitones;
- final fall: pitch over the end of the last word, against the speaker's usual pitch;
- main emphasis (nucleus): the word with the biggest pitch movement;
- pauses: silence between two words.
"""

import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.stats import beta

from schwazzle import stress
from schwazzle.accent import Accent, Habit, Selector
from schwazzle.compare import MIN_MOVEMENT, Comparison, Pair
from schwazzle.measure import Analysis, Phone

# The kinds of habit habits.yaml can use.
KINDS = (
    # single sounds, from the comparison
    "substituted",  # recognizer heard another sound, or nothing
    "deleted",  # recognizer heard nothing
    "inserted_before",  # recognizer heard an extra sound just before it
    "inserted_after",
    "vowel",  # vowel quality differs
    "flat",  # diphthong hardly moves
    "devoiced",  # the reference's voiced sound, yours not
    "longer",  # duration ratio at least `threshold`
    "shorter",  # duration ratio at most `threshold`
    # words and lines
    "stress",  # another syllable is the most prominent in a word
    "rhythm",  # nPVI at least `threshold` points below the reference's
    "range",  # pitch range at most `threshold` times the reference's
    "fall",  # the reference falls `threshold` st at the end, you don't
    "nucleus",  # the biggest pitch movement on another word
    "pauses",  # a pause of `threshold` s where the reference has none
    "connected",  # the native says a sound otherwise than the dictionary (in a phrase: linked,
    #               dropped, weakened); you say the dictionary's
    "unaspirated",  # voice onset time at most `threshold` times the reference's (p, t, k)
    "merger",  # two vowels (`phones`, exactly two) at most `threshold` times as far apart
    #            as in the reference: said alike
)
# Kinds that need the phone recognizer.
RECOGNIZED = frozenset({"substituted", "deleted", "inserted_before", "inserted_after"})
# How a habit is corrected, to measure how much it costs you on the accent score
# (api.Practice.habits_diagnosis): these by resynthesis (resynth.FIXES) of the stretches
# where it showed, or of whole lines for WHOLE_LINE kinds. The others change a consonant or
# its voicing, which resynthesis can't do: their words are muted instead.
CORRECTIONS: dict[str, tuple[str, ...]] = {
    "vowel": ("vowels",),
    "flat": ("vowels",),
    "longer": ("duration",),
    "shorter": ("duration",),
    "pauses": ("duration",),
    "rhythm": ("duration",),
    "stress": ("duration", "intonation"),
    "range": ("intonation",),
    "fall": ("intonation",),
    "nucleus": ("intonation",),
    "merger": ("vowels",),
}
WHOLE_LINE = frozenset({"rhythm", "range", "nucleus"})
DEFAULTS = {"longer": 1.5, "shorter": 0.75, "rhythm": 10.0, "range": 0.7, "fall": 2.0}
DEFAULTS |= {"pauses": 0.25, "merger": 0.5, "unaspirated": 0.5}
# Aspiration: the reference's voice onset must be at least this long (s) for a chance: a
# stop the native didn't aspirate tells nothing.
ASPIRATED = 0.04
# Mergers: how far apart (in SD of the speaker's vowels, F1 and F2) the reference must keep
# the two vowels for a chance: a pair the reference itself says alike tells nothing.
MIN_CONTRAST = 0.8

# Prosody: fewest vowels for a rhythm measure, fewest voiced frames for a pitch measure,
# least pitch range of the reference for "flat pitch" to have a chance, and the longest gap
# that counts as no pause in the reference. The nucleus is measured in stress.py.
MIN_VOWELS, MIN_FRAMES, MIN_RANGE, NO_PAUSE = 6, 5, 3.0, 0.08
# Share of the last word's voiced frames, from its end, whose pitch is the final pitch.
FINAL_SHARE = 0.4
# Voicing: the reference's sound must be voiced at least this much for a chance; yours
# counts as voiceless below SILENT (the same limits as compare.py's voicing notes).
VOICED, SILENT = 0.5, 0.3
EXAMPLES = 4  # hits kept per habit, newest first, each in another word or sentence


@dataclass(frozen=True)
class Line:
    """One line to read: random words, or a sentence."""

    kind: str  # "words" or "sentence"
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "text": self.text}


@dataclass(frozen=True)
class Observation:
    """One chance for a habit in one line, and whether it showed."""

    habit: str
    item: str  # the word or sentence: chances in different items count as independent
    hit: bool
    value: float | None = None  # what was measured, where there is one number
    detail: str = ""  # what was heard instead, in IPA
    ref_time: tuple[float, float] | None = None  # where, in seconds
    you_time: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "habit": self.habit,
            "item": self.item,
            "hit": self.hit,
            "value": None if self.value is None else round(self.value, 3),
            "detail": self.detail,
            "ref_time": list(self.ref_time) if self.ref_time else None,
            "you_time": list(self.you_time) if self.you_time else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Observation":
        def span(x: Any) -> tuple[float, float] | None:
            return (float(x[0]), float(x[1])) if x else None

        return cls(
            str(d["habit"]),
            str(d["item"]),
            bool(d["hit"]),
            None if d.get("value") is None else float(d["value"]),
            str(d.get("detail", "")),
            span(d.get("ref_time")),
            span(d.get("you_time")),
        )


@dataclass(frozen=True)
class Example:
    """A hit, where it can be heard: in line `line` of the session."""

    line: int
    observation: Observation

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, **self.observation.to_dict()}


@dataclass(frozen=True)
class Standing:
    """What the evidence so far says about one habit.

    state: waiting (no chance yet), checking, found, occasional, cleared, unavailable (needs
    the phone recognizer, which isn't running), or unreliable (habits.yaml: not counted).
    """

    habit: Habit
    state: str
    chances: int
    hits: int
    items: int  # different words or sentences among the chances
    p: float  # probability that the habit's rate is above its tolerance
    examples: tuple[Example, ...]

    @property
    def rate(self) -> float:
        """The rate's best estimate (the mean of its distribution)."""
        return (self.hits + 1) / (self.chances + 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.habit.to_dict(),
            "state": self.state,
            "chances": self.chances,
            "hits": self.hits,
            "items": self.items,
            "rate": round(self.rate, 3),
            "p": round(self.p, 3),
            "examples": [e.to_dict() for e in self.examples],
        }


# ---------- material ----------


type Pronunciations = Mapping[str, Sequence[str]]  # word -> phone labels (the aligner's)

# Line choice: words drawn at random as candidates for a word line, sentences for a
# sentence line, and the most chances that count for one habit in one line (so a line
# serves several habits rather than one).
WORD_CANDIDATES, SENTENCE_CANDIDATES, LINE_CAP = 60, 20, 3


def plan(accent: Accent, rng: random.Random, n: int) -> list[Line]:
    """`n` random lines to read, alternating common words and sentences (extend with no
    standings)."""
    return extend(accent, [], rng, n)


def extend(
    accent: Accent,
    lines: Sequence[Line],
    rng: random.Random,
    n: int,
    standings: Iterable[Standing] = (),
    pronunciations: Pronunciations | None = None,
) -> list[Line]:
    """`n` more lines after `lines`, alternating common words and sentences. Words don't
    repeat until all have been used, nor sentences. With `standings` and the words'
    `pronunciations`, the lines are chosen to give chances to the habits still undecided,
    most to those with the fewest chances so far, for the time it takes to read them;
    otherwise at random."""
    session = accent.session
    if session is None or not accent.words or not session.sentences:
        raise ValueError(f"the habits session isn't set up for {accent.name}")
    need = {s.habit.id: _need(s) for s in standings}
    habits = [h for h in accent.habits if need.get(h.id, 0) > 0]
    guided = bool(habits and pronunciations)
    lines = list(lines)
    out: list[Line] = []
    for _ in range(n):
        done = lines + out
        if len(done) % 2 == 0:
            used = {w for x in done if x.kind == "words" for w in x.text.split(", ")}
            pool = [w for w in accent.words if w not in used]
            if len(pool) < session.words_per_line:
                pool = list(accent.words)
            if not guided:
                words = rng.sample(pool, session.words_per_line)
            else:
                assert pronunciations is not None
                candidates = rng.sample(pool, min(WORD_CANDIDATES, len(pool)))
                words = []
                for _ in range(session.words_per_line):
                    best = max(
                        candidates,
                        key=lambda w: _value(
                            Line("words", ", ".join([*words, w])), habits, need, pronunciations,
                            accent,
                        ) + rng.random() * 1e-6,
                    )  # fmt: skip
                    words.append(best)
                    candidates.remove(best)
            out.append(Line("words", ", ".join(words)))
        else:
            used = {x.text for x in done if x.kind == "sentence"}
            pool = [t for t in session.sentences if t not in used] or list(session.sentences)
            if not guided:
                out.append(Line("sentence", rng.choice(pool)))
                continue
            assert pronunciations is not None
            drawn = rng.sample(pool, min(SENTENCE_CANDIDATES, len(pool)))
            out.append(
                max(
                    (Line("sentence", t) for t in drawn),
                    key=lambda x: (
                        _value(x, habits, need, pronunciations, accent) + rng.random() * 1e-6
                    ),
                )
            )
    return out


def _need(s: Standing) -> float:
    """How much a habit wants more chances: none once decided, then less with each one."""
    return 0.0 if s.state in DECIDED else 1 / math.sqrt(1 + s.chances)


def _value(
    line: Line,
    habits: Sequence[Habit],
    need: Mapping[str, float],
    pronunciations: Pronunciations,
    accent: Accent,
) -> float:
    """What reading `line` is worth: chances for the habits that need them, per syllable
    (vowel), about the time it takes to say."""
    sounds = _pronounce(line.text, pronunciations)
    total = sum(
        need[h.id] * min(LINE_CAP, expected_chances(h, line, sounds, accent)) for h in habits
    )
    return total / max(1, sum(accent.is_vowel(p.phone) for p in sounds))


@dataclass(frozen=True)
class _Sound:
    """A sound of a line not yet read, from the dictionary: enough for selectors."""

    phone: str
    word_index: int


def _pronounce(text: str, pronunciations: Pronunciations) -> list[_Sound]:
    """The sounds of `text`, word by word; a word the dictionary lacks has none."""
    words = re.findall(r"[\w']+", text.lower())
    return [_Sound(p, i) for i, w in enumerate(words) for p in pronunciations.get(w, ())]


def expected_chances(h: Habit, line: Line, sounds: Sequence[_Sound], accent: Accent) -> int:
    """About how many chances habit `h` would get from reading `line`, whose dictionary
    pronunciation is `sounds`: an estimate, as the reference may say a word otherwise, and
    some chances depend on the recordings (a clear stress, a voiced sound...)."""
    if h.lines != "all" and (h.lines == "words") != (line.kind == "words"):
        return 0
    vowels = [p for p in sounds if accent.is_vowel(p.phone)]
    n_words = len({p.word_index for p in sounds})
    match h.kind:
        case "stress":
            per_word: dict[int, int] = {}
            for p in vowels:
                per_word[p.word_index] = per_word.get(p.word_index, 0) + 1
            return sum(n >= 2 for n in per_word.values())
        case "rhythm":
            return int(len(vowels) >= MIN_VOWELS)
        case "range" | "fall" | "nucleus":
            return int(bool(vowels))
        case "pauses":
            return max(0, n_words - 1)
        case "merger":
            said = {accent.base(p.phone) for p in vowels}
            return int(set(h.select.phones) <= said)
    where = _Positions(sounds, accent)
    return sum(where.selects(h.select, p) for p in sounds)


# ---------- chances and hits ----------


def observe(
    habits: Iterable[Habit],
    line: Line,
    comparison: Comparison,
    ref: Analysis,
    you: Analysis,
    accent: Accent,
) -> list[Observation]:
    """Every chance for every habit in one line, with its outcome."""
    out: list[Observation] = []
    where = _Positions(ref.phones, accent)
    for h in habits:
        if h.lines != "all" and (h.lines == "words") != (line.kind == "words"):
            continue
        if h.kind not in KINDS:
            raise ValueError(f"habit {h.id}: unknown kind {h.kind!r}")
        threshold = h.threshold if h.threshold is not None else DEFAULTS.get(h.kind, 0.0)
        if h.kind in _LINE_KINDS:
            out += _LINE_KINDS[h.kind](h, threshold, line, comparison, ref, you, accent)
            continue
        for p in comparison.pairs:
            if p.ref is None or p.you is None or not where.selects(h.select, p.ref):
                continue
            o = _sound(h, threshold, p, accent)
            if o is not None:
                out.append(o)
    return out


def _sound(h: Habit, threshold: float, p: Pair, accent: Accent) -> Observation | None:
    """The outcome of one sound for a habit about single sounds; None: no chance here."""
    r, y = p.ref, p.you
    assert r is not None and y is not None
    codes = set(p.codes)
    hit: bool
    value: float | None = None
    detail = ""
    match h.kind:
        case "substituted" | "deleted":
            if not p.checked:  # no recognizer, or it misheard the reference too
                return None
            hit = "deleted" in codes or (h.kind == "substituted" and "substituted" in codes)
            detail = f"[{p.heard}]" if p.heard else "nothing"
        case "inserted_before" | "inserted_after":
            if p.heard is None:
                return None
            before = h.kind == "inserted_before"
            hit = ("inserted-before" if before else "inserted-after") in codes
            detail = p.inserted_before if before else p.inserted_after
        case "vowel":
            if not (r.formants_z and y.formants_z):
                return None
            hit = "vowel" in codes
            # how far yours lands from the native's, in z-scored F1/F2 (speaker-normalized)
            value = math.dist(r.formants_z[:2], y.formants_z[:2])
        case "flat":
            if not (r.track_z and y.track_z) or math.dist(*r.track_z) < MIN_MOVEMENT:
                return None
            hit, value = "flat" in codes, math.dist(*y.track_z) / math.dist(*r.track_z)
        case "devoiced":
            if r.voicing < VOICED:
                return None
            hit, value = y.voicing < SILENT, y.voicing
        case "longer" | "shorter":
            if p.duration_ratio is None:
                return None
            value = p.duration_ratio
            hit = value >= threshold if h.kind == "longer" else value <= threshold
        case "unaspirated":
            if r.vot is None or y.vot is None or r.vot < ASPIRATED:
                return None
            value = y.vot / r.vot
            hit = value <= threshold
            detail = f"{y.vot * 1000:.0f} ms (native {r.vot * 1000:.0f})"
        case "connected":
            # the recognizer heard the native say it otherwise than the dictionary (or not at
            # all): what a phrase does to a word. A hit: you said the dictionary's sound.
            expected = accent.phone(y.phone).ipa
            if p.heard is None or p.ref_heard is None or p.checked or p.ref_heard == expected:
                return None
            hit = p.heard == expected
            detail = f"native [{p.ref_heard or 'nothing'}], you [{p.heard or 'nothing'}]"
        case _:
            return None
    return Observation(h.id, p.word.lower(), hit, value, detail, (r.start, r.end), (y.start, y.end))


class _Placed(Protocol):
    @property
    def phone(self) -> str: ...
    @property
    def word_index(self) -> int: ...


class _Positions:
    """Where each phone of a line sits in its word, for selectors."""

    def __init__(self, phones: Sequence[_Placed], accent: Accent) -> None:
        self.accent = accent
        self.index = {id(p): i for i, p in enumerate(phones)}
        self.phones = phones

    def _neighbor(self, p: _Placed, step: int) -> _Placed | None:
        i = self.index[id(p)] + step
        if 0 <= i < len(self.phones) and self.phones[i].word_index == p.word_index:
            return self.phones[i]
        return None

    def selects(self, s: Selector, p: _Placed) -> bool:
        a = self.accent
        if s.phones and not any(_label_matches(spec, p.phone, a) for spec in s.phones):
            return False
        if s.stress and (p.phone[len(a.base(p.phone)) :] or "-") not in s.stress:
            return False
        if s.position == "initial" and self._neighbor(p, -1) is not None:
            return False
        if s.position == "final" and self._neighbor(p, 1) is not None:
            return False
        for sub, step in ((s.before, 1), (s.after, -1)):
            if sub is not None:
                q = self._neighbor(p, step)
                if q is None or not self.selects(sub, q):
                    return False
        return True


def _label_matches(spec: str, label: str, accent: Accent) -> bool:
    if spec == "vowels":
        return accent.is_vowel(label)
    if spec == "consonants":
        return not accent.is_vowel(label)
    return spec in (label, accent.base(label))


# ---------- prosody: words and lines ----------


def _words(a: Analysis) -> dict[int, list[Phone]]:
    out: dict[int, list[Phone]] = {}
    for p in a.phones:
        if p.word_index >= 0:
            out.setdefault(p.word_index, []).append(p)
    return out


def _span(phones: Sequence[Phone]) -> tuple[float, float]:
    return (phones[0].start, phones[-1].end)


def _semitones(a: Analysis, t0: float, t1: float) -> np.ndarray:
    """F0 of the voiced frames in [t0, t1), in semitones from the speaker's usual pitch."""
    median = a.median_f0
    if median is None:
        return np.zeros(0)
    f = np.array([f for t, f in a.pitch if t0 <= t < t1])
    return 12 * np.log2(f / median) if f.size else np.zeros(0)


def _stress(
    h: Habit, _t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    """Per word of two or more vowels (stress.py): a chance where the reference's most
    prominent vowel is the one with the main stress in the dictionary; a hit where yours is
    another."""
    out = []
    for w in c.stress:
        if w.dictionary is None or w.ref_top != w.dictionary:
            continue
        detail = f"syllable {w.you_top + 1} of {len(w.you)}"
        out.append(
            Observation(
                h.id, w.word.lower(), w.you_top != w.ref_top, None, detail, w.ref_time, w.you_time
            )
        )
    return out


def npvi(durations: Sequence[float]) -> float:
    """Normalized pairwise variability index: 100 times the mean of |d1 - d2| / mean(d1, d2)
    over neighboring durations."""
    d = np.asarray(durations, dtype=float)
    return float(100 * np.mean(np.abs(np.diff(d)) / ((d[:-1] + d[1:]) / 2)))


def _rhythm(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    rv = [p.duration for p in ref.phones if accent.is_vowel(p.phone)]
    yv = [p.duration for p in you.phones if accent.is_vowel(p.phone)]
    if len(rv) < MIN_VOWELS or len(yv) < MIN_VOWELS:
        return []
    mine, theirs = npvi(yv), npvi(rv)
    detail = f"{mine:.0f} (native {theirs:.0f})"
    spans = _line_span(ref), _line_span(you)
    return [Observation(h.id, line.text, mine <= theirs - t, mine - theirs, detail, *spans)]


def _line_span(a: Analysis) -> tuple[float, float] | None:
    spoken = [p for p in a.phones if p.word_index >= 0]
    return _span(spoken) if spoken else None


def _range(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    rs, ys = _line_span(ref), _line_span(you)
    if rs is None or ys is None:
        return []
    r, y = _semitones(ref, *rs), _semitones(you, *ys)
    if r.size < MIN_FRAMES or y.size < MIN_FRAMES:
        return []
    theirs, mine = _spread(r), _spread(y)
    if theirs < MIN_RANGE:
        return []
    detail = f"{mine:.0f} st (native {theirs:.0f})"
    return [Observation(h.id, line.text, mine <= t * theirs, mine / theirs, detail, rs, ys)]


def _spread(st: np.ndarray) -> float:
    """Pitch range: 10th to 90th percentile, so a few mistracked frames don't count."""
    return float(np.subtract(*np.percentile(st, [90, 10])))


def _final(a: Analysis) -> tuple[float, tuple[float, float]] | None:
    """Median pitch over the end of the last word's voice (its last FINAL_SHARE of voiced
    frames: the word may end in consonants without voice), and that stretch."""
    words = _words(a)
    median = a.median_f0
    if not words or median is None:
        return None
    s0, s1 = _span(words[max(words)])
    frames = [(t, f) for t, f in a.pitch if s0 <= t < s1]
    if len(frames) < MIN_FRAMES:
        return None
    end = frames[-max(MIN_FRAMES // 2 + 1, round(FINAL_SHARE * len(frames))) :]
    st = 12 * np.log2(np.array([f for _, f in end]) / median)
    return float(np.median(st)), (end[0][0], end[-1][0])


def _fall(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    if not line.text.rstrip().endswith("."):
        return []
    r, y = _final(ref), _final(you)
    if r is None or y is None or r[0] > -t:
        return []
    detail = f"{y[0]:+.0f} st (native {r[0]:+.0f})"
    return [Observation(h.id, line.text, y[0] > -t / 2, y[0], detail, r[1], y[1])]


def _nucleus(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    ref_words, you_words = _words(ref), _words(you)
    shared = sorted(set(ref_words) & set(you_words))
    if len(shared) < stress.MIN_WORDS:
        return []
    rm, ym = stress.movements(ref), stress.movements(you)
    rm, ym = {w: rm[w] for w in shared}, {w: ym[w] for w in shared}
    first, second = sorted(rm.values(), reverse=True)[:2]
    if first <= 0 or first < stress.CLEAR_EMPHASIS * second:
        return []
    r_top, y_top = max(rm, key=lambda w: rm[w]), max(ym, key=lambda w: ym[w])
    detail = f"{you_words[y_top][0].word} (native {ref_words[r_top][0].word})"
    rs, ys = _span(ref_words[r_top]), _span(you_words[y_top])
    return [Observation(h.id, line.text, y_top != r_top, None, detail, rs, ys)]


def _pauses(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    """Per boundary between two words with no pause in the reference and no punctuation in
    the text (where a pause is natural)."""
    ref_words, you_words = _words(ref), _words(you)
    tokens = line.text.split()
    marked = len(tokens) == len(ref_words)  # can tell which boundaries have punctuation
    out = []
    for w in sorted(ref_words):
        nxt = w + 1
        if nxt not in ref_words or w not in you_words or nxt not in you_words:
            continue
        if marked and not tokens[w][-1].isalnum():
            continue
        r_gap = ref_words[nxt][0].start - ref_words[w][-1].end
        y_gap = you_words[nxt][0].start - you_words[w][-1].end
        if r_gap > NO_PAUSE:
            continue
        item = f"{ref_words[w][0].word} {ref_words[nxt][0].word}".lower()
        rs = (ref_words[w][-1].end, ref_words[nxt][0].start)
        ys = (you_words[w][-1].end, you_words[nxt][0].start)
        out.append(Observation(h.id, item, y_gap >= t, y_gap, f"{y_gap:.2f} s", rs, ys))
    return out


def _merger(
    h: Habit, t: float, line: Line, c: Comparison, ref: Analysis, you: Analysis, accent: Accent
) -> list[Observation]:
    """Two vowels American English keeps apart: how far apart you keep them (the distance
    between your mean of each, F1 and F2 in SD of your own vowels), against the reference
    saying the same line. Within each speaker, so a different voice doesn't count."""
    if len(h.select.phones) != 2:
        raise ValueError(f"habit {h.id}: a merger names exactly two phones")
    first, second = h.select.phones
    if accent.base(second) in accent.merged_with(first):  # a merger switched on in settings
        return []

    def centers(a: Analysis) -> tuple[np.ndarray, np.ndarray, tuple[float, float]] | None:
        tokens = []
        for label in (first, second):
            ps = [
                p
                for p in a.phones
                if p.formants_z
                and accent.base(p.phone) == label
                and (not h.select.stress or p.phone[len(label) :] in h.select.stress)
            ]
            if not ps:
                return None
            tokens.append(ps)
        a_, b_ = (np.mean([p.formants_z[:2] for p in ps if p.formants_z], axis=0) for ps in tokens)
        everyone = sorted((p for ps in tokens for p in ps), key=lambda p: p.start)
        return a_, b_, (everyone[0].start, everyone[-1].end)

    r, y = centers(ref), centers(you)
    if r is None or y is None:
        return []
    theirs, mine = float(np.linalg.norm(r[0] - r[1])), float(np.linalg.norm(y[0] - y[1]))
    if theirs < MIN_CONTRAST:
        return []
    detail = f"{mine:.1f} SD apart (native {theirs:.1f})"
    return [Observation(h.id, line.text, mine <= t * theirs, mine / theirs, detail, r[2], y[2])]


_LINE_KINDS = {
    "stress": _stress,
    "rhythm": _rhythm,
    "range": _range,
    "fall": _fall,
    "nucleus": _nucleus,
    "pauses": _pauses,
    "merger": _merger,
}


# ---------- statistics ----------


# How narrow the rate's interval must be to decide a habit that sits near its tolerance.
PRECISION = 0.3
# The confidence asked for at the end of a session.
EASED = 0.75


def judge(
    h: Habit,
    seen: Sequence[tuple[int, Observation]],
    *,
    confidence: float,
    min_items: int,
    recognized: bool = True,
    progress: float = 0.0,
) -> Standing:
    """Where the evidence stands on habit `h`. `seen`: (line, observation) of this habit.
    `recognized`: whether the phone recognizer ran on any line. `progress`: how far the
    session is, 0 to 1 (its last line)."""
    progress = min(1.0, progress)
    confidence -= (confidence - min(confidence, EASED)) * progress
    chances = len(seen)
    hits = sum(o.hit for _, o in seen)
    items = len({o.item for _, o in seen})
    # The rate's distribution: beta(1 + hits, 1 + misses), from a flat start.
    a, b = 1 + hits, 1 + chances - hits
    p = float(beta.sf(h.tolerance, a, b))
    low, high = beta.interval(confidence, a, b)
    if not h.reliable:
        state = "unreliable"
    elif h.kind in RECOGNIZED and not recognized:
        state = "unavailable"
    elif not chances:
        state = "waiting"
    elif items >= min_items and p >= confidence:
        state = "found"
    elif items >= min_items and p <= 1 - confidence:
        state = "cleared"
    elif (items >= min_items and high - low <= PRECISION) or progress == 1:
        state = "occasional" if p >= 0.5 else "cleared"
    else:
        state = "checking"
    examples: list[Example] = []  # the newest hit in each word or sentence
    for line, o in reversed(seen):
        if (
            o.hit
            and len(examples) < EXAMPLES
            and all(e.observation.item != o.item for e in examples)
        ):
            examples.append(Example(line, o))
    return Standing(h, state, chances, hits, items, p, tuple(examples))


DECIDED = frozenset({"found", "occasional", "cleared", "unavailable", "unreliable"})


# ---------- the Schwazzle score ----------

# How many chances' worth of belief that a habit sits at its tolerance: a habit seen in one
# or two chances barely moves the score, one seen in twenty counts fully.
PRIOR = 4.0


def excess(s: Standing) -> float | None:
    """How far a habit's rate is above its tolerance (what natives do): 0 at or below it, 1
    when every chance is a hit. The rate is pulled toward the tolerance by PRIOR chances.
    None without chances, or when it can't be checked."""
    if not s.chances or s.state in ("unavailable", "unreliable"):
        return None
    t = s.habit.tolerance
    rate = (s.hits + t * PRIOR) / (s.chances + PRIOR)
    return max(0.0, rate - t) / (1 - t)


def score(
    standings: Iterable[Standing], weights: Mapping[str, float] | None = None
) -> float | None:
    """The Schwazzle score, from Schwazzle's own measurements (no classifier): 100 minus the
    mean excess of the habits that had chances, in percent; with `weights` (habit id ->
    weight, 1 if missing), a weighted mean. 100: nothing beyond what natives do. None if no
    habit had a chance."""
    pairs = [
        ((weights or {}).get(s.habit.id, 1.0), e) for s in standings if (e := excess(s)) is not None
    ]
    total = sum(w for w, _ in pairs)
    if total <= 0:
        return None
    return 100 * (1 - sum(w * e for w, e in pairs) / total)


def standings(
    accent: Accent, observations: Iterable[Observation], *, recognized: bool = True
) -> list[Standing]:
    """Every habit of `accent` judged on `observations` alone (one take or a few), as the
    Accentometer would. `recognized`: whether the phone recognizer ran."""
    seen = list(observations)
    session = accent.session
    return [
        judge(
            h,
            [(0, o) for o in seen if o.habit == h.id],
            confidence=session.confidence if session else 0.95,
            min_items=session.min_items if session else 5,
            recognized=recognized,
        )
        for h in accent.habits
    ]


def scores(
    accent: Accent, observations: Iterable[Observation], *, recognized: bool = True
) -> dict[str, Any]:
    """The Schwazzle score of `observations` overall and in each part of the accent (None
    where no counted habit had a chance), and the % American they predict (american.py; None
    until it is fitted for the accent)."""
    judged = standings(accent, observations, recognized=recognized)
    parts = {
        p.id: _round_score(score(s for s in judged if s.habit.part == p.id)) for p in accent.parts
    }
    american = accent.american.predict(parts) if accent.american else None
    return {
        "overall": _round_score(score(judged)),
        "parts": parts,
        "american": _round_score(american),
    }


def _round_score(x: float | None) -> float | None:
    return None if x is None else round(x, 1)
