"""Step 2: your phones set against the reference's, with notes that state what was measured.

Notes give the measure and its value, not advice on how to articulate.

Every feature is made relative to its own speaker first, so that a deeper voice, a longer
vocal tract or a slower tempo do not count as accent:
- duration: share of the phrase's speaking time;
- F0 (pitch): semitones (st) above or below the speaker's median F0;
- vowel quality: Lobanov z-scores of F1 and F2 (see measure.py). A monophthong is compared
  at its middle; a diphthong (phones.yaml, offglide) at its onset and offset, and by how
  far it moves between them.

Mergers switched on in the accent (Accent.with_mergers) let your vowel match the
reference's tokens of any merged sound: with the cot-caught merger, your "caught" may sound
like the reference's "cot". A sound that merges into another (THOUGHT into LOT) is not
judged where the reference has no token of that other sound.

With phone recognition (recognize.py, mdd.py), a sound is also checked against what a
recognizer heard: [s] for /θ/ is a substitution. Only where the recognizer heard the
reference's sound right, so that its own mistakes are not taken for yours.
"""

import difflib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from schwazzle import mdd
from schwazzle.accent import Accent, load
from schwazzle.align import variants
from schwazzle.measure import Analysis, Phone
from schwazzle.prosody import Prosody, prosody
from schwazzle.recognize import Heard, Recognition
from schwazzle.stress import WordStress, word_stress

# Thresholds for a note. Vowel shifts are in standard deviations of the speaker's own vowels.
VOWEL_SHIFT = 0.75
# A diphthong whose onset-to-offset distance is less than this share of the reference's
# moves too little; the reference's must move at least MIN_MOVEMENT SD for this to count.
LITTLE_MOVEMENT, MIN_MOVEMENT = 0.5, 0.5
LONG, SHORT = 1.6, 0.6
PITCH_ST = 3.0

# The parts of the accent (anatomy.yaml) that the notes on a pair of sounds belong to.
VOWELS, DIPHTHONGS, CONSONANTS = "vowels", "diphthongs", "consonants"
VOICING, RHYTHM, INTONATION = "voicing", "rhythm", "intonation"

MISSING, EXTRA = "not found in your recording", "not in the reference"

PHONE_SEVERITY, INSERTION_SEVERITY = 2.0, 1.0
# A substitution or deletion counts only if the recognizer gave the expected sound less than
# this probability throughout the stretch the aligner gave it (with a frame or two around).
# Deletions need more certainty: natives drop sounds in connected speech too (the /h/ of
# "her", the /d/ of "and"), and a recognizer in doubt tends to leave a sound out.
MAX_CHANCE_SUBSTITUTED, MAX_CHANCE_DELETED, CHANCE_MARGIN = 0.5, 0.1, 0.04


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
    # one per note: the part of the accent it is about (anatomy.yaml: vowels, diphthongs,
    # consonants, voicing, rhythm, intonation)
    parts: tuple[str, ...] = ()
    # one per note, what it found, for counting (habits.py): missing, extra, long, short,
    # vowel, flat, pitch, devoiced, voiced, substituted, deleted, inserted-before/-after
    codes: tuple[str, ...] = ()
    # Phone recognition, IPA. None: not run, or the reference's sound wasn't heard right so
    # yours can't be judged (`checked` False). "": nothing heard in its place.
    heard: str | None = None
    ref_heard: str | None = None
    # the same in the recognizer's own symbols, where [ɾ] isn't shown as the /t/ it counts as
    symbol: str = ""
    ref_symbol: str = ""
    checked: bool = False
    chance: float | None = None  # the recognizer's highest probability for the expected sound
    inserted_before: str = ""  # heard just before it, not in the text (yours only)
    inserted_after: str = ""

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
            "diphthong": i.diphthong,
            "you_phone": y.phone if y else None,
            "you_ipa": accent.phone(y.phone).ipa if y else None,
            "ref_time": [round(r.start, 3), round(r.end, 3)] if r else None,
            "you_time": [round(y.start, 3), round(y.end, 3)] if y else None,
            "ref_voicing": round(r.voicing, 2) if r else None,
            "you_voicing": round(y.voicing, 2) if y else None,
            "ref_z": _z(r),
            "you_z": _z(y),
            "ref_track_z": _track(r),
            "you_track_z": _track(y),
            "ref_ms": round(self.ref.duration * 1000) if self.ref else None,
            "you_ms": round(self.you.duration * 1000) if self.you else None,
            "duration_ratio": _round(self.duration_ratio, 2),
            "pitch_st": _round(self.pitch_st, 1),
            "f1_shift": _round(self.vowel_shift[0], 2) if self.vowel_shift else None,
            "f2_shift": _round(self.vowel_shift[1], 2) if self.vowel_shift else None,
            "ref_formants": _hz(self.ref),
            "you_formants": _hz(self.you),
            "notes": list(self.notes),
            "parts": list(self.parts),
            "codes": list(self.codes),
            "severity": round(self.severity, 2),
            "heard": self.heard,
            "ref_heard": self.ref_heard,
            "symbol": self.symbol,
            "ref_symbol": self.ref_symbol,
            "checked": self.checked,
            "chance": _round(self.chance, 2),
            "inserted_before": self.inserted_before,
            "inserted_after": self.inserted_after,
        }


type Notes = list[tuple[str, str]]  # (note, code)

_NO_PHONE = Phone("", "", 0, 0, 0, None, None, None, None)


@dataclass(frozen=True)
class Comparison:
    pairs: tuple[Pair, ...]
    accent: Accent
    stress: tuple[WordStress, ...] = ()  # words of two or more vowels
    prosody: tuple[Prosody, Prosody] | None = None  # the reference's, yours
    # the analyses whole, for measures over a word's pitch (distance.py, intonation): yours,
    # and the native voices': the reference's first
    yours: Analysis | None = None
    natives: tuple[Analysis, ...] = ()

    def top(self, n: int = 5) -> list[Pair]:
        """The phones that differ most, worst first."""
        noted = [p for p in self.pairs if p.notes]
        return sorted(noted, key=lambda p: -p.severity)[:n]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": [p.to_dict(self.accent) for p in self.pairs],
            "top": [self.pairs.index(p) for p in self.top()],
            "stress": [w.to_dict(self.accent) for w in self.stress],
            "prosody": {"reference": self.prosody[0].to_dict(), "you": self.prosody[1].to_dict()}
            if self.prosody
            else None,
        }


def compare(
    ref: Analysis,
    you: Analysis,
    accent: Accent | None = None,
    heard: tuple[Recognition, Recognition] | None = None,
    natives: Sequence[Analysis] = (),
) -> Comparison:
    """Pair the phones of `ref` and `you` and note what differs. `heard`: what a phone
    recognizer heard in the reference and in yours, to check for substitutions too.
    `natives`: other native voices saying the same text, for the melody."""
    accent = accent or load()
    verdicts = _verdicts(ref, you, accent, heard)
    other_ways = _other_ways(you, accent) if heard else {}
    yours = heard[1] if heard else None
    is_vowel = accent.is_vowel
    ref_tempo, you_tempo = _speaking_time(ref), _speaking_time(you)
    ref_median, you_median = _median_f0(ref), _median_f0(you)
    pairs = []
    for r, y in _pair_phones(ref, you, accent.base):
        word = (r or y or _NO_PHONE).word
        sound = _sound_part((r or y or _NO_PHONE).phone, accent)
        if r is None or y is None:
            what, code = (MISSING, "missing") if y is None else (EXTRA, "extra")
            pairs.append(
                Pair(word, r, y, notes=(what,), severity=1.0, parts=(sound,), codes=(code,))
            )
            continue
        notes, parts, codes, severity = [], [], [], 0.0

        ratio = (y.duration / you_tempo) / (r.duration / ref_tempo)
        if ratio >= LONG or ratio <= SHORT:
            notes.append(f"duration ×{ratio:.1f} the reference's (normalized for speech rate)")
            severity += abs(math.log2(ratio))
            parts.append(RHYTHM)
            codes.append("long" if ratio > 1 else "short")

        shift = None
        if r.formants_z and y.formants_z:
            shift = (y.formants_z[0] - r.formants_z[0], y.formants_z[1] - r.formants_z[1])
            vowel_notes, weight = _vowel_quality(r, y, ref, accent)
            notes += [note for note, _ in vowel_notes]
            codes += [code for _, code in vowel_notes]
            parts += [sound] * len(vowel_notes)
            severity += weight

        pitch = None
        if is_vowel(r.phone) and r.f0 and y.f0 and ref_median and you_median:
            pitch = _semitones(y.f0, you_median) - _semitones(r.f0, ref_median)
            if abs(pitch) >= PITCH_ST:
                notes.append(f"F0 {pitch:+.0f} st relative to the reference's contour")
                severity += abs(pitch) / PITCH_ST
                parts.append(INTONATION)
                codes.append("pitch")

        if not is_vowel(r.phone):
            if (r.voicing >= 0.5 and y.voicing < 0.3) or (r.voicing < 0.3 and y.voicing >= 0.5):
                notes.append(f"voiced {y.voicing:.0%} of its duration (reference {r.voicing:.0%})")
                severity += 1.0
                parts.append(VOICING)
                codes.append("devoiced" if y.voicing < r.voicing else "voiced")

        recognized: dict[str, Any] = {}
        if verdicts:
            assert yours is not None
            fields, found = _recognition(r, y, verdicts, yours, accent, other_ways.get(id(y)))
            recognized |= fields
            notes[:0] = [note for note, _, _ in found]
            codes[:0] = [code for _, code, _ in found]
            parts[:0] = [sound] * len(found)
            severity += sum(weight for _, _, weight in found)
        pairs.append(
            Pair(
                word,
                r,
                y,
                ratio,
                pitch,
                shift,
                tuple(notes),
                severity,
                tuple(parts),
                tuple(codes),
                **recognized,
            )  # fmt: skip
        )
    return Comparison(
        tuple(pairs),
        accent,
        word_stress(ref, you, accent),
        (prosody(ref, accent), prosody(you, accent)),
        you,
        (ref, *natives),
    )


def _verdicts(
    ref: Analysis,
    you: Analysis,
    accent: Accent,
    heard: tuple[Recognition, Recognition] | None,
) -> dict[int, mdd.Verdict]:
    """Phone recognition verdicts, keyed by id() of each phone of `ref` and `you`."""
    if heard is None or accent.recognizer is None:
        return {}
    same = accent.recognizer.same
    out: dict[int, mdd.Verdict] = {}
    for analysis, h in zip((ref, you), heard, strict=True):
        expected = [accent.phone(p.phone).recognized for p in analysis.phones]
        for p, v in zip(analysis.phones, mdd.match(expected, h.heard, same), strict=True):
            out[id(p)] = v
    return out


def _other_ways(analysis: Analysis, accent: Accent) -> dict[int, frozenset[str]]:
    """For each phone (by id()), the other sounds the dictionary allows in its place: from the
    word's other pronunciations of the same length (also: /ɑlsow/ or /ɔlsow/, both native).
    The recognizer's symbols."""
    every = variants(accent.aligner.dictionary)
    words: dict[int, list[Phone]] = {}
    for p in analysis.phones:
        if p.word_index >= 0:
            words.setdefault(p.word_index, []).append(p)
    out: dict[int, frozenset[str]] = {}
    for phones in words.values():
        said = [accent.base(p.phone) for p in phones]
        for v in every.get(phones[0].word.lower(), ()):
            if len(v) != len(said):
                continue
            for p, mine, theirs in zip(phones, said, v, strict=True):
                if accent.base(theirs) != mine:
                    alt = accent.phone(theirs).recognized
                    out[id(p)] = out.get(id(p), frozenset()) | {alt}
    return out


def _recognition(
    r: Phone,
    y: Phone,
    verdicts: dict[int, mdd.Verdict],
    yours: Recognition,
    accent: Accent,
    other_ways: frozenset[str] | None = None,
) -> tuple[dict[str, Any], list[tuple[str, str, float]]]:
    """Pair fields, and notes (with code and severity) from phone recognition of one pair.
    `other_ways`: sounds the dictionary also allows here; heard, they are no substitution."""
    assert accent.recognizer is not None
    rec = accent.recognizer
    same = rec.same
    rv, yv = verdicts[id(r)], verdicts[id(y)]
    expected_ref, expected = accent.phone(r.phone).recognized, accent.phone(y.phone).recognized
    shown = accent.phone(y.phone).ipa
    checked = rv.heard is not None and same(rv.heard.ipa, expected_ref)
    heard = yv.heard.ipa if yv.heard else ""
    chance = max(
        yours.chance(alt, y.start - CHANCE_MARGIN, y.end + CHANCE_MARGIN)
        for alt in rec.alternatives(expected)
    )
    fields: dict[str, Any] = {
        "chance": chance,
        "heard": _shown(heard, y.phone, accent),
        "ref_heard": _shown(rv.heard.ipa, r.phone, accent) if rv.heard else "",
        "symbol": heard,
        "ref_symbol": rv.heard.ipa if rv.heard else "",
        "checked": checked,
        "inserted_before": _ipa(yv.before, accent),
        "inserted_after": _ipa(yv.after, accent),
    }
    found: list[tuple[str, str, float]] = []
    weight = PHONE_SEVERITY * (1 - chance)
    if checked and not heard and chance < MAX_CHANCE_DELETED:
        found.append((f"/{shown}/ not recognized", "deleted", weight))
    elif (
        checked
        and heard
        and not same(heard, expected)
        and not any(same(heard, alt) for alt in other_ways or ())
        and chance < MAX_CHANCE_SUBSTITUTED
    ):
        said = _shown(heard, y.phone, accent)
        found.append((f"recognized as [{said}] instead of /{shown}/", "substituted", weight))
    # An insertion counts only if the reference has none there.
    for where, mine, theirs in (("before", yv.before, rv.before), ("after", yv.after, rv.after)):
        if mine and not theirs:
            note = f"[{_ipa(mine, accent)}] recognized {where} it"
            found.append((note, f"inserted-{where}", INSERTION_SEVERITY))
    return fields, found


def _sound_part(label: str, accent: Accent) -> str:
    """The part of the accent a sound belongs to: vowels, diphthongs or consonants."""
    info = accent.phone(label)
    return DIPHTHONGS if info.diphthong else VOWELS if info.vowel else CONSONANTS


def _ipa(heard: Sequence[Heard], accent: Accent) -> str:
    return "".join(_shown(h.ipa, "", accent) for h in heard)


def _shown(symbol: str, expected: str, accent: Accent) -> str:
    """A phone recognizer's symbol in the accent's own transcription (phones.yaml `ipa`, not
    `heard`): [oʊ] is shown /ow/. The expected phone's symbol if it counts as the same sound
    (label `expected`), else the first phone the recognizer writes that way."""
    rec = accent.recognizer
    if expected and rec and symbol and rec.same(symbol, accent.phone(expected).recognized):
        return accent.phone(expected).ipa
    return next((p.ipa for p in accent.phones.values() if p.recognized == symbol), symbol)


def _vowel_quality(r: Phone, y: Phone, ref: Analysis, accent: Accent) -> tuple[Notes, float]:
    """Notes with their codes (and their severity) on the quality of vowel `y` against the
    reference's `r`, or against the reference's token of a sound merged with it that matches
    best."""
    own = accent.base(r.phone)
    others = accent.merged_with(r.phone) - {own}
    partners = [q for q in ref.phones if accent.base(q.phone) in others and q.formants_z]
    # A merged sound is said like the first of its merger (the one whose symbol is shown):
    # THOUGHT like LOT. Without a reference token of that one, it can't be judged.
    into = {m.phones[0] for m in accent.merged if own in m.phones}
    if into and own not in into and not partners:
        return [], 0.0
    targets = [r, *partners]
    diphthong = accent.phone(r.phone).diphthong
    judged = [
        _diphthong_notes(t, y) if diphthong and t.track_z and y.track_z
        else _monophthong_notes(t, y)
        for t in targets
    ]  # fmt: skip
    return min(judged, key=lambda j: j[1])


def _monophthong_notes(r: Phone, y: Phone) -> tuple[Notes, float]:
    """A note if F1 or F2 at the middle differs by VOWEL_SHIFT standard deviations of the
    speaker's own vowels or more. The amount is shown on the vowel chart, not in words."""
    assert r.formants_z and y.formants_z
    d = (y.formants_z[0] - r.formants_z[0], y.formants_z[1] - r.formants_z[1])
    if abs(d[0]) < VOWEL_SHIFT and abs(d[1]) < VOWEL_SHIFT:
        return [], 0.0
    return [("vowel quality differs from the reference's (see the vowel chart)", "vowel")], (
        math.hypot(*d)
    )


def _diphthong_notes(r: Phone, y: Phone) -> tuple[Notes, float]:
    """Notes on a diphthong: its onset and offset positions, each judged like a monophthong,
    and how far it moves from one to the other."""
    assert r.track_z and y.track_z
    r_on, r_off, y_on, y_off = r.track_z[0], r.track_z[-1], y.track_z[0], y.track_z[-1]
    notes: Notes = []
    severity, parts = 0.0, []
    for name, a, b in (("onset", r_on, y_on), ("offset", r_off, y_off)):
        d = (b[0] - a[0], b[1] - a[1])
        if abs(d[0]) >= VOWEL_SHIFT or abs(d[1]) >= VOWEL_SHIFT:
            parts.append(name)
            severity = max(severity, math.hypot(*d))
    if parts:
        verb = "differs" if len(parts) == 1 else "differ"
        where = " and ".join(parts)
        notes.append(
            (f"diphthong {where} {verb} from the reference's (see the vowel chart)", "vowel")
        )
    ref_move = math.dist(r_on, r_off)
    if ref_move >= MIN_MOVEMENT:
        moved = math.dist(y_on, y_off) / ref_move
        if moved < LITTLE_MOVEMENT:
            notes.append((f"diphthong moves {moved:.0%} as far as the reference's", "flat"))
            severity += 1 - moved
    return notes, severity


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
    """F1, F2, F3 at the vowel's middle, in Hz."""
    return [round(f) for f in p.formants] if p and p.formants else None


def _track(p: Phone | None) -> list[list[float]] | None:
    return [[round(a, 2), round(b, 2)] for a, b in p.track_z] if p and p.track_z else None


def _z(p: Phone | None) -> list[float] | None:
    """F1, F2 as Lobanov z-scores: where the vowel sits among the speaker's own vowels."""
    return [round(z, 2) for z in p.formants_z[:2]] if p and p.formants_z else None


def _round(x: float | None, digits: int) -> float | None:
    return None if x is None else round(x, digits)
