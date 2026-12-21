"""Everything specific to one target accent, loaded from accents/<code>/*.yaml:

- accent.yaml: display name, aligner models, reference voices, phone recognizer, accent
  classifier, the calibration words for live practice, mergers (settings);
- phones.yaml: the aligner's phone labels, with the IPA symbol shown, the recognizer's
  symbol, example word, vowel or not, and a diphthong's offglide;
- repertoire.yaml: practice items in groups;
- anatomy.yaml: the parts of the accent (vowels, consonants, ..., rhythm, intonation), in two
  branches, segmentals and prosody, that every habit and screen belongs to;
- habits.yaml, words.yaml, sentences.yaml (optional): the speech habits the habits session
  looks for, and the common words and sentences it gives to read (habits.py), besides the
  repertoire groups habits.yaml names.

The code stays language-neutral; a new accent is a new folder.
"""

import functools
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from importlib import resources
from typing import Any

import yaml

from schwazzle.scoring import Model

DEFAULT = "en-US"


@dataclass(frozen=True)
class PhoneInfo:
    ipa: str  # the symbol shown
    example: str
    vowel: bool
    heard: str = ""  # the phone recognizer's symbol for it, if not `ipa`
    offglide: str | None = None  # a diphthong's final glide (j, w); None: not a diphthong
    words: tuple[str, ...] = ()  # a vowel's words, said one by one for its target on the chart

    @property
    def target_words(self) -> tuple[str, ...]:
        """The words a vowel's target is measured over: its own list, else its example."""
        return self.words or ((self.example,) if self.example else ())

    @property
    def recognized(self) -> str:
        """The symbol the phone recognizer writes for this sound."""
        return self.heard or self.ipa

    @property
    def diphthong(self) -> bool:
        return self.offglide is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipa": self.ipa,
            "example": self.example,
            "vowel": self.vowel,
            "offglide": self.offglide,
        }


@dataclass(frozen=True)
class Merger:
    """Sounds with different labels that many native speakers say alike (a setting)."""

    id: str
    name: str
    about: str
    phones: tuple[str, ...]  # labels without stress marks; shown with the first's symbol

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Item:
    id: str
    group: str
    title: str
    text: str  # what to say
    focus: str  # what it trains, in plain words

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Group:
    name: str
    about: str
    items: tuple[Item, ...]


@dataclass(frozen=True)
class Selector:
    """Which sounds give a habit its chances (habits.yaml)."""

    phones: tuple[str, ...] = ()  # labels, labels without stress mark, vowels, consonants
    stress: str = ""  # allowed stress marks; "": any
    position: str = ""  # initial or final in its word; "": anywhere
    before: "Selector | None" = None  # the next sound in the word
    after: "Selector | None" = None  # the previous sound in the word


@dataclass(frozen=True)
class Part:
    """A part of the accent (anatomy.yaml): vowels, consonants, ..., rhythm, intonation."""

    id: str
    branch: str  # segmentals (single sounds) or prosody (stress, rhythm, melody)
    name: str
    about: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Habit:
    """A speech habit the habits session looks for (habits.yaml, habits.py)."""

    id: str
    part: str  # a Part's id
    name: str
    about: str
    kind: str
    select: Selector
    lines: str  # words, sentences or all
    tolerance: float
    threshold: float | None = None
    # False: the voice bench found natives show it about as often as learners, so it is
    # measured but neither counted in the score nor reported as found (habits.yaml says why)
    reliable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "part": self.part,
            "name": self.name,
            "about": self.about,
            "kind": self.kind,
            "lines": self.lines,
            "tolerance": self.tolerance,
            "reliable": self.reliable,
        }


@dataclass(frozen=True)
class Session:
    """How a habits session runs (habits.yaml, `session`)."""

    words_per_line: int
    sentences: tuple[str, ...]
    lines: int
    confidence: float
    min_items: int


@dataclass(frozen=True)
class Aligner:
    acoustic_model: str
    dictionary: str
    g2p_model: str | None


@dataclass(frozen=True)
class Recognizer:
    model: str  # Hugging Face id of a wav2vec 2.0 CTC model that writes IPA
    # Groups of symbols not told apart: the model lacks one of them, or the accent's
    # speakers commonly merge them.
    equivalent: tuple[frozenset[str], ...] = ()

    def same(self, a: str, b: str) -> bool:
        return a == b or any(a in g and b in g for g in self.equivalent)

    def alternatives(self, a: str) -> frozenset[str]:
        """`a` and every symbol equivalent to it."""
        return frozenset({a}).union(*(g for g in self.equivalent if a in g))


@dataclass(frozen=True)
class Scorer:
    model: str  # Hugging Face id of an accent classifier
    target: str  # its label for this accent
    # its labels for native accents: what the score (scoring.py) is fitted to, their sum
    natives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Accent:
    code: str
    name: str
    aligner: Aligner
    tts_lang: str
    voices: dict[str, str]  # id -> description; the first is the default
    phones: dict[str, PhoneInfo]
    stress_marks: str
    groups: tuple[Group, ...]
    recognizer: Recognizer | None = None
    calibration: str = ""  # words to say, one per monophthong (live.py)
    scorer: Scorer | None = None
    mergers: tuple[Merger, ...] = ()  # available as settings
    merged: tuple[Merger, ...] = ()  # switched on (see `with_mergers`)
    primary_stress: str = ""  # the stress mark of a word's main stress
    weak_stress: str = ""  # the stress mark of an unstressed syllable
    # words said weak in a sentence though the dictionary stresses them (prosody.py)
    function_words: frozenset[str] = frozenset()
    # connected speech (distance.py): each sound's reduced forms in the recognizer's symbols
    # (label -> symbols), and the sounds that, heard before a word, break its link
    reduced: dict[str, tuple[str, ...]] = field(default_factory=dict)
    link_breaks: tuple[str, ...] = ()
    words: tuple[str, ...] = ()  # common words, for the habits session
    avoid: frozenset[str] = frozenset()  # words never offered (words.yaml)
    parts: tuple[Part, ...] = ()
    habits: tuple[Habit, ...] = ()
    session: Session | None = None
    # voices whose vowels set the live targets (live.py, consensus); `voices` if empty
    panel_voices: tuple[str, ...] = ()
    # more native voices whose melody yours is compared with, besides the reference's
    # (distance.py, intonation): natives use several valid melodies
    melody_voices: tuple[str, ...] = ()
    scoring: Model | None = None  # from the dimensions to the % native (scoring.yaml)

    def with_mergers(self, ids: Iterable[str]) -> "Accent":
        """This accent with mergers `ids` switched on: their labels share one symbol, the
        recognizer's symbols for them count as the same, and `same_sound` says so."""
        wanted = set(ids) - {""}
        known = {m.id: m for m in self.mergers}
        if unknown := wanted - set(known):
            raise ValueError(f"unknown merger: {', '.join(sorted(unknown))}")
        merged = tuple(m for m in self.mergers if m.id in wanted)
        if not merged:
            return self
        phones = dict(self.phones)
        equivalent = list(self.recognizer.equivalent) if self.recognizer else []
        for m in merged:
            shown = self.phones[m.phones[0]].ipa
            for label, info in self.phones.items():
                if self.base(label) in m.phones:
                    phones[label] = replace(info, ipa=shown)
            equivalent.append(frozenset(self.phones[p].recognized for p in m.phones))
        recognizer = self.recognizer
        if recognizer:
            recognizer = replace(recognizer, equivalent=tuple(equivalent))
        return replace(self, phones=phones, recognizer=recognizer, merged=merged)

    def merged_with(self, label: str) -> frozenset[str]:
        """Labels (without stress marks) said alike with `label` under the switched-on
        mergers, `label`'s own base included."""
        b = self.base(label)
        return frozenset({b}).union(*(m.phones for m in self.merged if b in m.phones))

    def base(self, label: str) -> str:
        """Phone label without its stress mark: "IY1" -> "IY"."""
        return label.rstrip(self.stress_marks)

    def phone(self, label: str) -> PhoneInfo:
        found = self.phones.get(label) or self.phones.get(self.base(label))
        return found or PhoneInfo(label, "", False)

    def is_vowel(self, label: str) -> bool:
        return self.phone(label).vowel

    @property
    def symbols(self) -> frozenset[str]:
        """Every symbol the phone recognizer writes for the accent's phones, and the ones
        it counts as the same."""
        found = frozenset(p.recognized for p in self.phones.values())
        return found.union(*self.recognizer.equivalent) if self.recognizer else found

    @property
    def items(self) -> tuple[Item, ...]:
        return tuple(item for g in self.groups for item in g.items)

    def item(self, item_id: str) -> Item:
        for item in self.items:
            if item.id == item_id:
                return item
        raise KeyError(item_id)

    @property
    def default_voice(self) -> str:
        return next(iter(self.voices))

    @property
    def panel(self) -> tuple[str, ...]:
        """The voices whose vowels set the live targets: every voice of the panel, and every
        voice to listen to."""
        return tuple(dict.fromkeys((*self.panel_voices, *self.voices)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "voices": self.voices,
            "panel": list(self.panel),
            "phones": {k: v.to_dict() for k, v in self.phones.items()},
            "parts": [p.to_dict() for p in self.parts],
            # how the score was fitted, and how well (scoring.py)
            "scoring": self.scoring.fitted if self.scoring else None,
            "mergers": [m.to_dict() for m in self.mergers],
            "merged": [m.id for m in self.merged],
            "groups": [
                {"name": g.name, "about": g.about, "items": [i.to_dict() for i in g.items]}
                for g in self.groups
            ],
        }


def available() -> list[str]:
    root = resources.files("schwazzle") / "accents"
    return sorted(p.name for p in root.iterdir() if (p / "accent.yaml").is_file())


@functools.cache
def load(code: str = DEFAULT) -> Accent:
    if code not in available():
        raise KeyError(f"unknown accent {code!r}; available: {', '.join(available())}")
    folder = resources.files("schwazzle") / "accents" / code

    def read(name: str) -> Any:
        return yaml.safe_load((folder / name).read_text(encoding="utf-8"))

    meta, phones, rep = read("accent.yaml"), read("phones.yaml"), read("repertoire.yaml")
    parts = tuple(
        Part(str(p["id"]), str(p["branch"]), str(p["name"]), " ".join(str(p["about"]).split()))
        for p in read("anatomy.yaml")["parts"]
    )
    if bad := {p.branch for p in parts} - {"segmentals", "prosody"}:
        raise ValueError(f"{code}: parts' branch must be segmentals or prosody, not {bad}")
    habits = read("habits.yaml") if (folder / "habits.yaml").is_file() else {}
    words = read("words.yaml") if (folder / "words.yaml").is_file() else {}
    scoring = read("scoring.yaml") if (folder / "scoring.yaml").is_file() else None
    sentences = read("sentences.yaml") if (folder / "sentences.yaml").is_file() else {}
    groups = tuple(
        Group(
            g["name"],
            g.get("about", ""),
            tuple(
                Item(
                    i.get("id") or _slug(i["title"]),
                    g["name"],
                    i["title"],
                    i["text"],
                    i.get("focus", ""),
                )
                for i in g["items"]
            ),
        )
        for g in rep["groups"]
    )
    ids = [i.id for g in groups for i in g.items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{code}: duplicate item ids")
    return Accent(
        code=code,
        name=meta["name"],
        aligner=Aligner(**meta["aligner"]),
        tts_lang=meta["tts"]["lang"],
        voices=dict(meta["tts"]["voices"]),
        phones={
            str(k): PhoneInfo(
                str(v["ipa"]),
                str(v.get("example", "")),
                bool(v.get("vowel")),
                str(v.get("heard", "")),
                str(v["offglide"]) if v.get("offglide") else None,
                tuple(str(w) for w in v.get("words", ())),
            )
            for k, v in phones["phones"].items()
        },
        stress_marks=str(phones.get("stress_marks", "")),
        primary_stress=str(phones.get("primary_stress", "")),
        weak_stress=str(phones.get("weak_stress", "")),
        function_words=frozenset(str(meta.get("function_words", "")).lower().split()),
        reduced={
            str(k): tuple(map(str, v))
            for k, v in (meta.get("connected", {}).get("reduced") or {}).items()
        },
        link_breaks=tuple(map(str, meta.get("connected", {}).get("breaks") or ())),
        words=tuple(str(words.get("words", "")).split()),
        avoid=frozenset(str(words.get("avoid", "")).lower().split()),
        parts=parts,
        scoring=Model.from_dict(scoring) if scoring else None,
        habits=tuple(_habit(h, habits["session"], parts) for h in habits.get("habits", [])),
        session=_session(habits["session"], groups, sentences.get("sentences", []))
        if habits
        else None,
        groups=groups,
        recognizer=Recognizer(
            str(meta["recognizer"]["model"]),
            tuple(frozenset(map(str, g)) for g in meta["recognizer"].get("equivalent", [])),
        )
        if "recognizer" in meta
        else None,
        calibration=str(meta.get("calibration", "")),
        panel_voices=tuple(map(str, meta["tts"].get("panel", ()))),
        melody_voices=tuple(map(str, meta["tts"].get("melody", ()))),
        scorer=Scorer(
            str(meta["scorer"]["model"]),
            str(meta["scorer"]["target"]),
            tuple(str(x) for x in meta["scorer"].get("natives", [])),
        )
        if "scorer" in meta
        else None,
        mergers=tuple(
            Merger(
                str(m["id"]),
                str(m["name"]),
                " ".join(str(m.get("about", "")).split()),
                tuple(map(str, m["phones"])),
            )
            for m in meta.get("mergers", [])
        ),
    )


def _selector(d: dict[str, Any]) -> Selector:
    return Selector(
        tuple(map(str, d.get("phones", ()))),
        str(d.get("stress", "")),
        str(d.get("position", "")),
        _selector(d["before"]) if "before" in d else None,
        _selector(d["after"]) if "after" in d else None,
    )


def _habit(d: dict[str, Any], session: dict[str, Any], parts: tuple[Part, ...]) -> Habit:
    if d["part"] not in {p.id for p in parts}:
        raise ValueError(f"habit {d['id']}: no part {d['part']!r} in anatomy.yaml")
    lines = str(d.get("lines", "all"))
    if lines not in ("words", "sentences", "all"):
        raise ValueError(f"habit {d['id']}: lines must be words, sentences or all")
    return Habit(
        str(d["id"]),
        str(d["part"]),
        str(d["name"]),
        " ".join(str(d.get("about", "")).split()),
        str(d["kind"]),
        _selector(d),
        lines,
        float(d.get("tolerance", session["tolerance"])),
        float(d["threshold"]) if "threshold" in d else None,
        bool(d.get("reliable", True)),
    )


def _session(d: dict[str, Any], groups: tuple[Group, ...], own: list[str]) -> Session:
    wanted = set(d.get("sentences_from", []))
    if unknown := wanted - {g.name for g in groups}:
        raise ValueError(f"sentences_from: no repertoire group {', '.join(sorted(unknown))}")
    sentences = [
        s.strip()
        for g in groups
        if g.name in wanted
        for item in g.items
        for s in re.split(r"(?<=[.?!])\s+", item.text)
        if s.strip()
    ]
    sentences += [str(s).strip() for s in own]
    return Session(
        int(d["words_per_line"]),
        tuple(dict.fromkeys(sentences)),
        int(d["lines"]),
        float(d["confidence"]),
        int(d["min_items"]),
    )


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
