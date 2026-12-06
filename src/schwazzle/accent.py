"""Everything specific to one target accent, loaded from accents/<code>/*.yaml:

- accent.yaml: display name, aligner models, reference voices, phone recogniser, accent
  classifier, the calibration words for live practice;
- phones.yaml: the aligner's phone labels, with IPA symbol, example word, vowel or not;
- repertoire.yaml: practice items in groups.

The code stays language-neutral; a new accent is a new folder.
"""

import functools
import re
from dataclasses import asdict, dataclass
from importlib import resources
from typing import Any

import yaml

DEFAULT = "en-US"


@dataclass(frozen=True)
class PhoneInfo:
    ipa: str
    example: str
    vowel: bool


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
        """Every IPA symbol of the accent's phones."""
        return frozenset(p.ipa for p in self.phones.values())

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "voices": self.voices,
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
            str(k): PhoneInfo(str(v["ipa"]), str(v.get("example", "")), bool(v.get("vowel")))
            for k, v in phones["phones"].items()
        },
        stress_marks=str(phones.get("stress_marks", "")),
        groups=groups,
        recognizer=Recognizer(
            str(meta["recognizer"]["model"]),
            tuple(frozenset(map(str, g)) for g in meta["recognizer"].get("equivalent", [])),
        )
        if "recognizer" in meta
        else None,
        calibration=str(meta.get("calibration", "")),
        scorer=Scorer(str(meta["scorer"]["model"]), str(meta["scorer"]["target"]))
        if "scorer" in meta
        else None,
    )


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
