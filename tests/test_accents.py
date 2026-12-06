import re
from pathlib import Path

import pytest

from schwazzle.accent import DEFAULT, available, load

MFA_DICTS = Path.home() / "Documents" / "MFA" / "pretrained_models" / "dictionary"


def test_default_accent_loads() -> None:
    assert DEFAULT in available()
    a = load()
    assert a.voices and a.default_voice in a.voices
    assert len(a.items) == len({i.id for i in a.items})
    assert all(i.text.strip() and i.title for i in a.items)


def test_phone_lookup_uses_stress_marks() -> None:
    a = load()
    assert a.base("IY1") == "IY"
    assert a.is_vowel("IY1") and not a.is_vowel("S")
    assert a.phone("AH0").ipa == "ə" and a.phone("AH1").ipa == "ʌ"
    assert a.phone("??").ipa == "??"  # unknown labels pass through


def test_unknown_accent() -> None:
    with pytest.raises(KeyError, match="unknown accent"):
        load("xx-XX")


@pytest.mark.parametrize("code", available())
def test_repertoire_words_are_in_dictionary_and_cover_every_phone(code: str) -> None:
    """Built-in items should align on the fast path (no spelling-based guessing), and
    together contain every phone of the accent."""
    accent = load(code)
    path = MFA_DICTS / f"{accent.aligner.dictionary}.dict"
    if not path.exists():
        pytest.skip(f"aligner dictionary not downloaded: {path}")
    pronunciations: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        pronunciations.setdefault(fields[0], fields[-1].split())
    missing: set[tuple[str, str]] = set()
    used: set[str] = set()
    for item in accent.items:
        for word in re.findall(r"[\w']+", item.text.lower()):
            if word in pronunciations:
                used.update(accent.base(p) for p in pronunciations[word])
            else:
                missing.add((item.id, word))
    assert not missing
    assert {accent.base(p) for p in accent.phones} <= used
