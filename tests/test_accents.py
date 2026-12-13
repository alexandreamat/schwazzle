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
    assert a.phone("AH0").ipa == "ə" and a.phone("AH1").ipa == "ɐ"
    assert a.phone("??").ipa == "??"  # unknown labels pass through


def test_unknown_accent() -> None:
    with pytest.raises(KeyError, match="unknown accent"):
        load("xx-XX")


@pytest.mark.parametrize("code", available())
def test_repertoire_words_are_in_dictionary_and_cover_every_phone(code: str) -> None:
    """Built-in items, and the habits session's words and sentences, should align on the
    fast path (no spelling-based guessing), and together contain every phone."""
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
    texts = [(item.id, item.text) for item in accent.items]
    if accent.session:
        texts += [("habits words", " ".join(accent.words))]
        texts += [("habits sentence", s) for s in accent.session.sentences]
    for source, text in texts:
        for word in re.findall(r"[\w']+", text.lower()):
            if word in pronunciations:
                used.update(accent.base(p) for p in pronunciations[word])
            else:
                missing.add((source, word))
    assert not missing
    assert {accent.base(p) for p in accent.phones} <= used


def test_every_label_has_its_own_symbol() -> None:
    """Different labels, different symbols; mergers are settings, not the default."""
    for code in available():
        accent = load(code)
        shown = [p.ipa for p in accent.phones.values()]
        assert len(shown) == len(set(shown)), code


def test_modern_symbols_and_recognizer_symbols() -> None:
    a = load()
    assert [a.phone(x).ipa for x in ("IY1", "IY0", "UW1", "AH1", "AH0", "ER1", "ER0", "CH")] == [
        "ij", "i", "ʉw", "ɐ", "ə", "ɝ", "ɚ", "t͡ʃ",
    ]  # fmt: skip
    assert a.phone("IY1").recognized == "iː" and a.phone("EY1").recognized == "eɪ"
    assert a.phone("EY1").offglide == "j" and a.phone("OW1").offglide == "w"
    assert not a.phone("AA1").diphthong and not a.phone("IY0").diphthong


def test_mergers() -> None:
    a = load()
    assert [m.id for m in a.mergers] == ["cot-caught"] and not a.merged
    assert a.recognizer is not None and not a.recognizer.same("ɑː", "ɔː")
    m = a.with_mergers(["cot-caught"])
    assert m.phone("AO1").ipa == "ɑ" == m.phone("AA1").ipa
    assert m.recognizer is not None and m.recognizer.same("ɑː", "ɔː")
    assert m.merged_with("AO1") == {"AA", "AO"} and a.merged_with("AO1") == {"AO"}
    assert a.with_mergers([]) is a
    assert m.to_dict()["merged"] == ["cot-caught"]
    with pytest.raises(ValueError, match="unknown merger"):
        a.with_mergers(["pin-pen"])
