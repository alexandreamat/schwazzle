"""Lining up expected phones with the phones a recognizer heard."""

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.mdd import Verdict, match
from schwazzle.recognize import Heard, recognize, split_phones

_recognizer = load().recognizer
assert _recognizer is not None
SAME = _recognizer.same


def heard(*words: str) -> list[Heard]:
    """Phones heard, one string of space-separated phones per recognizer word."""
    out, t = [], 0.0
    for w, word in enumerate(words):
        for ipa in word.split():
            out.append(Heard(ipa, t, t + 0.1, w))
            t += 0.1
    return out


def shown(verdicts: list[Verdict]) -> list[str]:
    def ipa(hs: tuple[Heard, ...]) -> str:
        return "".join(h.ipa for h in hs)

    return [
        (f"+{ipa(v.before)} " if v.before else "")
        + (v.heard.ipa if v.heard else "-")
        + (f" +{ipa(v.after)}" if v.after else "")
        for v in verdicts
    ]


def test_substitution() -> None:
    v = match(["θ", "ɪ", "ŋ", "k"], heard("s ɪ ŋ k"), SAME)
    assert shown(v) == ["s", "ɪ", "ŋ", "k"]


def test_deletion() -> None:
    v = match(["w", "ɑ", "n", "t"], heard("w ɑ n"), SAME)
    assert shown(v) == ["w", "ɑ", "n", "-"]


def test_equivalent_symbols_match() -> None:
    v = match(["ð", "ə"], heard("ð ʌ"), SAME)
    assert [x.heard.ipa if x.heard else None for x in v] == ["ð", "ʌ"]


def test_insertion_goes_to_the_word_it_was_heard_in() -> None:
    # "in Spain" said "in eSpain": [e] belongs before /s/
    assert shown(match(["ɪ", "n", "s", "p", "eɪ", "n"], heard("ɪ n", "e s p eɪ n"), SAME)) == [
        "ɪ", "n", "+e s", "p", "eɪ", "n",
    ]  # fmt: skip
    # "big street" said "bigə street": [ə] belongs after /ɡ/
    v = match(["b", "ɪ", "ɡ", "s", "t"], heard("b ɪ ɡ ə", "s t"), SAME)
    assert shown(v) == ["b", "ɪ", "ɡ +ə", "s", "t"]


def test_vowel_never_stands_for_a_consonant() -> None:
    v = match(["s", "t"], heard("e t"), SAME)
    assert shown(v) == ["+e -", "t"]


def test_split_phones_joins_diphthongs_and_affricates() -> None:
    symbols = load().symbols
    chars = [(c, i) for i, c in enumerate(["a", "ɪ", " ", "t", "͡", "ʃ", "ɛ", "k"])]
    assert [(h.ipa, h.word) for h in split_phones(chars, symbols, 10)] == [
        ("aɪ", 0), ("tʃ", 1), ("ɛ", 1), ("k", 1),
    ]  # fmt: skip


@pytest.mark.slow
def test_real_recognizer_hears_a_native_speaker_as_expected() -> None:
    """The ARCTIC speaker (native) against the dictionary phones of its alignment: most are
    heard as expected. Needs the model from Hugging Face (about 1.3 GB, downloaded once)."""
    accent = load()
    assert accent.recognizer is not None
    try:
        heard = recognize(SAMPLE_WAV, accent.recognizer.model, accent.symbols)
    except OSError as e:  # no network or Hugging Face blocked
        pytest.skip(f"recognizer not available: {e}")
    expected = [accent.phone(p.label).ipa for p in read_textgrid(SAMPLE_TEXTGRID).phones]
    verdicts = match(expected, heard.heard, SAME)
    pairs = list(zip(verdicts, expected, strict=True))
    agree = sum(v.heard is not None and SAME(v.heard.ipa, e) for v, e in pairs)
    assert agree / len(expected) > 0.75
    # and the recognizer is sure of a sound it heard as expected
    first = next(v.heard for v, e in pairs if v.heard and v.heard.ipa == e)
    assert heard.chance(first.ipa, first.start, first.end) > 0.5
