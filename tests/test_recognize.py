"""Phone recognition (recognize.py): the recognizer's symbols into the accent's phones."""

from schwazzle import recognize


def test_a_vowel_and_its_r_written_as_one_are_split() -> None:
    symbols = frozenset({"k", "ɑː", "ɹ", "aɪ"})
    heard = recognize.split_phones([("k", 0), ("ɑːɹ", 2), ("r", 5), ("aɪ", 7)], symbols, 10)
    assert [h.ipa for h in heard] == ["k", "ɑː", "ɹ", "r", "aɪ"]  # a trilled [r] stays itself
