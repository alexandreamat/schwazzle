from dataclasses import replace

from schwazzle import today
from schwazzle.accent import load


def test_words_and_phrases_are_dense_in_the_sound() -> None:
    accent = load()
    prons = {
        "red": ("R", "EH1", "D"),
        "very": ("V", "EH1", "R", "IY0"),
        "car": ("K", "AA1", "R"),
        "the": ("DH", "AH0"),
        "cat": ("K", "AE1", "T"),
        "is": ("IH1", "Z"),
    }
    accent = replace(accent, words=tuple(prons))
    r = accent.phone("R").ipa
    lines = ["the cat is red", "the red car is very red", "the cat"]
    m = today.material(accent, prons, r, "day", lines)
    assert set(m.words) == {"red", "very", "car"}  # one per place in the word, none without it
    assert m.phrases == ("the red car is very red", "the cat is red")  # densest first, none without
    assert m.counts["the red car is very red"] == 4
    assert today.material(accent, prons, None, "day", ["the cat"]).phrases == ("the cat",)
