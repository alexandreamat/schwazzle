from dataclasses import replace

from schwazzle import today
from schwazzle.accent import load


def test_words_and_phrases_are_dense_in_the_sound() -> None:
    accent = load()
    prons: dict[str, list[tuple[str, ...]]] = {
        "red": [("R", "EH1", "D")],
        "very": [("V", "EH1", "R", "IY0")],
        "car": [("K", "AA1", "R")],
        "the": [("DH", "AH0")],
        "cat": [("K", "AE1", "T")],
        "is": [("IH1", "Z")],
    }
    accent = replace(accent, words=tuple(prons))
    r = accent.phone("R").ipa
    lines = ["the cat is red", "the red car is very red", "the cat"]
    m = today.material(accent, prons, r, "day", lines)
    assert set(m.words) == {"red", "very", "car"}  # one per place in the word, none without it
    assert m.phrases == ("the red car is very red", "the cat is red")  # densest first, none without
    assert m.counts["the red car is very red"] == 4
    assert today.material(accent, prons, None, "day", ["the cat"]).phrases == ("the cat",)


def test_a_word_said_two_native_ways_is_never_practice_for_the_sound() -> None:
    accent = load()
    prons: dict[str, list[tuple[str, ...]]] = {
        "caught": [("K", "AA1", "T"), ("K", "AO1", "T")],
        "hot": [("HH", "AA1", "T")],
        "the": [("DH", "AH0")],
    }
    accent = replace(accent, words=tuple(prons))
    a = accent.phone("AA").ipa
    m = today.material(accent, prons, a, "day", ["the caught", "the hot"])
    assert m.words == ("hot",) and m.phrases == ("the hot",)


def test_a_duel_pairs_words_said_alike_but_for_the_two_sounds() -> None:
    accent = load()
    prons: dict[str, list[tuple[str, ...]]] = {
        "very": [("V", "EH1", "R", "IY0")],
        "vote": [("V", "OW1", "T")],
        "berry": [("B", "EH1", "R", "IY0")],
        "boat": [("B", "OW1", "T")],
        "bo": [("B", "OW1")],
        "van": [("V", "AE1", "N")],  # no partner
    }
    accent = replace(accent, words=("very", "vote", "van"))
    v, b = accent.phone("V").ipa, accent.phone("B").ipa
    d = today.duel(accent, prons, v, b, "day")
    assert sorted(d.pairs) == [("very", "berry"), ("vote", "boat")]
    assert set(d.confirm) <= {"very", "vote", "van"} and d.confirm
