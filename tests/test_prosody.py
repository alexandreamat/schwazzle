import pytest

from schwazzle.accent import load
from schwazzle.measure import Analysis, Phone, Settings
from schwazzle.prosody import prosody


def test_strong_syllables_the_nucleus_its_fall_and_the_squeeze() -> None:
    def vowel(word: str, i: int, label: str, t0: float, t1: float) -> Phone:
        return Phone(word, label, t0, t1, 1, 100, 60, None, None, i)

    phones = (
        vowel("the", 0, "AH0", 0.0, 0.05),  # weak
        vowel("cat", 1, "AE1", 0.1, 0.3),  # strong
        vowel("is", 2, "IH1", 0.35, 0.4),  # a function word: weak
        vowel("happy", 3, "AE1", 0.5, 0.7),  # strong: the nucleus
        vowel("happy", 3, "IY0", 0.75, 0.8),  # weak
    )
    pitch = tuple((t / 100, 200.0 if 50 <= t < 70 else 100.0) for t in range(0, 90))
    a = Analysis(Settings(75, 300, 5000), phones, pitch)
    p = prosody(a, load("en-US"))
    assert [s.strong for s in p.syllables] == [False, True, False, True, False]
    assert p.nucleus == 3
    assert p.fall == -12.0  # from an octave above the median down to it
    assert p.squeeze == pytest.approx(0.25)  # weak vowels 0.05 s, strong 0.2 s
