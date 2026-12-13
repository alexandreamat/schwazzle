"""Phone recognition (recognize.py): symbols into phones, and how unlike two sounds are."""

import numpy as np

from schwazzle import recognize


def test_a_vowel_and_its_r_written_as_one_are_split() -> None:
    symbols = frozenset({"k", "ɑː", "ɹ", "aɪ"})
    heard = recognize.split_phones([("k", 0), ("ɑːɹ", 2), ("r", 5), ("aɪ", 7)], symbols, 10)
    assert [h.ipa for h in heard] == ["k", "ɑː", "ɹ", "r", "aɪ"]  # a trilled [r] stays itself


def test_a_sound_is_not_unlike_itself() -> None:
    frames = np.eye(8, dtype=np.float16)[[0, 0, 1, 1, 2, 3, 4, 5]]
    r = recognize.Recognition((), (), np.zeros((8, 1), np.float16), frames)
    assert recognize.unlike(r, (0.0, 0.08), r, (0.0, 0.08)) == 0
    assert recognize.unlike(r, (0.0, 0.04), r, (0.04, 0.08)) == 1  # orthogonal frames
    assert recognize.unlike(r, (0.0, 0.0), r, (0.12, 0.16)) is not None  # at least a frame
