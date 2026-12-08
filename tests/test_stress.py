from dataclasses import replace

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle import stress
from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.compare import compare
from schwazzle.measure import Analysis, analyze


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def test_words_of_two_or_more_vowels(sample: Analysis) -> None:
    ws = stress.word_stress(sample, sample, load())
    words = [w.word for w in ws]
    assert "superlative" in words and "always" in words and "see" not in words
    sup = next(w for w in ws if w.word == "superlative")
    assert len(sup.vowels) == len(sup.ref) == len(sup.you) == 4
    assert sup.dictionary == 1  # su-PER-la-tive
    assert sup.ref_top == sup.you_top  # the same recording
    # each cue is against the word's mean
    assert abs(sum(c.duration for c in sup.ref)) < 1e-6


def test_the_longest_loudest_highest_vowel_is_stressed(sample: Analysis) -> None:
    accent = load()
    w = next(w for w in stress.word_stress(sample, sample, accent) if w.word == "superlative")
    vowels = [p for p in sample.phones if p.word_index == w.index and accent.is_vowel(p.phone)]
    # make the last vowel much longer and louder in "yours": it becomes the stressed one
    last = vowels[-1]
    louder = replace(last, end=last.start + 4 * last.duration, intensity=(last.intensity or 0) + 12)
    you = replace(sample, phones=tuple(louder if p is last else p for p in sample.phones))
    w2 = next(x for x in stress.word_stress(sample, you, accent) if x.word == "superlative")
    assert w2.you_top == 3 and w2.ref_top == w.ref_top


def test_comparison_carries_word_stress(sample: Analysis) -> None:
    d = compare(sample, sample).to_dict()
    assert d["stress"] and {"vowels", "ref", "you", "ref_top", "you_top"} <= set(d["stress"][0])


def test_sentence_stress_is_the_word_the_pitch_moves_most_on(sample: Analysis) -> None:
    m = stress.movements(sample)
    assert set(m) == {p.word_index for p in sample.phones if p.word_index >= 0}
    top = stress.emphasis(sample)
    if top is not None:
        assert m[top] == max(m.values())
    # flatten the pitch of every word but one: that word now clearly stands out
    words = stress._words(sample)
    w = max(words, key=lambda i: len(words[i]))
    t0, t1 = words[w][0].start, words[w][-1].end
    # 120 Hz everywhere, but 120 and 180 Hz in turn on that word
    pitch = tuple(
        (t, 180.0 if t0 <= t < t1 and k % 2 else 120.0) for k, (t, _) in enumerate(sample.pitch)
    )
    assert stress.emphasis(replace(sample, pitch=pitch)) == w
