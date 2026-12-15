"""Distances from the native model (distance.py)."""

from dataclasses import replace

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle import distance
from schwazzle.align import read_textgrid
from schwazzle.compare import Pair, compare
from schwazzle.measure import Analysis, analyze


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def test_the_model_itself_is_at_zero(sample: Analysis) -> None:
    d = distance.measure(compare(sample, sample))
    assert d["word_stress"] == 0 and d["intonation"] == 0 and d["pace"] == 0 and d["pauses"] == 0
    assert (
        d["consonant_substitutions"] is None and d["vowel_substitutions"] is None
    )  # no phone recognizer: can't tell
    assert set(d) == {x.id for x in distance.DIMENSIONS}


def test_a_slower_take_with_a_pause(sample: Analysis) -> None:
    """Evenly slower: only the pace moves. A pause where the model has none counts."""
    slow = [replace(p, start=p.start * 1.5, end=p.end * 1.5) for p in sample.phones]
    d = distance.measure(compare(sample, replace(sample, phones=tuple(slow))))
    assert d["pace"] == pytest.approx(0.585, abs=0.01)  # log2(1.5)
    assert d["word_stress"] == pytest.approx(0, abs=0.01) and d["pauses"] == 0
    words = sorted({p.word_index for p in sample.phones})
    late = words[len(words) // 2]  # every word from the middle on starts 0.5 s later
    paused = [
        replace(p, start=p.start + 0.5, end=p.end + 0.5) if p.word_index >= late else p
        for p in sample.phones
    ]
    d = distance.measure(compare(sample, replace(sample, phones=tuple(paused))))
    assert d["pauses"] == pytest.approx(1 / len(words), abs=1e-3)


def test_one_sound_always_wrong_counts_fully(sample: Analysis) -> None:
    c = compare(sample, sample)
    consonants = [p for p in c.pairs if p.ref and not c.accent.is_vowel(p.ref.phone)]
    base = c.accent.base
    counts: dict[str, int] = {}
    for p in consonants:
        counts[base(p.ref.phone)] = counts.get(base(p.ref.phone), 0) + 1  # type: ignore[union-attr]
    sound = max(counts, key=lambda k: counts[k])
    assert counts[sound] >= distance.MIN_TOKENS
    pairs = tuple(
        replace(p, checked=True, codes=("substituted",) if base(p.ref.phone) == sound else ())
        if p.ref and not c.accent.is_vowel(p.ref.phone)
        else p
        for p in c.pairs
    )
    d = distance.measure(replace(c, pairs=pairs))
    assert (
        d["consonant_substitutions"] == 1.0
    )  # every token of that sound, though few of all consonants
    assert d["consonant_deletions"] == 0.0


def test_flat_stress(sample: Analysis) -> None:
    """Every vowel the same length: the stress contrast is lost."""
    phones = list(sample.phones)
    is_vowel = compare(sample, sample).accent.is_vowel
    t, flat = 0.0, []
    for p in phones:
        length = 0.1 if is_vowel(p.phone) else p.duration
        flat.append(replace(p, start=t, end=t + length))
        t += length
    d = distance.measure(compare(sample, replace(sample, phones=tuple(flat))))
    assert d["word_stress"] is not None and d["word_stress"] > 0.2


def test_melody_against_the_nearest_native(sample: Analysis) -> None:
    """Pitch turned upside down runs against the model's melody; but if another native voice
    says it that way, it's a native melody too: nothing to count."""
    mirrored = replace(sample, pitch=tuple((t, 40000 / f) for t, f in sample.pitch))
    assert distance.measure(compare(sample, sample))["intonation"] == 0
    against = distance.measure(compare(sample, mirrored))["intonation"]
    assert against is not None and against > 1
    assert distance.measure(compare(sample, mirrored, natives=[mirrored]))["intonation"] == 0


def test_weak_vowels_said_full_are_apart_from_the_vowels(sample: Analysis) -> None:
    """Every unstressed vowel heard as another vowel: weak vowels at 1, vowels untouched."""
    c = compare(sample, sample)

    def weak(p: Pair) -> bool:
        return p.ref is not None and c.accent.is_vowel(p.ref.phone) and p.ref.phone.endswith("0")

    pairs = tuple(
        replace(p, checked=True, codes=("substituted",) if weak(p) else ())
        if p.ref and c.accent.is_vowel(p.ref.phone)
        else p
        for p in c.pairs
    )
    d = distance.measure(replace(c, pairs=pairs))
    assert d["weak_vowels"] == 1.0 and d["vowel_substitutions"] == 0.0


def test_every_dimension_shows_its_calculation(sample: Analysis) -> None:
    """The page explains each number: steps with the take's numbers, and what was counted."""
    slow = [replace(p, start=p.start * 1.5, end=p.end * 1.5) for p in sample.phones]
    report = distance.explain(compare(sample, replace(sample, phones=tuple(slow))))
    assert report["pace"].steps[-1].endswith(f"= {report['pace'].raw:.2f}")
    stress = report["word_stress"]
    assert stress.rows and len(stress.columns) == len(stress.rows[0].cells)
    assert report["consonant_substitutions"].raw is None  # no recognizer
    assert report["consonant_substitutions"].steps  # but says why


def test_the_tree_adds_up() -> None:
    tree = distance.tree()
    assert set(tree["segments"]) == set(tree["vowels"]) | set(tree["consonants"]) | {"insertions"}
    every = [d for g in ("segments", "prosody", "fluency") for d in tree[g]]
    assert sorted(every) == sorted(d.id for d in distance.DIMENSIONS)


def test_the_makeup_shares_the_gap_and_groups_what_was_heard(sample: Analysis) -> None:
    """Every sound of the most frequent consonant heard as [x]: the gap is all consonants', and
    its finding is that sound said as [x] in all its tokens."""
    c = compare(sample, sample)
    base = c.accent.base
    consonants = [p for p in c.pairs if p.ref and not c.accent.is_vowel(p.ref.phone)]
    counts: dict[str, int] = {}
    for p in consonants:
        counts[base(p.ref.phone)] = counts.get(base(p.ref.phone), 0) + 1  # type: ignore[union-attr]
    sound = max(counts, key=lambda k: counts[k])
    pairs = tuple(
        replace(
            p,
            checked=True,
            heard="x" if base(p.ref.phone) == sound else p.heard,
            codes=("substituted",) if base(p.ref.phone) == sound else (),
        )
        if p.ref and not c.accent.is_vowel(p.ref.phone)
        else p
        for p in c.pairs
    )
    c = replace(c, pairs=pairs)
    measures = distance.explain(c)
    assert c.accent.scoring is not None
    grade = c.accent.scoring.grade({k: m.raw for k, m in measures.items()}, distance.tree())
    m = distance.makeup(grade, measures, c)
    assert m["dimensions"]["consonant_substitutions"]["share"] > 0.5
    assert m["groups"]["consonants"]["share"] == pytest.approx(
        sum(m["dimensions"][d]["share"] for d in distance.tree()["consonants"]), abs=1e-3
    )
    (f,) = m["dimensions"]["consonant_substitutions"]["findings"]
    assert f["heard"] == "[x]" and f["count"] == f["of"] == counts[sound]
