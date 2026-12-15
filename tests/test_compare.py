from dataclasses import replace

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.compare import MISSING, compare
from schwazzle.measure import Analysis, analyze


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


def test_same_recording_has_no_notes(sample: Analysis) -> None:
    c = compare(sample, sample)
    assert len(c.pairs) == len(sample.phones)
    assert all(p.ref is p.you or p.ref == p.you for p in c.pairs)
    assert not c.top()
    assert all(p.duration_ratio == pytest.approx(1) for p in c.pairs)


def test_detects_a_long_sound_and_a_shifted_vowel(sample: Analysis) -> None:
    phones = list(sample.phones)
    i = next(k for k, p in enumerate(phones) if p.word == "always" and p.phone == "AO1")
    aw = phones[i]
    assert aw.formants_z is not None
    phones[i] = replace(
        aw, end=aw.end + 0.15, formants_z=(aw.formants_z[0] + 1.5, *aw.formants_z[1:])
    )
    c = compare(sample, replace(sample, phones=tuple(phones)))
    worst = c.top()[0]
    assert (worst.word, worst.phone) == ("always", "AO1")
    assert any(n.startswith("duration ×") for n in worst.notes)
    assert any(n.startswith("vowel quality differs") for n in worst.notes)
    row = c.to_dict()["pairs"][c.pairs.index(worst)]
    assert row["ipa"] == "ɔ" and row["example"] == "thought"


def test_missing_phone_is_reported(sample: Analysis) -> None:
    fewer = replace(sample, phones=tuple(p for p in sample.phones if p.word != "the"))
    c = compare(sample, fewer)
    assert sum(MISSING in p.notes for p in c.pairs) == 2  # DH AH0


def _with(sample: Analysis, word: str, phone: str, **changes: object) -> Analysis:
    phones = list(sample.phones)
    i = next(k for k, p in enumerate(phones) if p.word == word and p.phone == phone)
    phones[i] = replace(phones[i], **changes)  # type: ignore[arg-type]
    return replace(sample, phones=tuple(phones))


def _notes(c: object, word: str) -> list[str]:
    return [n for p in c.pairs if p.word == word for n in p.notes]  # type: ignore[attr-defined]


def test_diphthong_onset_and_movement(sample: Analysis) -> None:
    """FLEECE is a diphthong (/ij/): its onset and offset are compared, not its middle."""
    ref = _with(sample, "see", "IY1", track_z=((0.0, 0.0), (-1.0, 1.0)))
    shifted = _with(ref, "see", "IY1", track_z=((1.5, 0.0), (-1.0, 1.0)))
    assert _notes(compare(ref, shifted), "see") == [
        "diphthong onset differs from the reference's (see the vowel chart)"
    ]
    flat = _with(ref, "see", "IY1", track_z=((-0.5, 0.5), (-0.6, 0.6)))
    assert "diphthong moves 10% as far as the reference's" in _notes(compare(ref, flat), "see")


def test_cot_caught_merger_is_a_setting(sample: Analysis) -> None:
    """Saying "always" with the vowel of "want" differs, unless the merger is switched on."""
    lot = next(p for p in sample.phones if p.word == "want" and p.phone == "AA1")
    you = _with(sample, "always", "AO1", formants_z=lot.formants_z, track_z=lot.track_z)
    assert any("vowel quality" in n for n in _notes(compare(sample, you), "always"))
    merged = load().with_mergers(["cot-caught"])
    assert not _notes(compare(sample, you, merged), "always")
    row = next(r for r in compare(sample, you, merged).to_dict()["pairs"] if r["word"] == "always")
    assert row["ipa"] == "ɑ"


def test_merger_still_judges_the_sound_merged_into(sample: Analysis) -> None:
    """With the merger on, LOT ("want") is still compared with the reference's LOT; THOUGHT
    is only skipped when the reference has no LOT to compare it with."""
    lot = next(p for p in sample.phones if p.word == "want" and p.phone == "AA1")
    assert lot.formants_z is not None
    off = _with(sample, "want", "AA1", formants_z=(lot.formants_z[0] + 2, lot.formants_z[1]))
    merged = load().with_mergers(["cot-caught"])
    assert any("vowel quality" in n for n in _notes(compare(sample, off, merged), "want"))
    no_lot = replace(sample, phones=tuple(p for p in sample.phones if p.word != "want"))
    thought = next(p for p in sample.phones if p.word == "always" and p.phone == "AO1")
    assert thought.formants_z is not None
    you = _with(no_lot, "always", "AO1", formants_z=(thought.formants_z[0] + 2, 0.0))
    assert not any("vowel" in n for n in _notes(compare(no_lot, you, merged), "always"))
    assert any("vowel" in n for n in _notes(compare(no_lot, you), "always"))


def test_what_the_recognizer_heard_is_shown_in_the_accents_symbols() -> None:
    """The recognizer writes GOAT [oʊ]; the app writes /ow/ (phones.yaml `heard` vs `ipa`)."""
    from schwazzle.compare import _shown

    accent = load()
    assert _shown("oʊ", "OW1", accent) == "ow"
    assert _shown("oʊ", "", accent) == "ow"  # heard where nothing was expected
    assert _shown("s", "S", accent) == "s" and _shown("", "S", accent) == ""


def test_a_sound_the_dictionary_also_allows_is_no_substitution(sample: Analysis) -> None:
    """always: /ɔlwijz/ or /ɑlwijz/, both native. Heard with [ɑː], no substitution; with
    [æ], one."""
    import numpy as np

    from schwazzle.recognize import Heard, Recognition

    accent = load()
    i = next(k for k, p in enumerate(sample.phones) if p.word == "always" and p.phone == "AO1")

    def heard(instead: str | None) -> Recognition:
        hs = tuple(
            Heard(
                instead if k == i and instead else accent.phone(p.phone).recognized,
                p.start,
                p.end,
                p.word_index,
            )
            for k, p in enumerate(sample.phones)
        )
        labels = tuple(sorted({h.ipa for h in hs} | {"æ", "ɑː"}))
        frames = int(sample.phones[-1].end / 0.02) + 2
        return Recognition(hs, labels, np.zeros((frames, len(labels))))

    you = replace(sample, phones=tuple(replace(p) for p in sample.phones))  # its own phones

    def substituted(instead: str) -> bool:
        c = compare(sample, you, accent, (heard(None), heard(instead)))
        (pair,) = [p for p in c.pairs if p.you is you.phones[i]]
        return "substituted" in pair.codes

    assert not substituted("ɑː")
    assert substituted("æ")
