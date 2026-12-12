"""Habits: the catalog, the material, chances and hits in one line, and the statistics."""

import functools
import random
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import parselmouth
import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV, Fakes, write_textgrid
from fastapi.testclient import TestClient
from parselmouth.praat import call

from schwazzle import compare as comparison
from schwazzle import habits, score
from schwazzle.accent import Accent, Habit, Selector, load
from schwazzle.align import read_textgrid
from schwazzle.api import FIRST_LINES, PLAN_LINES, Practice
from schwazzle.compare import compare
from schwazzle.habits import Line, Observation
from schwazzle.measure import Analysis, analyze
from schwazzle.web import create_app

DICTIONARY = Path.home() / "Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict"
SENTENCE = Line("sentence", SAMPLE_TEXT)


@pytest.fixture(scope="module")
def sample() -> Analysis:
    return analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))


@pytest.fixture(scope="module")
def accent() -> Accent:
    return load()


def _observe(ref: Analysis, you: Analysis, line: Line = SENTENCE) -> dict[str, list[Observation]]:
    a = load()
    out: dict[str, list[Observation]] = {}
    for o in habits.observe(a.habits, line, compare(ref, you, a), ref, you, a):
        out.setdefault(o.habit, []).append(o)
    return out


def _change(a: Analysis, word: str, phone: str, **changes: object) -> Analysis:
    phones = list(a.phones)
    i = next(k for k, p in enumerate(phones) if p.word == word and p.phone == phone)
    phones[i] = replace(phones[i], **changes)  # type: ignore[arg-type]
    return replace(a, phones=tuple(phones))


def test_catalog(accent: Accent) -> None:
    ids = [h.id for h in accent.habits]
    assert len(ids) == len(set(ids)) >= 25
    assert {h.kind for h in accent.habits} <= set(habits.KINDS)
    parts = [p.id for p in accent.parts]
    assert {h.part for h in accent.habits} <= set(parts)
    assert {"vowels", "consonants", "rhythm", "intonation"} <= {h.part for h in accent.habits}


def test_anatomy(accent: Accent) -> None:
    """Every part a comparison note can name is in the accent's anatomy, segmentals first."""
    ids = [p.id for p in accent.parts]
    assert len(ids) == len(set(ids))
    assert {
        comparison.VOWELS, comparison.DIPHTHONGS, comparison.CONSONANTS,
        comparison.VOICING, comparison.RHYTHM, comparison.INTONATION,
    } <= set(ids)  # fmt: skip
    branches = [p.branch for p in accent.parts]
    assert branches == sorted(branches, key=["segmentals", "prosody"].index)
    assert accent.session is not None and len(accent.session.sentences) >= 20
    assert len(accent.words) >= 1000 and len(set(accent.words)) == len(accent.words)


@pytest.mark.skipif(not DICTIONARY.exists(), reason="aligner dictionary not downloaded")
def test_words_are_in_the_aligner_dictionary(accent: Accent) -> None:
    known = {line.split("\t")[0] for line in DICTIONARY.read_text(encoding="utf-8").splitlines()}
    assert not set(accent.words) - known


def test_plan_alternates_and_does_not_repeat_words(accent: Accent) -> None:
    assert accent.session is not None
    lines = habits.plan(accent, random.Random(1), 100)
    assert [line.kind for line in lines[:4]] == ["words", "sentence", "words", "sentence"]
    words = [w for line in lines if line.kind == "words" for w in line.text.split(", ")]
    assert len(words) == 50 * accent.session.words_per_line == len(set(words))
    assert lines == habits.plan(accent, random.Random(1), 100)


def test_the_same_recording_shows_no_habit(sample: Analysis) -> None:
    seen = _observe(sample, sample)
    assert seen and not any(o.hit for os in seen.values() for o in os)
    # chances for sounds, length, voicing and phrasing in this one sentence
    assert {"weak-vowels-long", "final-devoicing", "pauses", "fleece"} <= set(seen)
    # word lines don't give sentence-only habits a chance
    assert "pauses" not in _observe(sample, sample, Line("words", SAMPLE_TEXT))


def test_selector_position_and_next_sound(sample: Analysis, accent: Accent) -> None:
    where = habits._Positions(sample.phones, accent)
    by = {(p.word, p.phone): p for p in sample.phones}
    final_voiced = Selector(("B", "D", "G", "V", "Z"), position="final")
    assert where.selects(final_voiced, by["always", "Z"])
    assert where.selects(final_voiced, by["and", "D"])
    assert not where.selects(final_voiced, by["degree", "D"])  # first, not last
    before_n = Selector(("vowels",), stress="1", before=Selector(("N",)))
    assert where.selects(before_n, by["and", "AE1"])
    assert not where.selects(before_n, by["always", "AO1"])


def test_final_devoicing_and_long_weak_vowels(sample: Analysis) -> None:
    you = _change(sample, "and", "D", voicing=0.1)
    the = next(p for p in sample.phones if p.word == "the" and p.phone == "AH0")
    you = _change(you, "the", "AH0", end=the.end + 0.12)
    seen = _observe(sample, you)
    assert [o.item for o in seen["final-devoicing"] if o.hit] == ["and"]
    assert [o.item for o in seen["weak-vowels-long"] if o.hit] == ["the"]


def test_word_stress(sample: Analysis) -> None:
    """In "superlative" the reference stresses ER1; you make the first syllable strongest."""
    word = [p for p in sample.phones if p.word == "superlative" and p.phone[-1].isdigit()]
    ref, you = sample, sample
    for p in word:
        strong_ref, strong_you = p.phone == "ER1", p.phone == "UH0"
        ref = _change(ref, "superlative", p.phone, end=p.start + (0.2 if strong_ref else 0.06))
        ref = _change(ref, "superlative", p.phone, intensity=80.0 if strong_ref else 70.0)
        you = _change(you, "superlative", p.phone, end=p.start + (0.2 if strong_you else 0.06))
        you = _change(you, "superlative", p.phone, intensity=80.0 if strong_you else 70.0)
    hits = [o for o in _observe(ref, you)["word-stress"] if o.hit]
    assert [o.item for o in hits] == ["superlative"] and hits[0].detail == "syllable 1 of 4"


def test_pause_between_words(sample: Analysis) -> None:
    cut = max(p.end for p in sample.phones if p.word == "want")
    you = replace(
        sample,
        phones=tuple(
            replace(p, start=p.start + 0.4, end=p.end + 0.4) if p.start >= cut else p
            for p in sample.phones
        ),
    )
    hits = [o.item for o in _observe(sample, you)["pauses"] if o.hit]
    assert hits == ["want to"]


def test_flat_pitch_and_no_final_fall(sample: Analysis) -> None:
    t = np.arange(0.0, sample.phones[-1].end, 0.01)
    last = next(p.start for p in sample.phones if p.word == "degree")
    lively = tuple(
        (float(x), 140.0 if x >= last else (160.0 if i % 20 < 10 else 260.0))
        for i, x in enumerate(t)
    )
    flat = tuple((float(x), 200.0) for x in t)
    seen = _observe(replace(sample, pitch=lively), replace(sample, pitch=flat))
    assert [o.hit for o in seen["flat-pitch"]] == [True]
    assert [o.hit for o in seen["no-final-fall"]] == [True]
    seen = _observe(replace(sample, pitch=lively), replace(sample, pitch=lively))
    assert [o.hit for o in seen["flat-pitch"] + seen["no-final-fall"]] == [False, False]


def test_npvi() -> None:
    assert habits.npvi([0.1, 0.1, 0.1]) == 0
    assert habits.npvi([0.1, 0.2]) == pytest.approx(100 / 1.5)


def _habit(tolerance: float = 0.25, kind: str = "vowel") -> Habit:
    return Habit("h", "vowels", "H", "", kind, Selector(), "all", tolerance)


def _seen(hits: int, misses: int, items: int) -> list[tuple[int, Observation]]:
    out = [Observation("h", f"w{i % items}", i < hits) for i in range(hits + misses)]
    return list(enumerate(out))


@pytest.mark.parametrize(
    ("hits", "misses", "items", "state"),
    [
        (0, 0, 1, "waiting"),
        (2, 2, 4, "checking"),  # too little evidence
        (8, 2, 3, "checking"),  # clear, but in too few different words
        (8, 2, 10, "found"),
        (1, 1, 2, "checking"),
        (0, 12, 12, "cleared"),
        (1, 19, 20, "cleared"),  # an outlier doesn't make a habit
        (4, 8, 12, "checking"),  # a third of the time: not clearly above a quarter
        (16, 32, 20, "occasional"),  # the same, known well enough: a bit above
        (12, 48, 20, "cleared"),  # a fifth of the time, known well enough: a bit below
    ],
)
def test_judge(hits: int, misses: int, items: int, state: str) -> None:
    s = habits.judge(_habit(), _seen(hits, misses, items), confidence=0.95, min_items=5)
    assert s.state == state
    assert (s.chances, s.hits) == (hits + misses, hits)
    assert len(s.examples) == min(hits, items, habits.EXAMPLES)
    assert len({e.observation.item for e in s.examples}) == len(s.examples)


def test_a_session_always_ends() -> None:
    """Undecided at the start, a habit is settled by the last line: the confidence asked for
    eases as lines are read, and at the end what is still open goes to the likelier side."""
    seen = _seen(3, 4, 5)
    judge = functools.partial(habits.judge, _habit(), seen, confidence=0.95, min_items=5)
    assert judge(progress=0).state == "checking"
    assert judge(progress=1).state in habits.DECIDED
    assert habits.judge(_habit(), [], confidence=0.95, min_items=5, progress=1).state == "waiting"


def test_unreliable_habits_are_neither_found_nor_scored() -> None:
    h = replace(_habit(), reliable=False)
    s = habits.judge(h, _seen(9, 0, 9), confidence=0.95, min_items=5)
    assert s.state == "unreliable" and habits.excess(s) is None
    assert habits.score([s]) is None


def test_recognizer_habits_need_the_recognizer() -> None:
    h = _habit(kind="substituted")
    s = habits.judge(h, [], confidence=0.95, min_items=5, recognized=False)
    assert s.state == "unavailable"


def test_session(practice: Practice, fakes: Fakes, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        practice.habits_start(confidence=1.5)
    s = practice.habits_start(seed=3, confidence=0.9)
    assert s.confidence == 0.9 and practice.habits_status(s.id).confidence == 0.9
    assert s.plan[0].kind == "words" and not s.lines and not s.finished
    assert all(h.state == ("waiting" if h.habit.reliable else "unreliable") for h in s.standings)
    # the fake aligner gives the sample's words whatever the text: fine for counting
    phones = read_textgrid(SAMPLE_TEXTGRID).phones
    fakes.mishear = {i: "s" for i, p in enumerate(phones) if p.label == "DH"}
    s = practice.habits_line(s.id, 1, SAMPLE_WAV)
    assert [line.index for line in s.lines] == [1] and s.lines[0].attempt
    th = next(h for h in s.standings if h.habit.id == "th")
    assert (th.chances, th.hits, th.state) == (1, 1, "checking")
    assert th.examples[0].observation.detail == "[s]"
    assert s.standings[0].habit.id == "th"  # most likely yours first

    silent = tmp_path / "silent.wav"
    with wave.open(str(silent), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 16000)
    s = practice.habits_line(s.id, 2, silent)
    assert "couldn't hear any speech" in s.lines[1].error
    with pytest.raises(ValueError):
        practice.habits_line(s.id, 10_000, SAMPLE_WAV)


def test_session_without_recognizer(practice: Practice) -> None:
    practice._recognize = None
    s = practice.habits_start()
    th = next(h for h in s.standings if h.habit.id == "th")
    assert th.state == "unavailable"


def test_session_over_the_web(practice: Practice) -> None:
    client = TestClient(create_app(practice))
    s = client.post("/api/habits", json={"mergers": ["cot-caught"]}).json()
    assert s["mergers"] == ["cot-caught"] and len(s["plan"]) == FIRST_LINES
    with SAMPLE_WAV.open("rb") as f:
        r = client.post(f"/api/habits/{s['id']}/lines/0", files={"audio": ("a.wav", f)})
    assert r.status_code == 200
    line = r.json()["lines"][0]
    assert line["you_audio_url"].startswith("/media/") and "observations" not in line
    assert client.get(f"/api/habits/{s['id']}").json()["lines"] == r.json()["lines"]
    assert client.get("/api/habits/20200101-000000-abcdef").status_code == 404
    assert client.get("/api/habits/..%2f..").status_code == 404


def _paused(folder: Path, after: set[str], pause: float) -> tuple[Path, Path]:
    """The sample with a pause after each word in `after`: its recording and alignment."""
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    rate = sound.sampling_frequency
    tg = parselmouth.read(str(SAMPLE_TEXTGRID))
    cuts = sorted(w.end for w in read_textgrid(SAMPLE_TEXTGRID).words if w.label in after)
    parts, t = [], 0.0
    for c in cuts:
        parts += [sound.extract_part(t, c), parselmouth.Sound(np.zeros(int(pause * rate)), rate)]
        t = c
    parts.append(sound.extract_part(t, sound.duration))
    wav = folder / "paused.wav"
    parselmouth.Sound.concatenate(parts).save(str(wav), "WAV")
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    for i in range(1, int(call(tg, "Get number of tiers")) + 1):
        out: list[tuple[float, float, str]] = []
        for j in range(1, int(call(tg, "Get number of intervals", i)) + 1):
            a = call(tg, "Get start time of interval", i, j)
            b = call(tg, "Get end time of interval", i, j)
            shift = pause * sum(c <= a + 1e-6 for c in cuts)
            if any(abs(a - c) < 1e-6 for c in cuts):
                out.append((a + shift - pause, a + shift, ""))
            out.append((a + shift, b + shift, call(tg, "Get label of interval", i, j)))
        tiers[call(tg, "Get tier name", i)] = out
    return wav, write_textgrid(folder / "paused.TextGrid", tiers)


def test_diagnosis(practice: Practice, fakes: Fakes, tmp_path: Path) -> None:
    """A long pause and misheard th sounds: the score, and what each habit costs on it."""
    wav, fakes.your_textgrid = _paused(tmp_path, {"you", "always", "want", "see"}, 0.4)
    phones = read_textgrid(SAMPLE_TEXTGRID).phones
    fakes.mishear = {i: "d" for i, p in enumerate(phones) if p.label == "DH"}
    s = practice.habits_start(seed=1)
    with pytest.raises(ValueError, match="at least 3 lines"):
        practice.habits_diagnosis(s.id)
    for i in (1, 3, 5):  # sentences: pauses count there
        s = practice.habits_line(s.id, i, wav)
    d = practice.habits_diagnosis(s.id)
    assert d.target == "American" and d.lines == (1, 3, 5)
    assert [a for a, _ in d.accents][0] in ("American", "Spanish")
    assert d.you == pytest.approx(dict(d.accents)["American"])
    by = {e.habit.id: e for e in d.effects}
    assert by["pauses"].method == "resynthesis" and by["pauses"].lines == 3
    assert by["pauses"].share == 1 and by["pauses"].fixed.endswith("habit-pauses.wav")
    assert by["th"].method == "muting"
    assert [e.gain for e in d.effects] == sorted((e.gain for e in d.effects), reverse=True)
    # the shorter pause shows in the corrected recording
    fixed = parselmouth.Sound(str(practice.file(by["pauses"].fixed)))
    plain = parselmouth.Sound(str(practice.file(by["pauses"].plain)))
    assert fixed.duration < plain.duration - 0.2
    # kept until another line is analyzed
    scored = fakes.scored
    assert practice.habits_diagnosis(s.id).to_dict() == d.to_dict() and fakes.scored == scored
    client = TestClient(create_app(practice))
    r = client.post(f"/api/habits/{s.id}/diagnosis").json()
    assert r["effects"][0]["habit"]["id"] in by
    assert all(e["points"] == score.points(e["gain"], d.reference) for e in r["effects"])


PRONOUNCE = {
    "the": ("DH", "AH0"),
    "weather": ("W", "EH1", "DH", "ER0"),
    "is": ("IH1", "Z"),
    "nice": ("N", "AY1", "S"),
    "think": ("TH", "IH1", "NG", "K"),
    "cup": ("K", "AH1", "P"),
    "dog": ("D", "AO1", "G"),
}


def test_expected_chances(accent: Accent) -> None:
    by = {h.id: h for h in accent.habits}
    line = Line("sentence", "The weather is nice.")
    sounds = habits._pronounce(line.text, PRONOUNCE)
    chances = {i: habits.expected_chances(by[i], line, sounds, accent) for i in by}
    assert chances["th"] == 2
    assert chances["word-stress"] == 1  # weather
    assert chances["pauses"] == 3
    assert chances["no-final-fall"] == 1
    assert chances["even-rhythm"] == 0  # too few vowels
    words = Line("words", "the, weather, is, nice")
    assert habits.expected_chances(by["pauses"], words, sounds, accent) == 0  # sentences only


def test_lines_chosen_for_undecided_habits(accent: Accent) -> None:
    """With only th undecided, word lines are full of th; with nothing to learn, random."""
    standings = [habits.judge(h, [], confidence=0.95, min_items=5) for h in accent.habits]
    only_th = [s if s.habit.id == "th" else replace(s, state="cleared") for s in standings]
    words = tuple(PRONOUNCE)
    assert accent.session is not None
    session = replace(accent.session, words_per_line=2)
    small = replace(accent, words=words, session=session)
    for seed in range(5):
        line = habits.extend(small, [], random.Random(seed), 1, only_th, PRONOUNCE)[0]
        assert set(line.text.split(", ")) <= {"the", "weather", "think"}
    decided = [replace(s, state="cleared") for s in standings]
    seen: set[str] = set()
    for seed in range(20):
        line = habits.extend(small, [], random.Random(seed), 1, decided, PRONOUNCE)[0]
        seen |= set(line.text.split(", "))
    assert seen == set(words)


def test_plan_grows(practice: Practice) -> None:
    s = practice.habits_start(seed=2)
    first = s.plan
    s = practice.habits_more(s.id, 10)
    assert s.plan[: len(first)] == first and len(s.plan) == 10
    assert [x.kind for x in s.plan] == ["words", "sentence"] * 5
    assert len(practice.habits_more(s.id, 4).plan) == 10  # never shrinks
    assert len(practice.habits_more(s.id, 10_000).plan) == PLAN_LINES
    texts = [x.text for x in practice.habits_status(s.id).plan if x.kind == "sentence"]
    assert len(set(texts)) == len(texts)  # no sentence twice while others are left
    client = TestClient(create_app(practice))
    s2 = client.post("/api/habits", json={}).json()
    r = client.post(f"/api/habits/{s2['id']}/plan", json={"upto": 8})
    assert r.status_code == 200 and len(r.json()["plan"]) == 8


def test_score(accent: Accent) -> None:
    """At or under tolerance: 100. A habit always shown, over many chances, counts nearly 1;
    in one chance, little. Unavailable habits and habits without chances don't count."""
    by = {h.id: h for h in accent.habits}
    th, kit = by["th"], by["kit"]

    def standing(h: Habit, chances: int, hits: int, state: str = "checking") -> habits.Standing:
        return habits.Standing(h, state, chances, hits, chances, 0.5, ())

    assert habits.score([standing(kit, 20, 0)]) == 100
    assert habits.score([standing(kit, 20, round(20 * kit.tolerance))]) == pytest.approx(100, abs=2)
    always = habits.score([standing(kit, 40, 40), standing(th, 40, 0)])
    once = habits.score([standing(kit, 1, 1), standing(th, 40, 0)])
    assert always is not None and once is not None and always < 60 < once
    assert habits.score([standing(th, 10, 10, "unavailable"), standing(kit, 0, 0)]) is None
    weighted = habits.score([standing(kit, 40, 40), standing(th, 40, 0)], {"th": 3.0})
    assert weighted is not None and weighted > always


def test_merger(sample: Analysis) -> None:
    """LOT ("want") said like THOUGHT ("always"): the pair is merged; said as the reference
    says it, not. With the cot-caught merger switched on, no chance."""
    always = next(p for p in sample.phones if p.word == "always" and p.phone == "AO1")
    merged = _change(sample, "want", "AA1", formants_z=always.formants_z)
    [kept] = _observe(sample, sample)["lot-thought-merger"]
    assert not kept.hit and kept.value == pytest.approx(1.0)
    [lost] = _observe(sample, merged)["lot-thought-merger"]
    assert lost.hit and lost.value == pytest.approx(0.0)
    a = load().with_mergers(["cot-caught"])
    seen = habits.observe(a.habits, SENTENCE, compare(sample, merged, a), sample, merged, a)
    assert not [o for o in seen if o.habit == "lot-thought-merger"]


def test_aspiration(sample: Analysis) -> None:
    """The p of "superlative" (before the stressed vowel) is aspirated in the sample: said
    with the voice starting at once, it is a hit; as the native says it, not."""
    p = next(x for x in sample.phones if x.word == "superlative" and x.phone == "P")
    assert p.vot is not None and p.vot > 0.04
    [kept] = _observe(sample, sample)["aspiration"]
    assert not kept.hit
    flat = _change(sample, "superlative", "P", vot=0.01)
    [lost] = _observe(sample, flat)["aspiration"]
    assert lost.hit and lost.item == "superlative"


def test_vot_saved(sample: Analysis) -> None:
    from schwazzle.measure import Phone

    [row] = [r for r in sample.rows() if r["word"] == "superlative" and r["phone"] == "P"]
    assert Phone.of_row(row).vot == pytest.approx(row["vot_ms"] / 1000)
