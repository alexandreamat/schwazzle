"""Live practice: the tracker on streamed sound, one-word tries, voice profiles and vowel
targets."""

import dataclasses
import os
import shlex
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth
import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV
from fastapi.testclient import TestClient

from schwazzle import api, live, score, trace
from schwazzle.accent import load
from schwazzle.align import MFA_ENV, read_textgrid
from schwazzle.api import Practice
from schwazzle.measure import Analysis, Phone, analyze
from schwazzle.web import create_app


def stream(tracker: live.Tracker, x: np.ndarray, rate: float) -> list[live.Frame]:
    n, frames = int(0.05 * rate), []
    for i in range(0, x.size, n):
        frames += tracker.feed(x[i : i + n])
    return frames


def test_tracker_matches_the_full_analysis() -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    analysis = analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))
    profile = live.Profile.of(analysis)
    frames = stream(live.Tracker(rate, profile), x, rate)
    assert abs(frames[-1].t - sound.duration) < 0.1  # every stretch analyzed, in order
    voiced = [f for f in frames if f.f0 is not None]
    assert len(voiced) > 0.3 * len(frames)
    # pitch in the same range as the full analysis
    assert abs(np.median([f.f0 for f in voiced]) - profile.median_f0) < 0.1 * profile.median_f0
    # vowel positions spread around the speaker's mean, as z-scores should
    zs = np.array([f.z for f in frames if f.z is not None])
    assert len(zs) > 20 and np.all(np.abs(np.median(zs, axis=0)) < 1.0)


def test_the_native_voice_nearest_yours_is_picked() -> None:
    """Given two reference voices, the one whose pitch is nearest the speaker's (a man, about
    100 Hz here) is picked after half a second of voice and vowels are placed with it; until
    then they are placed with the voice last used, from the first frame of voice: the chart
    never waits (it once drew nothing for a whole take in a noisy room)."""
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    you = live.Profile.of(analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID)))
    high = dataclasses.replace(you, median_f0=2 * you.median_f0)
    tracker = live.Tracker(rate, high, voices={"higher": high, "like you": you})
    frames = stream(tracker, x, rate)
    assert tracker.voice == "like you" and tracker.profile == you
    voiced = [f for f in frames if f.f0 is not None]
    speech = read_textgrid(SAMPLE_TEXTGRID).phones[0].start  # before it, room noise
    assert next(f for f in voiced if f.t >= speech).z is not None  # a dot from the first frame
    assert sum(f.z is not None for f in voiced) > 0.7 * len(voiced)
    assert live.nearest_voice({"a": you, "b": high}, 1.6 * you.median_f0) == "b"


def test_room_noise_does_not_pick_the_voice() -> None:
    """Blips of 'voice' one or two frames long, as a room makes, aren't counted."""
    rate, rng = 16000, np.random.default_rng(1)
    x = rng.normal(0, 1e-4, rate * 3)
    t = np.arange(int(0.03 * rate)) / rate
    for start in np.arange(0.1, 2.9, 0.2):  # 30 ms tones with harmonics, 470 Hz
        i = int(start * rate)
        x[i : i + t.size] += sum(0.2 / k * np.sin(2 * np.pi * 470 * k * t) for k in range(1, 6))
    you = live.Profile((500.0, 1500.0), (200.0, 400.0), 110.0, 5000.0)
    tracker = live.Tracker(rate, voices={"low": you})
    stream(tracker, x, rate)
    assert tracker.voice is None


def test_silence_has_no_pitch() -> None:
    frames = stream(live.Tracker(16000), np.random.default_rng(0).normal(0, 1e-4, 16000), 16000)
    assert frames and all(f.f0 is None and f.z is None for f in frames)


def sample_profile() -> live.Profile:
    return live.Profile.of(analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID)))


@pytest.mark.parametrize("hz", [1500.0, 300.0, 126.0])
def test_a_pure_tone_is_not_a_voice(hz: float) -> None:
    rate = 16000
    t = np.arange(rate) / rate
    frames = stream(live.Tracker(rate, sample_profile()), 0.3 * np.sin(2 * np.pi * hz * t), rate)
    assert frames and not any(f.f0 is not None for f in frames)


def test_noise_is_not_a_voice() -> None:
    rate = 16000
    x = np.random.default_rng(1).normal(0, 0.2, rate)
    frames = stream(live.Tracker(rate, sample_profile()), x, rate)
    assert frames and not any(f.f0 is not None for f in frames)


def test_profile_round_trip_and_check() -> None:
    p = live.Profile((500.0, 1500.0), (150.0, 400.0), 120.0, 5000.0)
    assert live.Profile.from_dict(p.to_dict()) == p
    with pytest.raises(ValueError):
        live.Profile.from_dict(p.to_dict() | {"median_f0": 5})


def test_a_word_try_measures_its_vowel(practice: Practice, monkeypatch: pytest.MonkeyPatch) -> None:
    """By word: the aligner finds the word, its vowel is measured as a target is."""
    profile = sample_profile()
    it = live.Target("ɪ", "it", False, ((0.0, 0.0),), 0.0, 0.0)
    setup = api.LiveSetup(profile, (it,), "", live.ON_TARGET)
    monkeypatch.setattr(practice, "live_setup", lambda voice=None: setup)
    alignment = read_textgrid(SAMPLE_TEXTGRID)
    analysis = analyze(SAMPLE_WAV, alignment)
    # the first /ɪ/ of the alignment (the stand-in aligner gives the whole sample's)
    want = next(p for p in analysis.phones if load().phone(p.phone).ipa == "ɪ" and p.formants)
    upload = practice.data_dir / "try.wav"
    parselmouth.Sound(str(SAMPLE_WAV)).extract_part(0, want.end + 0.3).save(str(upload), "WAV")
    points = practice.word_vowel(upload, "ɪ")
    assert len(points) == 1
    assert np.allclose(points, live.points(want, load(), profile), atol=0.3)
    with pytest.raises(ValueError):
        practice.word_vowel(upload, "nonsense")


def test_live_word_endpoint(practice: Practice) -> None:
    client = TestClient(create_app(practice))
    with SAMPLE_WAV.open("rb") as f:
        r = client.post(
            "/api/live/word",
            files={"audio": ("try.wav", f, "audio/wav")},
            data={"ipa": "nonsense"},
        )
    assert r.status_code == 400  # no such target vowel


def test_every_recording_is_kept(practice: Practice) -> None:
    """Each recording sent is kept as it came, with what it was for and what came of it."""
    client = TestClient(create_app(practice))

    def send(voice: str) -> Any:
        with SAMPLE_WAV.open("rb") as f:
            files = {"audio": ("rec.wav", f, "audio/wav")}
            return client.post(
                "/api/attempt", files=files, data={"text": SAMPLE_TEXT, "voice": voice}
            )

    r = send("af_bella")
    assert r.status_code == 200, r.text
    assert send("nobody").status_code == 400  # no such voice
    good, failed = trace.recordings(practice.data_dir, "attempt")
    assert good["text"] == SAMPLE_TEXT and good["attempt"] == r.json()["id"]
    assert good["path"].read_bytes() == SAMPLE_WAV.read_bytes()
    assert failed["error"] and "attempt" not in failed


def test_diphthongs() -> None:
    accent = load()
    found = {p.ipa for p in accent.phones.values() if p.diphthong}
    assert found == {"ij", "ej", "aj", "oj", "ʉw", "ow", "aw"}
    assert "father" in live.examples_text(accent)


def test_live_websocket(practice: Practice) -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    pcm = (np.clip(sound.values[0], -1, 1) * 32767).astype("<i2")
    rate = int(sound.sampling_frequency)
    client = TestClient(create_app(practice))
    with client.websocket_connect("/api/live") as ws:
        ws.send_json({"rate": rate, "profile": None})
        ws.send_bytes(pcm[: rate // 2].tobytes())
        reply = ws.receive_json()
    frames = reply["frames"]
    assert reply["n"] == 1
    # the session is kept, to see later what was heard and how fast
    kept = list(trace.recordings(practice.data_dir, "live"))
    assert len(kept) == 1 and kept[0]["path"].exists()
    assert kept[0]["path"].with_suffix(".json").exists()
    assert frames and {"t", "level", "f0", "st", "z"} <= frames[0].keys()


def test_live_websocket_picks_the_voice(practice: Practice) -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    pcm = (np.clip(sound.values[0], -1, 1) * 32767).astype("<i2")
    rate = int(sound.sampling_frequency)
    client = TestClient(create_app(practice))
    replies = []
    first = practice.live_setup(practice.accent.default_voice).reference.to_dict()
    with client.websocket_connect("/api/live") as ws:
        ws.send_json({"rate": rate, "profile": first, "voices": True})  # as the page does
        for i in range(0, pcm.size, rate // 10):
            ws.send_bytes(pcm[i : i + rate // 10].tobytes())
            replies.append(ws.receive_json())
    picked = [r["voice"] for r in replies if "voice" in r]
    assert picked and set(picked) <= set(practice.accent.voices)
    before = [f for r in replies if "voice" not in r for f in r["frames"]]
    assert any(f["z"] for f in before)  # dots while the voice is still being picked


def test_live_setup(practice: Practice) -> None:
    setup = practice.live_setup()
    assert setup.reference.sd[0] > 0
    assert setup.tolerance > 0
    # one set of targets, whichever voice says the examples
    other = practice.live_setup(list(practice.accent.voices)[1])
    assert [t.points for t in other.targets] == [t.points for t in setup.targets]
    assert set(practice.profiles()) == set(practice.accent.panel)


def test_the_panel_has_every_voice_to_hear() -> None:
    accent = load()
    assert len(accent.panel) == 20 and set(accent.voices) <= set(accent.panel)


def test_targets_are_where_the_voices_agree() -> None:
    """The median of the voices, each vowel on its own; a voice that merges two vowels the
    accent keeps apart doesn't count for them."""
    a = {"i": ((-1.0, 2.0),), "ɑ": ((1.0, -1.0),), "ɔ": ((0.5, -1.5),)}
    b = {"i": ((-1.2, 1.8),), "ɑ": ((1.2, -0.8),), "ɔ": ((0.6, -1.4),)}
    merged = {"i": ((-1.4, 1.6),), "ɑ": ((1.0, -1.0),), "ɔ": ((1.1, -1.1),)}
    out = live.consensus([a, b, merged], apart=[["ɑ", "ɔ"]])
    assert out["i"] == ((-1.2, 1.8),)
    assert out["ɑ"] == ((1.1, -0.9),) and out["ɔ"] == ((0.55, -1.45),)
    # every voice merging them: all count
    assert live.consensus([merged], apart=[["ɑ", "ɔ"]])["ɔ"] == ((1.1, -1.1),)


def test_every_vowel_has_words() -> None:
    """Each vowel's target is a median over several words, its example among them."""
    for p in load().phones.values():
        if p.vowel:
            assert len(p.target_words) >= 5 and p.example in p.target_words


@pytest.mark.slow
def test_real_accent_classifier() -> None:
    """The real classifier gives a probability, and hears the ARCTIC speaker (a native
    speaker of English) as American less than as Scottish: the sample's speaker is most
    likely awb, ARCTIC's Scottish voice, which the classifier names with 88%. Skips where
    Hugging Face can't be reached."""
    accent = load()
    assert accent.scorer is not None
    american = score.classifier(accent.scorer.model, accent.scorer.target)
    scottish = score.classifier(accent.scorer.model, "Scottish")
    try:
        x = score.samples(SAMPLE_WAV)
        a, s = american(x), scottish(x)
    except OSError as e:
        pytest.skip(f"accent classifier unavailable: {e}")
    assert 0 <= a < s <= 1 and s > 0.5


def test_live_is_fast_and_steady() -> None:
    """Fed as the page sends it (50 ms at a time), the analysis keeps well ahead of real time,
    and the vowel position moves smoothly from frame to frame within a run of voice."""
    import time

    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    tracker, frames, n = live.Tracker(rate, sample_profile()), [], int(0.05 * rate)
    started = time.perf_counter()
    for i in range(0, x.size, n):
        frames += tracker.feed(x[i : i + n])
    spent = time.perf_counter() - started
    assert spent < 0.5 * sound.duration  # at most half of real time
    voiced = [f for f in frames if f.z is not None]
    steps = [
        float(np.hypot(b.z[0] - a.z[0], b.z[1] - a.z[1]))  # type: ignore[index]
        for a, b in zip(voiced, voiced[1:], strict=False)
        if b.t - a.t < 1.5 * live.STEP
    ]
    assert steps and max(steps) < 1.5  # z-scores per 20 ms frame (a glide moves about 1)


def test_vowel_quality_along_the_pitch_line() -> None:
    """Every pitch frame inside a vowel has its F1, F2 (F1 below F2), none outside; placed
    with a voice profile, as on the vowel chart, to color the pitch line by."""
    analysis = analyze(SAMPLE_WAV, read_textgrid(SAMPLE_TEXTGRID))
    assert len(analysis.vowel) == len(analysis.pitch)
    vowels = [(p.start, p.end) for p in analysis.phones if p.formants is not None]
    for (t, _), v in zip(analysis.pitch, analysis.vowel, strict=True):
        if v is not None:
            assert any(a <= t < b for a, b in vowels) and v[0] < v[1]
    inside = [v for v in analysis.vowel if v is not None]
    assert len(inside) > 0.3 * len(analysis.pitch)
    z = live.vowel_track(analysis, live.Profile.of(analysis))
    placed = np.array([p for p in z if p is not None])
    assert len(z) == len(analysis.pitch) and np.all(np.abs(np.median(placed, axis=0)) < 1.0)


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which(shlex.split(os.environ.get(MFA_ENV, "mfa"))[0]) is None,
    reason=f"Montreal Forced Aligner not installed (`mfa` on PATH, or set {MFA_ENV})",
)
def test_male_and_female_voices_place_vowels_alike(tmp_path: Path) -> None:
    """Two panel voices, female and male, speak the same accent, so once each is placed with
    its own vowel space, each vowel of the calibration words lands nearest the other voice's
    same vowel, for all but at most two of them (the voices say "had" and "hawed" a little
    differently: README). Synthesizes and aligns the reference words: about a minute."""
    practice = Practice(tmp_path, load())
    voices = ["af_heart", "am_michael"]
    ipas = live.calibrated(
        [practice.reference(practice.accent.calibration, voices[0]).analysis], practice.accent
    )
    places = [
        {k: p[0] for k, p in practice.vowel_places(v)[1].items() if k in ipas} for v in voices
    ]
    shared = sorted(set(places[0]) & set(places[1]))
    assert len(shared) >= 10
    a = np.array([places[0][k] for k in shared])
    b = np.array([places[1][k] for k in shared])
    nearest = np.linalg.norm(a[:, None] - b[None], axis=2).argmin(axis=1)
    assert (nearest == np.arange(len(shared))).sum() >= len(shared) - 2


def test_a_short_text_is_placed_in_a_vowel_space() -> None:
    """Two vowels give z-scores of ±0.71 whatever was said; placed with a profile, the same
    vowels sit where the vowel chart puts them."""
    from schwazzle.measure import Phone, Settings

    profile = live.Profile((500.0, 1500.0), (100.0, 500.0), 120.0, 5000.0)
    vowel = Phone(
        "focus", "AH0", 0.0, 0.1, 1.0, 120.0, 70.0,
        formants=(600.0, 2000.0, 2500.0),
        formants_z=(0.71, 0.71, 0.71),
        track=((550.0, 1750.0), (650.0, 2250.0)),
        track_z=((0.7, 0.7), (0.7, 0.7)),
    )  # fmt: skip
    placed = live.place(Analysis(Settings(75.0, 300.0, 5000.0), (vowel,)), profile).phones[0]
    assert placed.formants_z == (1.0, 1.0, 0.71)
    assert placed.track_z == ((0.5, 0.5), (1.5, 1.5))


def test_a_cluster_is_a_circle_as_big_as_its_standard_deviation() -> None:
    c = live.cluster([(0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0)])
    assert c is not None and c.center == pytest.approx((0.0, 0.0))
    assert c.radius == pytest.approx((2 / 3) ** 0.5)  # each variance 2/3 (n - 1 = 3)
    assert live.cluster([(0.0, 0.0), (1.0, 1.0)]) is None


def test_reduced_vowels_are_not_compared_with_stressed_ones() -> None:
    """An unstressed vowel counts only with a symbol of its own (/ə/), not as a reduced /ɪ/."""
    from schwazzle.measure import Phone

    profile = live.Profile((500.0, 1500.0), (100.0, 500.0), 120.0, 5000.0)

    def vowel(label: str, start: float) -> Phone:
        return Phone("w", label, start, start + 0.1, 1.0, 120.0, 70.0, (600.0, 2000.0, 2500.0),
                     (0.0, 0.0, 0.0), 0)  # fmt: skip

    stop = Phone("w", "T", 0.3, 0.4, 0.0, None, 60.0, None, None, 0)
    found = live.tokens(
        [vowel("IH1", 0.0), vowel("IH0", 0.1), vowel("AH0", 0.2), stop], load(), profile
    )
    assert [t.ipa for t in found] == ["ɪ", "ə"]
    assert found[0].points == ((1.0, 1.0),) and (found[0].start, found[0].end) == (0.0, 0.4)


def test_a_distortion_is_the_straight_line_map_between_two_vowel_spaces() -> None:
    first = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    second = [(0.5 * a + 0.2, 0.5 * b - 0.1) for a, b in first]  # halved each way, shifted
    d = live.distortion(first, second)
    assert d is not None and d.area == pytest.approx(0.25)
    assert d.shift == pytest.approx((0.2, -0.1))
    assert live.distortion(first[:2], second[:2]) is None
    assert live.distortion([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)], second[:3]) is None  # one line


def test_scaled_places_a_longer_vocal_tract_where_a_shorter_one_says_the_same_vowel() -> None:
    def vowel(f1: float, f2: float, f3: float) -> Phone:
        return Phone("a", "AA1", 0, 0.1, 1, 100, 60, (f1, f2, f3), None)

    theirs = [vowel(300, 2300, 3000), vowel(700, 1200, 2600)]
    yours = [
        vowel(f1 * 0.9, f2 * 0.9, f3 * 0.9) for f1, f2, f3 in ((300, 2300, 3000), (700, 1200, 2600))
    ]
    profile = live.Profile((500, 1500), (150, 400), 100, 5000)
    assert live.scaled(profile, yours, theirs).z(270, 2070) == pytest.approx(profile.z(300, 2300))
