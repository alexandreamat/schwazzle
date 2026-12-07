"""Live analysis: the tracker on streamed sound, voice profiles and vowel targets."""

import numpy as np
import parselmouth
import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV
from fastapi.testclient import TestClient

from schwazzle import live, score
from schwazzle.accent import load
from schwazzle.align import read_textgrid
from schwazzle.api import Practice
from schwazzle.measure import analyze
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
    assert abs(frames[-1].t - sound.duration) < 0.1  # every stretch analysed, in order
    voiced = [f for f in frames if f.f0 is not None]
    assert len(voiced) > 0.3 * len(frames)
    # pitch in the same range as the full analysis
    assert abs(np.median([f.f0 for f in voiced]) - profile.median_f0) < 0.1 * profile.median_f0
    # vowel positions spread around the speaker's mean, as z-scores should
    zs = np.array([f.z for f in frames if f.z is not None])
    assert len(zs) > 20 and np.all(np.abs(np.median(zs, axis=0)) < 1.0)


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


def frame(t: float, level: float, z: tuple[float, float] | None) -> live.Frame:
    return live.Frame(t, level, 120.0 if z else None, 0.0 if z else None, z)


def test_nucleus_leaves_out_a_quieter_consonant() -> None:
    # an r (quieter, elsewhere on the chart), then a steady vowel at (1, 1), then silence
    r = [frame(0.02 * i, -12.0, (-1.0, -1.0)) for i in range(5)]
    v = [frame(0.1 + 0.02 * i, -1.0, (1.0, 1.0)) for i in range(10)]
    got = live.nucleus([*r, *v, frame(0.3, -40.0, None)])
    assert got is not None and got.start >= 0.1
    assert all(p == (1.0, 1.0) for p in got.points)


def test_the_tracker_reports_vowels() -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    tracker, vowels = live.Tracker(rate, sample_profile()), []
    for i in range(0, x.size, int(0.05 * rate)):
        tracker.feed(x[i : i + int(0.05 * rate)])
        vowels += tracker.vowels()
    assert len(vowels) >= 3
    assert all(v.end > v.start and len(v.points) >= 3 for v in vowels)


def test_by_word_judges_the_vowel_the_recogniser_places() -> None:
    # "dress": d, r (its own place on the chart), the vowel at (1, 1), s
    frames = [
        frame(0.1 + 0.02 * i, -12.0, (-1.0, -1.0))
        if i < 4
        else frame(0.1 + 0.02 * i, -1.0, (1.0, 1.0))
        for i in range(12)
    ]
    heard = [("d", 0.05, 0.1), ("ɹ", 0.1, 0.18), ("ɛ", 0.18, 0.32), ("s", 0.32, 0.4)]
    expected = live.Expected(frozenset({"ɛ"}), 0, frozenset({"ɛ", "ɪ", "i"}))
    v = live.by_word(frames, heard, expected)
    assert v.by == "word" and v.vowel == "ɛ" and v.expected
    assert v.points and all(p == (1.0, 1.0) for p in v.points)
    # another vowel in its place: judged all the same, and said not to be the one expected
    wrong = live.by_word(frames, [("d", 0.05, 0.1), ("ɪ", 0.18, 0.32)], expected)
    assert wrong.vowel == "ɪ" and not wrong.expected and wrong.points
    # no vowel heard
    assert not live.by_word(frames, [("s", 0.1, 0.3)], expected).points


def test_tracker_in_words_mode() -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    heard_in: list[float] = []

    def listen(y: np.ndarray, r: float) -> list[tuple[str, float, float]]:
        heard_in.append(y.size / r)
        return [("ɪ", 0.0, y.size / r)]  # a stand-in recogniser: one long vowel

    tracker = live.Tracker(rate, sample_profile(), listen)
    tracker.expect(live.Expected(frozenset({"ɪ"}), 0, frozenset({"ɪ"})))
    vowels = []
    for i in range(0, x.size, int(0.05 * rate)):
        tracker.feed(x[i : i + int(0.05 * rate)])
        vowels += tracker.vowels()
    assert vowels and heard_in and all(0.1 < d <= 2.0 for d in heard_in)
    assert all(v.by == "word" and v.heard == ("ɪ",) and v.expected and v.points for v in vowels)


def test_live_websocket_takes_an_expected_vowel(practice: Practice) -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    pcm = (np.clip(sound.values[0], -1, 1) * 32767).astype("<i2")
    rate = int(sound.sampling_frequency)
    client = TestClient(create_app(practice))
    with client.websocket_connect("/api/live") as ws:
        ws.send_json({"rate": rate, "profile": None, "expect": "ɪ"})
        ws.send_text('{"expect": null}')
        ws.send_bytes(pcm[: rate // 2].tobytes())
        assert ws.receive_json()["frames"]
    assert practice.live_setup().words  # the stand-in recogniser is there


def test_vowel_path_marks_the_aligned_vowels() -> None:
    sound = parselmouth.Sound(str(SAMPLE_WAV))
    x, rate = sound.values[0], sound.sampling_frequency
    accent = load()
    vowels = [
        (accent.phone(p.label).ipa, "", p.start, p.end)
        for p in read_textgrid(SAMPLE_TEXTGRID).phones
        if accent.phone(p.label).vowel
    ]
    path = live.vowel_path(x, rate, sample_profile(), vowels)
    assert len(path.frames) > 20 and len(path.vowels) >= len(vowels) // 2
    times = [t for t, _, _ in path.frames]
    assert times == sorted(times)
    for v in path.vowels:
        assert v.points and all(abs(a) <= live.MAX_Z and abs(b) <= live.MAX_Z for a, b in v.points)


def test_path_endpoints(practice: Practice) -> None:
    client = TestClient(create_app(practice))
    ref = client.get("/api/path", params={"text": SAMPLE_TEXT})
    assert ref.status_code == 200, ref.text
    assert ref.json()["frames"] and ref.json()["vowels"]
    with SAMPLE_WAV.open("rb") as f:
        r = client.post("/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("a.wav", f)})
    you = client.post(
        f"/api/attempts/{r.json()['id']}/path", json={"profile": sample_profile().to_dict()}
    )
    assert you.status_code == 200, you.text
    assert you.json()["vowels"]
    bad = client.post(f"/api/attempts/{r.json()['id']}/path", json={"profile": {"mean": [1]}})
    assert bad.status_code == 400


def test_profile_round_trip_and_check() -> None:
    p = live.Profile((500.0, 1500.0), (150.0, 400.0), 120.0, 5000.0)
    assert live.Profile.from_dict(p.to_dict()) == p
    with pytest.raises(ValueError):
        live.Profile.from_dict(p.to_dict() | {"median_f0": 5})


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
        frames = ws.receive_json()["frames"]
    assert frames and {"t", "level", "f0", "st", "z"} <= frames[0].keys()


def test_live_setup(practice: Practice) -> None:
    setup = practice.live_setup()
    assert setup.calibration and setup.reference.sd[0] > 0
    assert setup.tolerance > 0


def test_calibrate_shows_your_vowels(practice: Practice) -> None:
    client = TestClient(create_app(practice))
    with SAMPLE_WAV.open("rb") as f:
        r = client.post("/api/live/calibrate", files={"audio": ("rec.wav", f, "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    live.Profile.from_dict(body["profile"])
    ipas = [v["ipa"] for v in body["vowels"]]
    assert ipas and len(ipas) == len(set(ipas))  # each vowel once
    assert all(len(v["points"]) >= 1 for v in body["vowels"])
    assert client.get(body["audio_url"]).status_code == 200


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
