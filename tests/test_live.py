"""Live practice: the tracker on streamed sound, one-word tries, voice profiles and vowel
targets."""

from typing import Any

import numpy as np
import parselmouth
import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV
from fastapi.testclient import TestClient

from schwazzle import api, live, score, trace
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


def test_profile_round_trip_and_check() -> None:
    p = live.Profile((500.0, 1500.0), (150.0, 400.0), 120.0, 5000.0)
    assert live.Profile.from_dict(p.to_dict()) == p
    with pytest.raises(ValueError):
        live.Profile.from_dict(p.to_dict() | {"median_f0": 5})


def test_a_word_try_measures_its_vowel(practice: Practice, monkeypatch: pytest.MonkeyPatch) -> None:
    """By word: the aligner finds the word, its vowel is measured as a target is."""
    profile = sample_profile()
    it = live.Target("ɪ", "it", False, ((0.0, 0.0),), 0.0, 0.0)
    setup = api.LiveSetup("", profile, (it,), "", live.ON_TARGET)
    monkeypatch.setattr(practice, "live_setup", lambda voice=None: setup)
    alignment = read_textgrid(SAMPLE_TEXTGRID)
    analysis = analyze(SAMPLE_WAV, alignment)
    # the first /ɪ/ of the alignment (the stand-in aligner gives the whole sample's)
    want = next(p for p in analysis.phones if load().phone(p.phone).ipa == "ɪ" and p.formants)
    upload = practice.data_dir / "try.wav"
    parselmouth.Sound(str(SAMPLE_WAV)).extract_part(0, want.end + 0.3).save(str(upload), "WAV")
    points = practice.word_vowel(upload, "ɪ", profile)
    assert len(points) == 1
    assert np.allclose(points, live.points(want, load(), profile), atol=0.3)
    with pytest.raises(ValueError):
        practice.word_vowel(upload, "nonsense", profile)


def test_live_word_endpoint(practice: Practice) -> None:
    client = TestClient(create_app(practice))
    with SAMPLE_WAV.open("rb") as f:
        r = client.post(
            "/api/live/word",
            files={"audio": ("try.wav", f, "audio/wav")},
            data={"ipa": "ɪ", "profile": "{}"},
        )
    assert r.status_code == 400  # no profile: calibrate first


def test_every_recording_is_kept(practice: Practice) -> None:
    """Each recording sent is kept as it came, with what it was for and what came of it."""
    client = TestClient(create_app(practice))

    def send(voice: str) -> Any:
        with SAMPLE_WAV.open("rb") as f:
            files = {"audio": ("rec.wav", f, "audio/wav")}
            return client.post(
                "/api/attempt", files=files, data={"text": SAMPLE_TEXT, "voice": voice}
            )

    r = send("af_heart")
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
