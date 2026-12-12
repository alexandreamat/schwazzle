"""The web app and the practice service, with stand-ins for the voice and the aligner:
the "reference" is the ARCTIC sample and alignment reads its saved TextGrid."""

import base64
from pathlib import Path

import numpy as np
import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV, Fakes
from fastapi.testclient import TestClient

from schwazzle.accent import Accent, load
from schwazzle.align import Alignment, AlignmentError, read_textgrid
from schwazzle.api import AttemptError, Practice
from schwazzle.recognize import Recognition
from schwazzle.web import create_app


@pytest.fixture
def client(practice: Practice) -> TestClient:
    return TestClient(create_app(practice))


def test_reference_is_cached(practice: Practice, fakes: Fakes) -> None:
    a = practice.reference(SAMPLE_TEXT)
    b = practice.reference("  " + SAMPLE_TEXT.replace(" ", "  "))  # same after tidying
    assert a.audio == b.audio and fakes.synthesized == 1
    practice.reference(SAMPLE_TEXT, voice="am_michael")
    assert fakes.synthesized == 2


def test_attempt_is_stored(practice: Practice, tmp_path: Path) -> None:
    result = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    folder = tmp_path / "attempts"
    assert len(list(folder.glob("*/*/result.json"))) == 1
    assert not result.comparison.top()  # the sample against itself


def test_attempt_is_reanalyzed(practice: Practice, fakes: Fakes) -> None:
    """A saved attempt, judged again by the current code, comes out the same and keeps its
    id, without aligning it again."""
    first = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    practice._align = None  # type: ignore[assignment]  # must not be called again
    again = practice.reanalyze(first.id)
    assert again.id == first.id and again.to_dict() == first.to_dict()


def test_substitution_is_found(practice: Practice, fakes: Fakes, tmp_path: Path) -> None:
    phones = read_textgrid(SAMPLE_TEXTGRID).phones
    i = next(k for k, p in enumerate(phones) if p.label == "S")
    fakes.mishear = {i: "θ"}
    result = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    flagged = [p for p in result.comparison.pairs if "substituted" in p.codes]
    assert len(flagged) == 1 and flagged[0].heard == "θ" and flagged[0].checked
    assert flagged[0].notes[0] == "recognized as [θ] instead of /s/"
    assert list(tmp_path.glob("refs/*/ref.heard.npz"))  # the reference's is cached


def test_recognizer_failure_is_not_fatal(practice: Practice, fakes: Fakes) -> None:
    def broken(wav: Path, accent: Accent) -> Recognition:
        raise OSError("no model")

    practice._recognize = broken
    result = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    assert all(p.heard is None for p in result.comparison.pairs)


def test_file_stays_inside_data_folder(practice: Practice) -> None:
    with pytest.raises(FileNotFoundError):
        practice.file("../../etc/passwd")


def test_page_and_accent(client: TestClient) -> None:
    page = client.get("/").text
    assert "Schwazzle" in page and "__V__" not in page
    script = page.split('<script src="')[1].split('"')[0]
    assert "startLive" in client.get(script).text
    accent = client.get("/api/accent").json()
    assert accent["voices"] and accent["groups"][0]["items"][0]["text"]


def test_reference_endpoint_serves_audio(client: TestClient) -> None:
    r = client.post("/api/reference", json={"text": SAMPLE_TEXT}).json()["reference"]
    audio = client.get(r["audio_url"])
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"


def test_attempt_endpoint(client: TestClient) -> None:
    with SAMPLE_WAV.open("rb") as f:
        r = client.post(
            "/api/attempt",
            data={"text": SAMPLE_TEXT},
            files={"audio": ("rec.wav", f, "audio/wav")},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["comparison"]["pairs"]) == 38
    assert client.get(body["you"]["audio_url"]).status_code == 200


@pytest.mark.parametrize(
    ("payload", "message"),
    [({"text": " "}, "empty"), ({"text": "hi", "voice": "nobody"}, "unknown voice")],
)
def test_bad_requests(client: TestClient, payload: dict[str, str], message: str) -> None:
    r = client.post("/api/reference", json=payload)
    assert r.status_code == 400 and r.json()["detail"]["code"] == "BAD-REQUEST"
    assert message in r.json()["detail"]["message"]


def test_malformed_request_is_a_page_bug(client: TestClient) -> None:
    r = client.post("/api/reference", json={})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "BAD-REQUEST"


def test_unreadable_recording(client: TestClient) -> None:
    files = {"audio": ("rec.webm", b"not audio", "audio/webm")}
    r = client.post("/api/attempt", data={"text": SAMPLE_TEXT}, files=files)
    detail = r.json()["detail"]
    assert r.status_code == 422 and detail["code"] == "UNREADABLE-AUDIO"
    assert "couldn't read" in detail["message"]


def test_media_outside_data_is_404(client: TestClient) -> None:
    assert client.get("/media/../pyproject.toml").status_code == 404


def test_too_little_speech_is_explained(practice: Practice, tmp_path: Path) -> None:
    from scipy.io import wavfile

    rng = np.random.default_rng(0)
    rate = 16_000
    quiet = rng.normal(0, 30, rate * 3)  # room noise
    _, speech = wavfile.read(SAMPLE_WAV)
    quiet[rate : rate + rate // 3] += speech[rate : rate + rate // 3]  # 1/3 s of a word
    wav = tmp_path / "short.wav"
    wavfile.write(wav, rate, quiet.astype(np.int16))
    with pytest.raises(AttemptError, match="too little for 7 words"):
        practice.attempt("kit, ship, sick, bridge, milk, myth, busy", wav)
    wavfile.write(wav, rate, rng.normal(0, 30, rate * 3).astype(np.int16))
    with pytest.raises(AttemptError, match="couldn't hear any speech"):
        practice.attempt("kit", wav)
    wavfile.write(wav, rate, np.zeros(0, np.int16))  # an empty recording (a phone sent one)
    with pytest.raises(AttemptError, match="couldn't hear any speech"):
        practice.attempt("kit", wav)


def test_noisy_or_clipped_take_is_explained(practice: Practice, tmp_path: Path) -> None:
    """A voice barely above the background, or too loud for the microphone, is refused
    with what to do about it, not judged."""
    from scipy.io import wavfile

    rate, x = wavfile.read(SAMPLE_WAV)
    x = x.astype(float)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, x.size)
    noise *= np.sqrt(np.mean(x**2) / np.mean(noise**2)) * 10 ** (-5 / 20)  # 5 dB below
    wav = tmp_path / "take.wav"
    wavfile.write(wav, rate, (x + noise).astype(np.int16))
    with pytest.raises(AttemptError, match="background noise"):
        practice.attempt(SAMPLE_TEXT, wav)
    loud = np.clip(x * 4, -32768, 32767)  # four times too loud: flat tops
    wavfile.write(wav, rate, loud.astype(np.int16))
    with pytest.raises(AttemptError, match="too loud"):
        practice.attempt(SAMPLE_TEXT, wav)


def test_more_than_the_text_is_refused(practice: Practice) -> None:
    with pytest.raises(AttemptError, match="Say just: “and”"):
        practice.attempt("and", SAMPLE_WAV)  # a whole sentence for one word


def test_aligner_failure_is_explained(tmp_path: Path, fakes: Fakes) -> None:
    def fail(wav: Path, text: str, save_to: Path, accent: Accent) -> Alignment:
        if "attempts" in str(save_to):
            raise AlignmentError("MFA failed:\nkalpy.exceptions.AlignerError: beam size")
        return fakes.align(wav, text, save_to, accent)

    practice = Practice(tmp_path, load(), synthesize=fakes.synthesize, align=fail)
    client = TestClient(create_app(practice))
    with SAMPLE_WAV.open("rb") as f:
        r = client.post("/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("r.wav", f)})
    detail = r.json()["detail"]
    assert r.status_code == 422 and detail["code"] == "NO-MATCH"
    assert "couldn't match" in detail["message"] and "beam" not in detail["message"]


def test_server_errors_hide_details(tmp_path: Path, fakes: Fakes) -> None:
    def broken(text: str, dst: Path, voice: str, lang: str) -> None:
        raise OSError("/secret/path: disk full")

    practice = Practice(tmp_path, load(), synthesize=broken, align=fakes.align)
    client = TestClient(create_app(practice))
    r = client.post("/api/reference", json={"text": "hello"})
    assert r.status_code == 500 and "secret" not in r.json()["detail"]["message"]


def test_result_has_what_the_page_draws(client: TestClient) -> None:
    with SAMPLE_WAV.open("rb") as f:
        body = client.post(
            "/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("r.wav", f)}
        ).json()
    analysis = body["you"]["analysis"]
    assert analysis["pitch"] and analysis["median_f0"]
    pair = body["comparison"]["pairs"][0]
    assert pair["ref_time"] and pair["you_time"] and pair["parts"] == []
    assert any(p["ref_z"] for p in body["comparison"]["pairs"])


def test_corrected_endpoint(client: TestClient) -> None:
    with SAMPLE_WAV.open("rb") as f:
        attempt = client.post(
            "/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("r.wav", f)}
        ).json()
    url = f"/api/attempts/{attempt['id']}/corrected"
    r = client.post(url, json={"fixes": ["intonation", "duration", "vowels"]})
    assert r.status_code == 200, r.text
    audio = client.get(r.json()["audio_url"])
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert client.post(url, json={"fixes": ["voicing"]}).status_code == 400
    missing = client.post("/api/attempts/20000101-000000-abcdef/corrected", json={"fixes": []})
    assert missing.status_code == 404
    assert client.post("/api/attempts/..%2F..%2Fx/corrected", json={}).status_code == 404


def test_spectrum_endpoint(client: TestClient) -> None:
    with SAMPLE_WAV.open("rb") as f:
        attempt = client.post(
            "/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("r.wav", f)}
        ).json()
    vowel = next(p for p in attempt["you"]["analysis"]["phones"] if p["f1_hz"])
    url = f"/api/attempts/{attempt['id']}/spectrum"
    r = client.post(url, json={"who": "you", "start": vowel["start"], "end": vowel["end"]})
    assert r.status_code == 200, r.text
    s = r.json()
    assert len(s["freqs"]) == len(s["spectrum_db"]) == len(s["envelope_db"]) > 100
    assert abs(s["peaks"][0] - vowel["f1_hz"]) < 100  # the envelope's first peak is F1
    assert client.post(url, json={"who": "x", "start": 0, "end": 1}).status_code == 400


def test_spectrograms_endpoint(client: TestClient) -> None:
    """The narrowband spectrogram's darkest low row in a vowel is near the measured pitch:
    the pitch track lies on the lowest harmonic."""
    with SAMPLE_WAV.open("rb") as f:
        attempt = client.post(
            "/api/attempt", data={"text": SAMPLE_TEXT}, files={"audio": ("r.wav", f)}
        ).json()
    url = f"/api/attempts/{attempt['id']}/spectrograms/you"
    r = client.get(url)
    assert r.status_code == 200, r.text
    narrow = r.json()["narrow"]
    levels = np.frombuffer(base64.b64decode(narrow["levels"]), np.uint8)
    image = levels.reshape(narrow["rows"], narrow["columns"])
    vowel = next(p for p in attempt["you"]["analysis"]["phones"] if p["f1_hz"] and p["f0_hz"])
    column = round(((vowel["start"] + vowel["end"]) / 2 - narrow["start"]) / narrow["step"])
    hz_per_row = narrow["top"] / narrow["rows"]
    low = image[: round(1.5 * vowel["f0_hz"] / hz_per_row), column]  # below the 2nd harmonic
    assert abs((int(np.argmax(low)) + 0.5) * hz_per_row - vowel["f0_hz"]) < 3 * hz_per_row
    assert client.get(f"/api/attempts/{attempt['id']}/spectrograms/x").status_code == 400


def test_accent_score(client: TestClient, practice: Practice, fakes: Fakes) -> None:
    attempt = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    s = client.post(f"/api/attempts/{attempt.id}/score").json()
    assert 0 <= s["you"] <= 1 and s["reference"] == pytest.approx(s["you"], abs=1e-3)
    assert s["score"] == 100  # the same recording as the reference
    assert len(s["accents"]) == 3 and dict(s["accents"])["American"] == s["you"]
    words = read_textgrid(SAMPLE_TEXTGRID).words
    assert [w["word"] for w in s["words"]] == [w.label for w in words]
    scored = fakes.scored
    assert client.post(f"/api/attempts/{attempt.id}/score").json() == s  # cached
    assert fakes.scored == scored


def test_quick_accent_score(client: TestClient, practice: Practice, fakes: Fakes) -> None:
    """Quick: the score and the accents heard, without what moves it (one classifier run)."""
    attempt = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    before = fakes.scored
    s = client.post(f"/api/attempts/{attempt.id}/score?quick=true").json()
    assert s["score"] == 100 and s["words"] == []
    assert len(s["accents"]) == 3
    assert fakes.scored - before <= 3  # you, the reference (once), the accents heard in you
    full = client.post(f"/api/attempts/{attempt.id}/score").json()
    assert full["words"]  # the full score is still made when asked


def test_an_attempt_shows_the_accents_habits(client: TestClient) -> None:
    """Every take is checked for the Accentometer's habits, not only its sessions."""
    with SAMPLE_WAV.open("rb") as f:
        r = client.post(
            "/api/attempt", files={"audio": ("a.wav", f, "audio/wav")}, data={"text": SAMPLE_TEXT}
        )
    found = r.json()["habits"]
    assert found and {"habit", "name", "about", "hit", "you_time"} <= found[0].keys()


def test_native_check(client: TestClient) -> None:
    """Another native voice is judged like a take, with scores overall and per part; asked
    again, it's the same attempt."""
    r = client.post("/api/native", json={"text": SAMPLE_TEXT})
    assert r.status_code == 200, r.text
    n = r.json()
    assert n["voice"] != load().default_voice
    assert set(n["scores"]["parts"]) == {p.id for p in load().parts}
    assert n["scores"]["overall"] is None or 0 <= n["scores"]["overall"] <= 100
    assert client.post("/api/native", json={"text": SAMPLE_TEXT}).json()["id"] == n["id"]


def test_connected_speech(practice: Practice, fakes: Fakes) -> None:
    """The native drops the t of "want" before "to" ("wanna"): saying it is a hit for the
    connected-speech habit; dropping it too is not."""
    phones = read_textgrid(SAMPLE_TEXTGRID).phones
    i = next(k for k, p in enumerate(phones) if p.label == "T" and k + 1 < len(phones))
    fakes.ref_mishear = {i: ""}
    said = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    [o] = [o for o in said.observations if o.habit == "connected-forms"]
    assert o.hit and o.detail == "native [nothing], you [t]"
    fakes.mishear = {i: ""}
    dropped = practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    assert not [o for o in dropped.observations if o.habit == "connected-forms" and o.hit]
