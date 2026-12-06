"""The web app and the practice service, with stand-ins for the voice and the aligner:
the "reference" is the ARCTIC sample and alignment reads its saved TextGrid."""

import shutil
from pathlib import Path

import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV
from fastapi.testclient import TestClient

from schwazzle.accent import Accent, load
from schwazzle.align import Alignment, read_textgrid
from schwazzle.api import Practice
from schwazzle.web import create_app


class Fakes:
    def __init__(self) -> None:
        self.synthesized = 0

    def synthesize(self, text: str, dst: Path, voice: str, lang: str) -> None:
        self.synthesized += 1
        shutil.copyfile(SAMPLE_WAV, dst)

    def align(self, wav: Path, text: str, save_to: Path, accent: Accent) -> Alignment:
        shutil.copyfile(SAMPLE_TEXTGRID, save_to)
        return read_textgrid(save_to)


@pytest.fixture
def fakes() -> Fakes:
    return Fakes()


@pytest.fixture
def practice(tmp_path: Path, fakes: Fakes) -> Practice:
    return Practice(tmp_path, load(), synthesize=fakes.synthesize, align=fakes.align)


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


def test_file_stays_inside_data_folder(practice: Practice) -> None:
    with pytest.raises(FileNotFoundError):
        practice.file("../../etc/passwd")


def test_page_and_accent(client: TestClient) -> None:
    assert "schwazzle" in client.get("/").text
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
    assert r.status_code == 400 and message in r.json()["detail"]


def test_unreadable_recording(client: TestClient) -> None:
    files = {"audio": ("rec.webm", b"not audio", "audio/webm")}
    r = client.post("/api/attempt", data={"text": SAMPLE_TEXT}, files=files)
    assert r.status_code == 400 and "could not read" in r.json()["detail"]


def test_media_outside_data_is_404(client: TestClient) -> None:
    assert client.get("/media/../pyproject.toml").status_code == 404
