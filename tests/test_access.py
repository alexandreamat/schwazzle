"""Private access: a key link per person, then a cookie; nothing without it."""

import pytest
from conftest import SAMPLE_TEXT, SAMPLE_WAV
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from schwazzle import access, trace
from schwazzle.api import Practice
from schwazzle.web import create_app


def test_open_without_an_access_file(practice: Practice) -> None:
    assert TestClient(create_app(practice)).get("/api/accent").status_code == 200


def test_only_a_key_gets_in(practice: Practice) -> None:
    key = access.add(practice.data_dir, "a@example.com")
    assert key not in (practice.data_dir / "access.json").read_text()  # kept hashed
    client = TestClient(create_app(practice))
    assert client.get("/").status_code == 403
    assert client.get("/api/accent").status_code == 403
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/live") as ws:
        ws.receive_json()
    assert client.get("/access/wrong", follow_redirects=False).status_code == 403
    r = client.get(f"/access/{key}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert "Max-Age=34560000" in r.headers["set-cookie"]
    assert client.get("/api/accent").status_code == 200  # the cookie is kept
    # what they record says it was them
    with SAMPLE_WAV.open("rb") as f:
        files = {"audio": ("rec.wav", f, "audio/wav")}
        client.post("/api/attempt", files=files, data={"text": SAMPLE_TEXT})
    assert next(trace.recordings(practice.data_dir, "attempt"))["who"] == "a@example.com"
