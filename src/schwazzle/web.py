"""Web app: a thin layer over `schwazzle.api.Practice` plus one static page.

Run with `uv run schwazzle` and open http://localhost:8000. Settings by environment:
SCHWAZZLE_DATA (data folder, default ./data), SCHWAZZLE_ACCENT (default en-US),
HOST and PORT.
"""

import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import parselmouth
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from schwazzle import accent, live, recognize, score
from schwazzle.align import AlignerMissing, AlignmentError
from schwazzle.api import HabitsSession, Practice, UnknownAttempt, UnknownSession
from schwazzle.audio import AudioError

MAX_UPLOAD = 20 * 1024 * 1024  # bytes; minutes of compressed audio

log = logging.getLogger("schwazzle")

# What the user can fix (400, message shown as it is) versus what broke on our side (500: a
# plain message for the user, the details in the server log).
_USER_ERRORS = (ValueError, AudioError)
_SERVER_ERRORS = (AlignmentError, parselmouth.PraatError, OSError)
SERVER_PROBLEM = (
    "Something went wrong on our side while analysing. Please try again in a moment; if it "
    "keeps happening, the details are in the server log."
)
SETUP_PROBLEM = (
    "The pronunciation analysis isn't set up on this server (the aligner is missing). "
    "See the README."
)


class ReferenceRequest(BaseModel):
    text: str
    voice: str | None = None


class HabitsRequest(BaseModel):
    voice: str | None = None
    mergers: list[str] = []


class CorrectedRequest(BaseModel):
    fixes: list[str] = []


class PathRequest(BaseModel):
    profile: dict[str, Any]  # your voice profile, from calibration


class SpectrumRequest(BaseModel):
    who: str
    start: float
    end: float


def create_app(practice: Practice) -> FastAPI:
    app = FastAPI(title="schwazzle")
    static = resources.files("schwazzle") / "static"

    def media_url(relative: str) -> str:
        return f"/media/{relative}"

    def with_urls(data: dict[str, Any], *keys: str) -> dict[str, Any]:
        for k in keys:
            data[k]["audio_url"] = media_url(data[k]["audio"])
        return data

    app.mount("/static", StaticFiles(packages=[("schwazzle", "static")]), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        # Read on each request, so edits show on reload; the scripts' URLs carry a version
        # (their newest change), so a browser never runs an old script with a new page.
        version = max(int(Path(str(f)).stat().st_mtime) for f in static.iterdir() if f.is_file())
        return (static / "index.html").read_text(encoding="utf-8").replace("__V__", str(version))

    @app.get("/api/accent")
    def get_accent() -> dict[str, Any]:
        return practice.accent.to_dict()

    @app.post("/api/reference")
    def reference(req: ReferenceRequest) -> dict[str, Any]:
        rec = _guard(lambda: practice.reference(req.text, req.voice))
        return with_urls({"reference": rec.to_dict()}, "reference")

    @app.post("/api/attempt")
    def attempt(
        audio: Annotated[UploadFile, File()],
        text: Annotated[str, Form()],
        voice: Annotated[str | None, Form()] = None,
        mergers: Annotated[str, Form()] = "",  # merger ids, comma-separated
    ) -> dict[str, Any]:
        suffix = Path(audio.filename or "").suffix.lower() or ".webm"
        merged = [m.strip() for m in mergers.split(",") if m.strip()]
        with tempfile.TemporaryDirectory() as tmp:
            upload = Path(tmp, f"upload{suffix[:6]}")
            upload.write_bytes(_read_upload(audio))
            result = _guard(lambda: practice.attempt(text, upload, voice, merged))
        return with_urls(result.to_dict(), "reference", "you")

    @app.post("/api/attempts/{attempt_id}/corrected")
    def corrected(attempt_id: str, req: CorrectedRequest) -> dict[str, Any]:
        try:
            relative = _guard(lambda: practice.corrected(attempt_id, req.fixes))
        except UnknownAttempt:
            raise HTTPException(404, "That attempt isn't stored any more. Record again.") from None
        return {"audio_url": media_url(relative)}

    @app.post("/api/attempts/{attempt_id}/spectrum")
    def spectrum(attempt_id: str, req: SpectrumRequest) -> dict[str, Any]:
        try:
            s = _guard(lambda: practice.spectrum(attempt_id, req.who, req.start, req.end))
        except UnknownAttempt:
            raise HTTPException(404, "That attempt isn't stored any more. Record again.") from None
        return s.to_dict()

    @app.get("/api/path")
    def reference_path(text: str, voice: str | None = None) -> dict[str, Any]:
        """The reference's path through the vowel chart saying `text`."""
        return _guard(lambda: practice.reference_path(text, voice)).to_dict()

    @app.post("/api/attempts/{attempt_id}/path")
    def attempt_path(attempt_id: str, req: PathRequest) -> dict[str, Any]:
        """Your path through the vowel chart in an attempt, in your vowel space."""
        try:
            profile = live.Profile.from_dict(req.profile)
            return _guard(lambda: practice.attempt_path(attempt_id, profile)).to_dict()
        except UnknownAttempt:
            raise HTTPException(404, "That attempt isn't stored any more. Record again.") from None
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/attempts/{attempt_id}/score")
    def accent_score(attempt_id: str) -> dict[str, Any]:
        try:
            return _guard(lambda: practice.accent_score(attempt_id)).to_dict()
        except UnknownAttempt:
            raise HTTPException(404, "That attempt isn't stored any more. Record again.") from None

    def session_dict(s: HabitsSession) -> dict[str, Any]:
        data = s.to_dict()
        for line in data["lines"]:
            for k in ("you_audio", "ref_audio"):
                line[k + "_url"] = media_url(line[k]) if line[k] else None
        return data

    gone = "That session isn't stored any more. Start a new one."

    @app.post("/api/habits")
    def habits_start(req: HabitsRequest) -> dict[str, Any]:
        return session_dict(_guard(lambda: practice.habits_start(req.voice, req.mergers)))

    @app.get("/api/habits/{session_id}")
    def habits_status(session_id: str) -> dict[str, Any]:
        try:
            return session_dict(_guard(lambda: practice.habits_status(session_id)))
        except UnknownSession:
            raise HTTPException(404, gone) from None

    @app.post("/api/habits/{session_id}/diagnosis")
    def habits_diagnosis(session_id: str) -> dict[str, Any]:
        try:
            data = _guard(lambda: practice.habits_diagnosis(session_id)).to_dict()
        except UnknownSession:
            raise HTTPException(404, gone) from None
        for e in data["effects"]:
            for k in ("plain", "fixed"):
                e[k + "_url"] = media_url(e[k]) if e[k] else None
        return data

    @app.post("/api/habits/{session_id}/lines/{index}")
    def habits_line(
        session_id: str, index: int, audio: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        suffix = Path(audio.filename or "").suffix.lower() or ".webm"
        with tempfile.TemporaryDirectory() as tmp:
            upload = Path(tmp, f"upload{suffix[:6]}")
            upload.write_bytes(_read_upload(audio))
            try:
                s = _guard(lambda: practice.habits_line(session_id, index, upload))
            except UnknownSession:
                raise HTTPException(404, gone) from None
        return session_dict(s)

    @app.get("/api/history")
    def history() -> list[dict[str, Any]]:
        return practice.history()

    @app.get("/api/live/setup")
    def live_setup(voice: str | None = None) -> dict[str, Any]:
        setup = _guard(lambda: practice.live_setup(voice))
        data = setup.to_dict()
        data["audio_url"] = media_url(data.pop("audio"))
        return data

    @app.post("/api/live/calibrate")
    def calibrate(
        audio: Annotated[UploadFile, File()], voice: Annotated[str | None, Form()] = None
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmp:
            upload = Path(
                tmp, f"upload{(Path(audio.filename or '').suffix.lower() or '.webm')[:6]}"
            )
            upload.write_bytes(_read_upload(audio))
            data = _guard(lambda: practice.calibrate(upload, voice)).to_dict()
        data["audio_url"] = media_url(data.pop("audio"))
        return data

    @app.websocket("/api/live")
    async def live_stream(ws: WebSocket) -> None:
        """First message: JSON {"rate": Hz, "profile": {...} or null, and for Words mode
        "voice" and "expect": the target vowel's symbol}. Then binary messages of 16-bit
        little-endian mono samples; each is answered with {"frames": [...], "vowels": [...]}:
        the frames it completes, and the vowels of the stretches of voice that ended in it.
        A text message {"expect": symbol or null} switches the vowel expected (null: judge
        by sound)."""
        await ws.accept()
        try:
            hello = await ws.receive_json()
            profile = live.Profile.from_dict(hello["profile"]) if hello.get("profile") else None
            tracker = live.Tracker(float(hello["rate"]), profile, practice.listen)
            voice = hello.get("voice")

            def expect(ipa: Any) -> None:
                if not ipa:
                    return tracker.expect(None)
                setup = practice.live_setup(voice)
                tracker.expect(setup.expected.get(str(ipa)) if setup.words else None)

            await run_in_threadpool(expect, hello.get("expect"))
        except (ValueError, KeyError, TypeError) as e:
            await ws.close(code=1003, reason=str(e)[:120])
            return
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("text"):
                    try:
                        await run_in_threadpool(expect, json.loads(message["text"]).get("expect"))
                    except (ValueError, AttributeError):
                        pass
                    continue
                data = message.get("bytes") or b""
                x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
                frames = await run_in_threadpool(tracker.feed, x)
                if frames:
                    vowels = [v.to_dict() for v in tracker.vowels()]
                    await ws.send_json({"frames": [f.to_dict() for f in frames], "vowels": vowels})
        except WebSocketDisconnect:
            pass

    @app.get("/media/{relative:path}")
    def media(relative: str) -> FileResponse:
        try:
            return FileResponse(practice.file(relative))
        except FileNotFoundError:
            raise HTTPException(404, "not found") from None

    return app


def _read_upload(audio: UploadFile) -> bytes:
    data = audio.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "recording too large")
    return data


def _guard[T](work: Callable[[], T]) -> T:
    try:
        return work()
    except _USER_ERRORS as e:
        raise HTTPException(400, str(e)) from e
    except AlignerMissing as e:
        log.error("%s", e)
        raise HTTPException(503, SETUP_PROBLEM) from e
    except _SERVER_ERRORS as e:
        log.exception("analysis failed")
        raise HTTPException(500, SERVER_PROBLEM) from e


def default_app() -> FastAPI:
    data = Path(os.environ.get("SCHWAZZLE_DATA", "data"))
    chosen = accent.load(os.environ.get("SCHWAZZLE_ACCENT", accent.DEFAULT))
    # load the models now, not on the first attempt
    if chosen.recognizer:
        threading.Thread(
            target=recognize.warm_up, args=(chosen.recognizer.model,), daemon=True
        ).start()
    if chosen.scorer:
        threading.Thread(
            target=score.warm_up, args=(chosen.scorer.model, chosen.scorer.target), daemon=True
        ).start()
    return create_app(Practice(data, chosen))


def main() -> None:
    import uvicorn

    host, port = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8000"))
    uvicorn.run(default_app(), host=host, port=port)
