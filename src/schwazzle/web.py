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
import time
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import parselmouth
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.base import RequestResponseEndpoint

from schwazzle import (
    accent,
    access,
    align,
    benchview,
    distance,
    live,
    recognize,
    score,
    stress,
    trace,
)
from schwazzle.align import AlignerMissing, AlignmentError
from schwazzle.api import HabitsSession, Practice, UnknownAttempt, UnknownSession
from schwazzle.problem import Problem

MAX_UPLOAD = 20 * 1024 * 1024  # bytes; minutes of compressed audio

log = logging.getLogger("schwazzle")

# Every error answer is {"detail": {"code": ..., "message": ...}}: a code of its own for the
# log, and a message in plain words for the user. What the user can fix (a Problem: 422, the
# message says what to do) versus a request the page shouldn't have sent (400: a page bug)
# versus what broke on our side (500, 503: a plain message, the details in the server log).
_SERVER_ERRORS = (AlignmentError, parselmouth.PraatError, OSError)
SERVER_PROBLEM = (
    "Something went wrong on our side while analyzing. Please try again in a moment; if it "
    "keeps happening, the details are in the server log."
)
GONE_ATTEMPT = "That take isn't stored any more. Record again."
SETUP_PROBLEM = (
    "The pronunciation analysis isn't set up on this server (the aligner is missing). "
    "See the README."
)


class ReferenceRequest(BaseModel):
    text: str
    voice: str | None = None


class RatingRequest(BaseModel):
    speaker: str
    rating: float | None  # 0 to 100: how American the speaker sounds; None forgets it


class TodayRequest(BaseModel):
    sound: str | None = None  # the IPA symbol to practice; None: phrases only
    seed: str = ""  # varies the choice (the day)


class DuelRequest(BaseModel):
    sound: str
    other: str
    seed: str = ""


class NativeRequest(BaseModel):
    text: str
    voice: str | None = None
    mergers: list[str] = []


class MoreLines(BaseModel):
    upto: int  # the plan's length wanted


class HabitsRequest(BaseModel):
    voice: str | None = None
    mergers: list[str] = []
    confidence: float | None = None


class CorrectedRequest(BaseModel):
    fixes: list[str] = []


class PageReport(BaseModel):
    kind: str  # error, slow, perf...
    page: str = ""
    data: dict[str, Any] = {}


class SpectrumRequest(BaseModel):
    who: str
    start: float
    end: float


def create_app(practice: Practice) -> FastAPI:
    app = FastAPI(title="schwazzle")

    @app.exception_handler(RequestValidationError)
    async def malformed(_: Request, e: RequestValidationError) -> JSONResponse:
        """A request missing a field or with one of the wrong type: a page bug (400), not
        something for the user to fix (422 is theirs, see fail)."""
        message = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        return JSONResponse({"detail": {"code": "BAD-REQUEST", "message": message}}, 400)

    app.add_middleware(access.Gate, data_dir=practice.data_dir)
    journal = trace.Journal(practice.data_dir)

    def kept[T](
        kind: str,
        audio: UploadFile,
        about: dict[str, Any],
        work: Callable[[Path], T],
        outcome: Callable[[T], dict[str, Any]],
    ) -> T:
        """`work` on an uploaded recording; the recording is kept with what came of it
        (trace.py)."""
        data = _read_upload(audio)
        suffix = (Path(audio.filename or "").suffix.lower() or ".webm")[:6]
        with tempfile.TemporaryDirectory() as tmp:
            upload = Path(tmp, f"upload{suffix}")
            upload.write_bytes(data)
            try:
                out = work(upload)
            except Exception as e:
                journal.keep(kind, data, suffix, **about, error=getattr(e, "detail", str(e)))
                raise
        journal.keep(kind, data, suffix, **about, **outcome(out))
        return out

    @app.middleware("http")
    async def timing(request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        if request.url.path.startswith("/api"):
            journal.write(
                "http",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=round((time.perf_counter() - start) * 1000),
            )
        return response

    @app.post("/api/log")
    def page_log(report: PageReport) -> dict[str, Any]:
        """What the page saw: errors, slow requests, live timings."""
        journal.write("page:" + report.kind[:20], page=report.page[:80], **report.data)
        return {}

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
        words = stress.transcription(rec.analysis, practice.accent)
        data = rec.to_dict() | {"transcription": words}
        return with_urls({"reference": data}, "reference")

    @app.post("/api/attempt")
    def attempt(
        audio: Annotated[UploadFile, File()],
        text: Annotated[str, Form()],
        voice: Annotated[str | None, Form()] = None,
        mergers: Annotated[str, Form()] = "",  # merger ids, comma-separated
    ) -> dict[str, Any]:
        merged = [m.strip() for m in mergers.split(",") if m.strip()]
        result = kept(
            "attempt",
            audio,
            {"text": text, "voice": voice, "mergers": merged},
            lambda upload: _guard(lambda: practice.attempt(text, upload, voice, merged)),
            lambda r: {"attempt": r.id},
        )
        return with_urls(result.to_dict(), "reference", "you")

    @app.post("/api/today")
    def today(req: TodayRequest) -> dict[str, Any]:
        return _guard(lambda: practice.today(req.sound, req.seed)).to_dict()

    @app.post("/api/duel")
    def duel(req: DuelRequest) -> dict[str, Any]:
        return _guard(lambda: practice.duel(req.sound, req.other, req.seed)).to_dict()

    @app.post("/api/native")
    def native(req: NativeRequest) -> dict[str, Any]:
        """Another native voice judged as your take is: its scores and what was found."""
        n = _guard(lambda: practice.native_check(req.text, req.voice, req.mergers))
        d = n.to_dict()
        keep = ("scores", "habits", "grade", "evidence")
        return {"id": n.id, "voice": n.voice} | {k: d.get(k) for k in keep}

    @app.post("/api/attempts/{attempt_id}/corrected")
    def corrected(attempt_id: str, req: CorrectedRequest) -> dict[str, Any]:
        try:
            relative = _guard(lambda: practice.corrected(attempt_id, req.fixes))
        except UnknownAttempt:
            raise fail(
                404, "ATTEMPT-GONE", "That take isn't stored any more. Record again."
            ) from None
        return {"audio_url": media_url(relative)}

    @app.post("/api/attempts/{attempt_id}/spectrum")
    def spectrum(attempt_id: str, req: SpectrumRequest) -> dict[str, Any]:
        try:
            s = _guard(lambda: practice.spectrum(attempt_id, req.who, req.start, req.end))
        except UnknownAttempt:
            raise fail(
                404, "ATTEMPT-GONE", "That take isn't stored any more. Record again."
            ) from None
        return s.to_dict()

    @app.get("/api/attempts/{attempt_id}/spectrograms/{who}")
    def spectrograms(attempt_id: str, who: str) -> dict[str, Any]:
        try:
            s = _guard(lambda: practice.spectrograms(attempt_id, who))
        except UnknownAttempt:
            raise fail(
                404, "ATTEMPT-GONE", "That take isn't stored any more. Record again."
            ) from None
        return {k: v.to_dict() for k, v in s.items()}

    @app.post("/api/attempts/{attempt_id}/score")
    def accent_score(attempt_id: str, quick: bool = False) -> dict[str, Any]:
        """The accent score; `quick`: without what moves it (a second or two, not a minute)."""
        try:
            return _guard(lambda: practice.accent_score(attempt_id, quick)).to_dict()
        except UnknownAttempt:
            raise fail(
                404, "ATTEMPT-GONE", "That take isn't stored any more. Record again."
            ) from None

    def session_dict(s: HabitsSession) -> dict[str, Any]:
        data = s.to_dict()
        for line in data["lines"]:
            for k in ("you_audio", "ref_audio"):
                line[k + "_url"] = media_url(line[k]) if line[k] else None
        return data

    gone = "That session isn't stored any more. Start a new one."

    @app.post("/api/habits")
    def habits_start(req: HabitsRequest) -> dict[str, Any]:
        def start() -> HabitsSession:
            return practice.habits_start(req.voice, req.mergers, confidence=req.confidence)

        return session_dict(_guard(start))

    @app.get("/api/habits/{session_id}")
    def habits_status(session_id: str) -> dict[str, Any]:
        try:
            return session_dict(_guard(lambda: practice.habits_status(session_id)))
        except UnknownSession:
            raise fail(404, "SESSION-GONE", gone) from None

    @app.post("/api/habits/{session_id}/plan")
    def habits_more(session_id: str, req: MoreLines) -> dict[str, Any]:
        """More lines for the session, chosen for the habits still undecided."""
        try:
            return session_dict(_guard(lambda: practice.habits_more(session_id, req.upto)))
        except UnknownSession:
            raise fail(404, "SESSION-GONE", gone) from None

    @app.get("/api/habits/{session_id}/vowels")
    def habits_vowels(session_id: str) -> dict[str, Any]:
        """Every vowel read so far in the session, on the vowel chart."""
        try:
            return _guard(lambda: practice.habits_vowels(session_id)).to_dict()
        except UnknownSession:
            raise fail(404, "SESSION-GONE", gone) from None

    @app.post("/api/habits/{session_id}/diagnosis")
    def habits_diagnosis(session_id: str) -> dict[str, Any]:
        try:
            return _guard(lambda: practice.habits_diagnosis(session_id)).to_dict()
        except UnknownSession:
            raise fail(404, "SESSION-GONE", gone) from None

    @app.post("/api/habits/{session_id}/lines/{index}")
    def habits_line(
        session_id: str, index: int, audio: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        try:
            s = kept(
                "habits",
                audio,
                {"session": session_id, "line": index},
                lambda upload: _guard(lambda: practice.habits_line(session_id, index, upload)),
                lambda s: {},
            )
        except UnknownSession:
            raise fail(404, "SESSION-GONE", gone) from None
        return session_dict(s)

    @app.get("/api/live/setup")
    def live_setup(voice: str | None = None) -> dict[str, Any]:
        setup = _guard(lambda: practice.live_setup(voice))
        data = setup.to_dict()
        data["audio_url"] = media_url(data.pop("audio"))
        return data

    @app.post("/api/live/word")
    def live_word(
        audio: Annotated[UploadFile, File()],
        ipa: Annotated[str, Form()],
        voice: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        """One try at a vowel's example word (by word): the vowel's place on the chart."""
        points = kept(
            "word",
            audio,
            {"ipa": ipa, "voice": voice},
            lambda upload: _guard(lambda: practice.word_vowel(upload, ipa, voice)),
            lambda pts: {"points": [[round(a, 2), round(b, 2)] for a, b in pts]},
        )
        return {"points": [[round(a, 2), round(b, 2)] for a, b in points]}

    @app.websocket("/api/live")
    async def live_stream(ws: WebSocket) -> None:
        """First message: JSON {"rate": Hz, "profile": {...} or null, "voices": true to place
        you with the panel voice nearest yours once it's known}. Then binary messages of 16-bit
        little-endian mono samples; each is answered with {"n": how many have come (to time
        the round trip), "frames": [...]: the frames it completes, "voice": the voice to hear
        nearest yours, once it is known}. A text message
        {"perf": {...}} is the page's timings, kept with the session's record (trace.py)."""
        await ws.accept()
        try:
            hello = await ws.receive_json()
            profile = live.Profile.from_dict(hello["profile"]) if hello.get("profile") else None
            voices = await run_in_threadpool(practice.profiles) if hello.get("voices") else None
            tracker = live.Tracker(float(hello["rate"]), profile, voices)
            record = journal.live(hello)
        except (ValueError, KeyError, TypeError) as e:
            await ws.close(code=1003, reason=str(e)[:120])
            return
        n = 0
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("text"):
                    try:
                        record.message(json.loads(message["text"]))
                    except (ValueError, TypeError):
                        pass
                    continue
                data = message.get("bytes") or b""
                n += 1
                x = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
                start = time.perf_counter()
                frames = await run_in_threadpool(tracker.feed, x)
                ms = (time.perf_counter() - start) * 1000
                record.chunk(data, ms, len(frames), sum(f.z is not None for f in frames))
                reply: dict[str, Any] = {"n": n, "frames": [f.to_dict() for f in frames]}
                if tracker.profile and tracker.voice:  # placed with the panel voice nearest yours
                    reply["voice"] = practice.voice_to_hear(tracker.profile.median_f0)
                await ws.send_json(reply)
        except WebSocketDisconnect:
            pass
        finally:
            await run_in_threadpool(record.save)

    # ---------- the bench page: the voice bench's speakers (benchview.py) ----------

    bench: list[Practice] = []  # the bench's own data folder, opened when first needed

    def bench_practice() -> Practice:
        if not bench:
            bench.append(Practice(benchview.FOLDER / "practice", practice.accent))
        return bench[0]

    @app.get("/api/bench")
    def bench_rows() -> dict[str, Any]:
        rows = benchview.rows(practice.accent, practice.data_dir)
        dims = distance.to_dict()["dimensions"]
        return {"rows": rows, "folder": str(benchview.FOLDER), "dimensions": dims}

    @app.post("/api/bench/ratings")
    def bench_rate(req: RatingRequest) -> dict[str, Any]:
        _guard(lambda: benchview.rate(practice.data_dir, req.speaker, req.rating))
        return {"speaker": req.speaker, "rating": req.rating}

    @app.get("/api/bench/attempts/{attempt_id}")
    def bench_attempt(attempt_id: str) -> dict[str, Any]:
        try:
            d = bench_practice().saved(attempt_id)
        except UnknownAttempt:
            raise fail(404, "ATTEMPT-GONE", "That bench take isn't in the bench's cache.") from None
        for k in ("reference", "you"):
            d[k]["audio_url"] = f"/bench/media/{d[k]['audio']}"
        d["spectrograms_url"] = f"/api/bench/attempts/{attempt_id}/spectrograms"
        return d

    @app.get("/api/bench/attempts/{attempt_id}/spectrograms/{who}")
    def bench_spectrograms(attempt_id: str, who: str) -> dict[str, Any]:
        try:
            s = _guard(lambda: bench_practice().spectrograms(attempt_id, who))
        except UnknownAttempt:
            raise fail(404, "ATTEMPT-GONE", "That bench take isn't in the bench's cache.") from None
        return {k: v.to_dict() for k, v in s.items()}

    @app.get("/bench/media/{relative:path}")
    def bench_media(relative: str) -> FileResponse:
        try:
            return FileResponse(bench_practice().file(relative))
        except FileNotFoundError:
            raise fail(404, "NOT-FOUND", "That recording isn't in the bench's cache.") from None

    @app.get("/media/{relative:path}")
    def media(relative: str) -> FileResponse:
        try:
            return FileResponse(practice.file(relative))
        except FileNotFoundError:
            raise fail(404, "NOT-FOUND", "That recording isn't stored any more.") from None

    return app


def _read_upload(audio: UploadFile) -> bytes:
    data = audio.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise fail(413, "TOO-LONG", "That recording is too long to analyze. Record a shorter one.")
    return data


def fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


def _guard[T](work: Callable[[], T]) -> T:
    try:
        return work()
    except Problem as e:
        raise fail(422, e.code, str(e)) from e
    except ValueError as e:
        raise fail(400, "BAD-REQUEST", str(e)) from e
    except AlignerMissing as e:
        log.error("%s", e)
        raise fail(503, "NOT-SET-UP", SETUP_PROBLEM) from e
    except _SERVER_ERRORS as e:
        log.exception("analysis failed")
        raise fail(500, "SERVER-ERROR", SERVER_PROBLEM) from e


def default_app() -> FastAPI:
    data = Path(os.environ.get("SCHWAZZLE_DATA", "data"))
    chosen = accent.load(os.environ.get("SCHWAZZLE_ACCENT", accent.DEFAULT))
    # load the models now, not on the first attempt
    threading.Thread(
        target=align.warm_up,
        args=(chosen.aligner.acoustic_model, chosen.aligner.dictionary, chosen.aligner.g2p_model),
        daemon=True,
    ).start()
    if chosen.recognizer:
        threading.Thread(
            target=recognize.warm_up, args=(chosen.recognizer.model,), daemon=True
        ).start()
    if chosen.scorer:
        threading.Thread(
            target=score.warm_up, args=(chosen.scorer.model, chosen.scorer.target), daemon=True
        ).start()
    practice = Practice(data, chosen)
    if chosen.calibration:  # the native voices' vowel spaces: the first live session can't wait
        threading.Thread(target=_warm_live, args=(practice,), daemon=True).start()
    return create_app(practice)


def _warm_live(practice: Practice) -> None:
    for v in practice.accent.voices:  # the first measures every panel voice: the targets
        try:
            practice.live_setup(v)
        except Exception:  # noqa: BLE001  the first live session will try again and report it
            log.exception("couldn't prepare live practice for %s", v)


def main() -> None:
    import uvicorn

    host, port = os.environ.get("HOST", "0.0.0.0"), int(os.environ.get("PORT", "8000"))
    uvicorn.run(default_app(), host=host, port=port)
