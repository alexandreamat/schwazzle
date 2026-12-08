"""What happened, for finding out why something was slow or wrong: timings and errors from the
server and the page, as JSON lines, and each live session's audio with what it was answered.

Everything goes under one folder (the data folder's `logs/`): `events.jsonl` (requests,
page reports) and `live/<time>.wav` + `.json` (the audio the server received, at the rate it
analysed, and per chunk: when it came, how long it took, what was sent back). The last
KEEP_LIVE sessions are kept.
"""

import json
import threading
import time
import wave
from pathlib import Path
from typing import Any

KEEP_LIVE = 30
MAX_EVENTS = 5_000_000  # bytes: events.jsonl starts afresh (the old one kept as .1) past this


class Journal:
    """Appends events to `folder/events.jsonl`; safe from several threads."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        line = json.dumps({"t": round(time.time(), 3), "kind": kind, **fields}, default=str)
        path = self.folder / "events.jsonl"
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > MAX_EVENTS:
                path.replace(path.with_suffix(".jsonl.1"))
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def live(self, hello: dict[str, Any]) -> "LiveRecord":
        return LiveRecord(self.folder / "live", hello)


class LiveRecord:
    """One live session: the samples received and, per chunk, its timing and answer."""

    def __init__(self, folder: Path, hello: dict[str, Any]) -> None:
        self.folder = folder
        self.start = time.time()
        self.hello = {k: v for k, v in hello.items() if k != "profile"}
        self.hello["calibrated"] = bool(hello.get("profile"))
        self.rate = float(hello.get("rate", 16000))
        self._audio = bytearray()
        self.chunks: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []  # from the page: its timings

    def chunk(self, data: bytes, ms: float, frames: int, drawn: int) -> None:
        """A chunk of `data` (16-bit samples) took `ms` to analyse and gave `frames` frames,
        `drawn` of them with a vowel position."""
        self.chunks.append(
            {
                "at": round(time.time() - self.start, 3),
                "audio": round(len(self._audio) / 2 / self.rate, 3),  # s of audio before it
                "ms": round(ms, 1),
                "frames": frames,
                "drawn": drawn,
            }
        )
        self._audio += data

    def message(self, data: dict[str, Any]) -> None:
        self.messages.append({"at": round(time.time() - self.start, 3), **data})

    def save(self) -> Path | None:
        if not self._audio:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = self.folder / time.strftime("%Y%m%d-%H%M%S", time.localtime(self.start))
        with wave.open(str(stem.with_suffix(".wav")), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(round(self.rate))
            w.writeframes(bytes(self._audio))
        summary = {"hello": self.hello, "chunks": self.chunks, "messages": self.messages}
        stem.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")
        for old in sorted(self.folder.glob("*.json"))[:-KEEP_LIVE]:
            old.unlink(missing_ok=True)
            old.with_suffix(".wav").unlink(missing_ok=True)
        return stem
