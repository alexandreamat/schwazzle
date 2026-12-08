"""What happened, for finding out why something was slow or wrong, and every recording the
page sent, to run questions and changes against later (a development feature).

Under the data folder:
- `logs/events.jsonl`: requests' times, the page's errors, freezes and slow requests.
- `recordings/<date>/<time>-<kind>-<id>.<ext>`: each recording as it came (kind: live,
  word, attempt, habits), and for a live session a `.json` beside it with its
  timings. `recordings/index.jsonl` lists them, one line each: when, kind, file, what it was
  for (text, vowel, voice...) and what came of it (result or error). Nothing is deleted.

Each entry says who it came from (`who`, set per request by access.py), when known.
"""

import json
import secrets
import threading
import time
import wave
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

MAX_EVENTS = 5_000_000  # bytes: events.jsonl starts afresh (the old one kept as .1) past this
who: ContextVar[str | None] = ContextVar("who", default=None)  # the person behind a request


class Journal:
    """Writes events and keeps recordings under a data folder; safe from several threads."""

    def __init__(self, data_dir: Path) -> None:
        self.logs = data_dir / "logs"
        self.recordings = data_dir / "recordings"
        self._lock = threading.Lock()

    def write(self, kind: str, **fields: Any) -> None:
        path = self.logs / "events.jsonl"
        with self._lock:
            self.logs.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > MAX_EVENTS:
                path.replace(path.with_suffix(".jsonl.1"))
            _append(path, {"t": round(time.time(), 3), "kind": kind, **_who(), **fields})

    def keep(self, kind: str, data: bytes, suffix: str, **about: Any) -> Path:
        """Keeps a recording (`data`, a file's bytes) and lists it in the index."""
        now = time.time()
        folder = self.recordings / time.strftime("%Y-%m-%d", time.localtime(now))
        name = f"{time.strftime('%H%M%S', time.localtime(now))}-{kind}-{secrets.token_hex(2)}"
        path = folder / (name + suffix.lower()[:6])
        with self._lock:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            entry = {
                "t": round(now, 3),
                "kind": kind,
                "file": str(path.relative_to(self.recordings)),
                **_who(),
            }
            _append(self.recordings / "index.jsonl", entry | about)
        return path

    def live(self, hello: dict[str, Any]) -> "LiveRecord":
        return LiveRecord(self, hello)


class LiveRecord:
    """One live session: the samples received and, per chunk, its timing."""

    def __init__(self, journal: Journal, hello: dict[str, Any]) -> None:
        self.journal = journal
        self.start = time.time()
        self.hello = {k: v for k, v in hello.items() if k != "profile"}
        self.hello["profile"] = bool(hello.get("profile"))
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
        path = self.journal.keep(
            "live",
            _wav(bytes(self._audio), round(self.rate)),
            ".wav",
            seconds=round(len(self._audio) / 2 / self.rate, 2),
            **self.hello,
        )
        timings = {"hello": self.hello, "chunks": self.chunks, "messages": self.messages}
        path.with_suffix(".json").write_text(json.dumps(timings), encoding="utf-8")
        return path


def recordings(
    data_dir: Path, kind: str | None = None, since: float = 0.0
) -> Iterator[dict[str, Any]]:
    """The kept recordings (index entries, oldest first, with `path` filled in), of one
    `kind` if given, made at or after time `since` (s since the epoch)."""
    index = data_dir / "recordings" / "index.jsonl"
    if not index.exists():
        return
    for line in index.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if (kind is None or entry["kind"] == kind) and entry["t"] >= since:
            yield entry | {"path": data_dir / "recordings" / entry["file"]}


def _who() -> dict[str, str]:
    person = who.get()
    return {"who": person} if person else {}


def _append(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")


def _wav(pcm: bytes, rate: int) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()
