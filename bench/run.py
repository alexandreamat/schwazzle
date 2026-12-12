"""Measure every speaker of the bench, as recorded (clean) and as a phone would record them
(phone.py): the accent classifier's probabilities and the app's own analysis of the
paragraph (the Accentometer's habit observations).

Cached in three layers, so a run can stop and go on, and a change to Schwazzle is
measured again in minutes, not hours:
- classifier/<key>.json: the classifier's answer, made once;
- attempts/<key>.json: the app's attempt (alignment and phone recognition, the slow part)
  or the problem it refused the take with, made once;
- results/<key>.json: the attempt judged by the current code (Practice.reanalyze), made
  again whenever Schwazzle's code or accent files change.
A key is <condition>/<speaker> here, trials/<trial> in trials.py.
Delete a layer's folder to make it again.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import schwazzle
from bench import corpus, phone
from bench.corpus import CACHE, Speaker
from schwazzle import score
from schwazzle.accent import Accent
from schwazzle.api import Practice
from schwazzle.problem import Problem

log = logging.getLogger("bench")
CONDITIONS = ("clean", "phone")
TOP = 6  # accents kept per recording


def recording(s: Speaker, condition: str) -> Path:
    clean = CACHE / s.wav
    if condition == "clean":
        return clean
    out = CACHE / condition / f"{s.id}.wav"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        phone.phone(clean, out, seed=sum(map(ord, s.id)))
    return out


def version() -> str:
    """A fingerprint of Schwazzle's code and accent files: results made by other code are
    made again."""
    root = Path(schwazzle.__file__).parent
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".yaml")):
        h.update(str(f.relative_to(root)).encode() + f.read_bytes())
    return h.hexdigest()[:12]


class Bench:
    """The app and the classifier, loaded when first needed."""

    def __init__(self, accent: Accent) -> None:
        self.accent = accent
        self._practice: Practice | None = None
        self._classify: score.Distribution | None = None
        self._references: dict[tuple[str, str], float] = {}  # (text, voice): its probability
        self.version = version()

    @property
    def practice(self) -> Practice:
        if self._practice is None:
            self._practice = Practice(CACHE / "practice", self.accent)
        return self._practice

    def classify(self, wav: Path) -> dict[str, float]:
        if self._classify is None:
            assert self.accent.scorer is not None
            self._classify = score.distribution(self.accent.scorer.model)
        return self._classify(score.samples(wav))

    def measure(
        self, key: str, wav: Callable[[], Path], text: str, about: dict[str, Any]
    ) -> dict[str, Any]:
        """`about` with the classifier's answer and the app's judgement of the recording
        `wav()` (made only if needed) of `text`, from the cache where it can be; "new" says
        whether anything was measured."""
        path = CACHE / "results" / f"{key}.json"
        r = _cached(path)
        if r is not None and r.get("version") == self.version:
            return r | {"new": False}
        voice = voice_for(self.accent, about["sex"] == "male")
        r = about | {"text": text, "voice": voice, "version": self.version}
        made = _attempted(self, key, wav(), text, voice)
        r |= _classified(self, key, wav(), text, voice)
        if "error" in made:
            r |= made
        else:
            try:
                attempt = self.practice.reanalyze(made["attempt"])
                r |= {
                    "attempt": attempt.id,
                    "recognized": any(p.heard is not None for p in attempt.comparison.pairs),
                    "observations": [o.to_dict() for o in attempt.observations],
                }
            except Problem as e:
                r |= {"error": str(e), "code": e.code}
        _save(path, r)
        return r | {"new": True}


def measure_all(accent: Accent, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Every speaker in every condition, measured (or read from the cache)."""
    speakers = corpus.speakers(accent)
    bench, text = Bench(accent), corpus.text(accent)
    out = []
    for i, s in enumerate(speakers):
        for condition in CONDITIONS:
            about = {"speaker": s.id, "group": s.group, "language": s.language, "sex": s.sex,
                     "detail": s.detail, "condition": condition}  # fmt: skip
            r = bench.measure(f"{condition}/{s.id}", partial(recording, s, condition), text, about)
            if r.pop("new"):
                progress(f"{i + 1}/{len(speakers)} {s.id} {condition}: {brief(r)}")
            out.append(r)
    return out


def voice_for(accent: Accent, male: bool) -> str:
    """The reference voice of the speaker's sex."""
    return next(v for v in accent.voices if v.startswith("am_" if male else "af_"))


def _classified(bench: Bench, key: str, wav: Path, text: str, voice: str) -> dict[str, Any]:
    """The classifier's answer: the accents it hears most, and its probability of the
    target accent for the speaker and for the reference voice reading the same text."""
    path = CACHE / "classifier" / f"{key}.json"
    if (cached := _cached(path)) is not None:
        return cached
    assert bench.accent.scorer is not None
    target = bench.accent.scorer.target
    you = bench.classify(wav)
    if (text, voice) not in bench._references:
        ref = bench.practice.reference(text, voice)
        ref_p = bench.classify(bench.practice.file(ref.audio)).get(target, 0.0)
        bench._references[(text, voice)] = ref_p
    c = {
        "accents": dict(sorted(you.items(), key=lambda kv: -kv[1])[:TOP]),
        "target": you.get(target, 0.0),
        "reference": bench._references[(text, voice)],
    }
    _save(path, c)
    return c


def _attempted(bench: Bench, key: str, wav: Path, text: str, voice: str) -> dict[str, Any]:
    """{"attempt": its id}, or {"error": ..., "code": ...} if the app refused the take."""
    path = CACHE / "attempts" / f"{key}.json"
    if (cached := _cached(path)) is not None:
        return cached
    try:
        a = {"attempt": bench.practice.attempt(text, wav, voice).id}
    except Problem as e:
        a = {"error": str(e), "code": e.code}
    _save(path, a)
    return a


def _cached(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    d: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return d


def _save(path: Path, d: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d), encoding="utf-8")


def brief(r: dict[str, Any]) -> str:
    if "error" in r:
        return f"error: {r['error']}"
    hits = sum(o["hit"] for o in r["observations"])
    return f"classifier {r['target']:.2f} (native {r['reference']:.2f}), {hits} hits"
