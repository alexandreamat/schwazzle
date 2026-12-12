"""Measure every speaker of the bench, as recorded (clean) and as a phone would record them
(phone.py): the accent classifier's probabilities and the app's own analysis of the
paragraph (the Accentometer's habit observations).

Cached in three layers, so a run can stop and go on, and a change to Schwazzle is
measured again in minutes, not hours:
- classifier/<condition>/<id>.json: the classifier's answer, made once;
- attempts/<condition>/<id>.json: the app's attempt (alignment and phone recognition, the
  slow part) or the problem it refused the take with, made once;
- results/<condition>/<id>.json: the attempt judged by the current code
  (Practice.reanalyze), made again whenever Schwazzle's code or accent files change.
Delete a layer's folder to make it again.
"""

import hashlib
import json
import logging
from collections.abc import Callable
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


def measure_all(accent: Accent, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Every speaker in every condition, measured (or read from the cache)."""
    speakers = corpus.speakers(accent)
    bench, code = Bench(accent), version()
    out = []
    for i, s in enumerate(speakers):
        for condition in CONDITIONS:
            path = CACHE / "results" / condition / f"{s.id}.json"
            r = _cached(path)
            if r is None or r.get("version") != code:
                r = _measure(bench, s, condition) | {"version": code}
                _save(path, r)
                progress(f"{i + 1}/{len(speakers)} {s.id} {condition}: {_brief(r)}")
            out.append(r)
    return out


def _measure(bench: Bench, s: Speaker, condition: str) -> dict[str, Any]:
    accent, text = bench.accent, corpus.text(bench.accent)
    voice = next(v for v in accent.voices if v.startswith("am_" if s.male else "af_"))
    result: dict[str, Any] = {"speaker": s.id, "group": s.group, "language": s.language,
                              "sex": s.sex, "detail": s.detail, "condition": condition,
                              "voice": voice}  # fmt: skip
    result |= _classified(bench, s, condition, text, voice)
    made = _attempted(bench, s, condition, text, voice)
    if "error" in made:
        return result | made
    try:
        attempt = bench.practice.reanalyze(made["attempt"])
    except Problem as e:
        return result | {"error": str(e)}
    return result | {
        "attempt": attempt.id,
        "recognized": any(p.heard is not None for p in attempt.comparison.pairs),
        "observations": [o.to_dict() for o in attempt.observations],
    }


def _classified(bench: Bench, s: Speaker, condition: str, text: str, voice: str) -> dict[str, Any]:
    """The classifier's answer: the accents it hears most, and its probability of the
    target accent for the speaker and for the reference voice reading the same text."""
    path = CACHE / "classifier" / condition / f"{s.id}.json"
    if (cached := _cached(path)) is not None:
        return cached
    assert bench.accent.scorer is not None
    target = bench.accent.scorer.target
    you = bench.classify(recording(s, condition))
    ref = bench.practice.reference(text, voice)
    c = {
        "accents": dict(sorted(you.items(), key=lambda kv: -kv[1])[:TOP]),
        "target": you.get(target, 0.0),
        "reference": bench.classify(bench.practice.file(ref.audio)).get(target, 0.0),
    }
    _save(path, c)
    return c


def _attempted(bench: Bench, s: Speaker, condition: str, text: str, voice: str) -> dict[str, Any]:
    """{"attempt": its id}, or {"error": ...} if the app refused the take."""
    path = CACHE / "attempts" / condition / f"{s.id}.json"
    if (cached := _cached(path)) is not None:
        return cached
    try:
        a = {"attempt": bench.practice.attempt(text, recording(s, condition), voice).id}
    except Problem as e:
        a = {"error": str(e)}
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


def _brief(r: dict[str, Any]) -> str:
    if "error" in r:
        return f"error: {r['error']}"
    hits = sum(o["hit"] for o in r["observations"])
    return f"classifier {r['target']:.2f} (native {r['reference']:.2f}), {hits} hits"
