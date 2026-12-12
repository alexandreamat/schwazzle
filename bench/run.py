"""Measure every speaker of the bench, as recorded (clean) and as a phone would record them
(phone.py): the app's own analysis of the paragraph (api.Practice.attempt: the Accentometer's
habit observations) and the accent classifier's probabilities. One JSON per speaker and
condition in the cache, so a run can stop and go on.
"""

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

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


def measure_all(accent: Accent, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Every speaker in every condition, measured (or read from the cache)."""
    speakers = corpus.speakers(accent)
    practice: Practice | None = None
    classify: score.Distribution | None = None
    out = []
    for i, s in enumerate(speakers):
        for condition in CONDITIONS:
            cached = CACHE / "results" / condition / f"{s.id}.json"
            if not cached.exists():
                if practice is None:
                    practice = Practice(CACHE / "practice", accent)
                    assert accent.scorer is not None
                    classify = score.distribution(accent.scorer.model)
                assert classify is not None
                result = _measure(practice, classify, accent, s, condition)
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(result))
                progress(f"{i + 1}/{len(speakers)} {s.id} {condition}: {_brief(result)}")
            out.append(json.loads(cached.read_text()))
    return out


def _measure(
    practice: Practice, classify: score.Distribution, accent: Accent, s: Speaker, condition: str
) -> dict[str, Any]:
    wav = recording(s, condition)
    voice = next(v for v in accent.voices if v.startswith("am_" if s.male else "af_"))
    text = corpus.text(accent)
    result: dict[str, Any] = {"speaker": s.id, "group": s.group, "language": s.language,
                              "sex": s.sex, "detail": s.detail, "condition": condition,
                              "voice": voice}  # fmt: skip
    you = classify(score.samples(wav))
    result["accents"] = dict(sorted(you.items(), key=lambda kv: -kv[1])[:TOP])
    assert accent.scorer is not None
    result["target"] = you.get(accent.scorer.target, 0.0)
    ref = practice.reference(text, voice)
    native = classify(score.samples(practice.file(ref.audio)))
    result["reference"] = native.get(accent.scorer.target, 0.0)
    try:
        attempt = practice.attempt(text, wav, voice)
    except Problem as e:
        result["error"] = str(e)
        return result
    result["attempt"] = attempt.id
    result["recognized"] = any(p.heard is not None for p in attempt.comparison.pairs)
    result["observations"] = [o.to_dict() for o in attempt.observations]
    return result


def _brief(r: dict[str, Any]) -> str:
    if "error" in r:
        return f"error: {r['error']}"
    hits = sum(o["hit"] for o in r["observations"])
    return f"classifier {r['target']:.2f} (native {r['reference']:.2f}), {hits} hits"
