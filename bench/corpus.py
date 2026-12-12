"""The voices of the bench: real people from the Speech Accent Archive, and Kokoro's voices.

Speech Accent Archive (George Mason University, https://accent.gmu.edu, CC BY-NC-SA 4.0):
thousands of people, each reading the same paragraph ("Please call Stella..."), recorded on
whatever equipment was at hand, with their birthplace, native language and the age they
started English. Natives here: born in the USA, English from birth, living in the USA.
Learners: a few native languages, Spanish first. Kokoro: every American voice of the
accent's panel, reading the same paragraph (clean, synthetic: the best case).

Audio is downloaded once into the cache (SCHWAZZLE_BENCH, default ~/.cache/schwazzle-bench),
never committed: the archive's licence forbids commercial use, and it is large.
"""

import html
import json
import os
import random
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from schwazzle import audio, tts
from schwazzle.accent import Accent

CACHE = Path(os.environ.get("SCHWAZZLE_BENCH") or Path.home() / ".cache" / "schwazzle-bench")
SAA = "https://accent.gmu.edu"
STELLA = "passage-stella"  # the archive's paragraph, in the accent's repertoire
# Speakers per native language: natives (English), then learners.
NATIVES = 30
LEARNERS = {"spanish": 15, "mandarin": 5, "arabic": 5, "french": 5, "korean": 5, "russian": 5}
LEARNERS |= {"hindi": 5}
SEED = 7


@dataclass(frozen=True)
class Speaker:
    id: str  # e.g. "saa-english12", "kokoro-af_bella"
    group: str  # native, learner or synthetic
    language: str  # native language
    sex: str  # male or female
    detail: str  # birthplace, age of English onset... in words
    wav: str  # path of the 16 kHz recording, relative to CACHE

    @property
    def male(self) -> bool:
        return self.sex == "male"


def speakers(accent: Accent) -> list[Speaker]:
    """Every speaker of the bench, downloading or synthesising what is missing."""
    found = CACHE / "speakers.json"
    if found.exists():
        listed = [Speaker(**d) for d in json.loads(found.read_text())]
        if all((CACHE / s.wav).exists() for s in listed):
            return listed
    out = _kokoro(accent) + _saa("english", NATIVES, _native)
    for language, n in LEARNERS.items():
        out += _saa(language, n, _learner(language))
    found.write_text(json.dumps([asdict(s) for s in out], indent=1))
    return out


def text(accent: Accent) -> str:
    return next(i.text for i in accent.items if i.id == STELLA)


# ---------- Kokoro ----------


def _kokoro(accent: Accent) -> list[Speaker]:
    out = []
    for voice in accent.panel:
        wav = CACHE / "kokoro" / f"{voice}.wav"
        if not wav.exists():
            wav.parent.mkdir(parents=True, exist_ok=True)
            raw = wav.with_suffix(".raw.wav")
            tts.synthesize(text(accent), raw, voice=voice, lang=accent.tts_lang)
            audio.to_wav(raw, wav)
            raw.unlink()
        sex = "male" if voice.startswith("am_") else "female"
        out.append(Speaker(f"kokoro-{voice}", "synthetic", "english", sex, voice, _rel(wav)))
    return out


# ---------- Speech Accent Archive ----------


def _native(meta: dict[str, str]) -> bool:
    return (
        meta.get("birth place", "").endswith("usa")
        and meta.get("native language") == "english"
        and meta.get("age of english onset") == "0"
        and meta.get("english residence", "").strip() == "usa"
    )


def _learner(language: str) -> Callable[[dict[str, str]], bool]:
    def ok(meta: dict[str, str]) -> bool:
        onset = meta.get("age of english onset", "")
        return meta.get("native language") == language and onset.isdigit() and int(onset) >= 6

    return ok


def _saa(language: str, n: int, wanted: Callable[[dict[str, str]], bool]) -> list[Speaker]:
    """`n` speakers of `language` that `wanted` accepts, in a fixed random order."""
    ids = _samples(language)
    random.Random(f"{SEED}-{language}").shuffle(ids)
    out: list[Speaker] = []
    for sample in ids:
        if len(out) == n:
            break
        meta = _meta(sample)
        if not wanted(meta) or meta.get("sex") not in ("male", "female"):
            continue
        wav = CACHE / "saa" / f"{sample}.wav"
        if not wav.exists():
            mp3 = wav.with_suffix(".mp3")
            _download(f"{SAA}/audio/{sample}.mp3", mp3)
            try:
                audio.to_wav(mp3, wav)
            except audio.AudioError:
                continue
        detail = ", ".join(
            f"{k}: {meta[k]}"
            for k in ("birth place", "age", "age of english onset", "length of english residence")
            if meta.get(k)
        )
        group = "native" if language == "english" else "learner"
        out.append(Speaker(f"saa-{sample}", group, language, meta["sex"], detail, _rel(wav)))
    return out


def _samples(language: str) -> list[str]:
    page = _get(f"{SAA}/language/{language}/", CACHE / "saa" / "pages" / f"{language}.html")
    return sorted(set(re.findall(rf"/samples/({language}\d+)/", page)))


def _meta(sample: str) -> dict[str, str]:
    """The speaker's details from their page: birth place, native language, age, sex..."""
    page = _get(f"{SAA}/samples/{sample}/", CACHE / "saa" / "pages" / f"{sample}.html")
    lines = [html.unescape(x).strip().lower() for x in re.split(r"<[^>]*>", page)]
    lines = [x for x in lines if x]
    keys = {"birth place", "native language", "other language(s)", "age, sex"}
    keys |= {"age of english onset", "english learning method", "english residence"}
    keys |= {"length of english residence"}
    meta = {k: lines[i + 1] for i, k in enumerate(lines[:-1]) if k in keys}
    if "age, sex" in meta:
        age, _, sex = meta.pop("age, sex").partition(",")
        meta["age"], meta["sex"] = age.strip(), sex.strip()
    return meta


def _get(url: str, cached: Path) -> str:
    if not cached.exists():
        _download(url, cached)
    return cached.read_text(encoding="utf-8", errors="replace")


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "schwazzle-bench"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    part = dst.with_suffix(dst.suffix + ".part")
    part.write_bytes(data)
    part.replace(dst)
    time.sleep(0.2)  # gently


def _rel(p: Path) -> str:
    return str(p.relative_to(CACHE))
