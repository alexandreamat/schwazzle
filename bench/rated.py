"""The rated bench: Speech Accent Archive learners whose accent American listeners rated, the
trusted reference the score must rank learners like.

Wieling, Bloem, Mignella, Timmermeister & Nerbonne (2014), "Measuring foreign accent strength
in English": 1,143 native listeners born in the USA rated how native-like 286 archive
speakers reading "Please call Stella..." sound, from 1 (very foreign) to 7 (native-like); each
speaker's rating is the mean over their listeners. Shared with the code of Bartelds et al.
(2022), "Neural representations for modeling variation in speech" (github.com/Bartelds/
neural-acoustic-distance, fairseq/resources/us_ratings.csv). Many native languages, so a score
fitted to them isn't fitted to one language's mistakes.

Downloaded into the bench's cache, like the recordings (corpus.py), never committed.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from bench import corpus, run
from schwazzle import audio
from schwazzle.accent import Accent

RATINGS = (
    "https://raw.githubusercontent.com/Bartelds/neural-acoustic-distance/main/"
    "fairseq/resources/us_ratings.csv"
)
FOLDER = corpus.CACHE / "rated"

# First languages by family, to check the score on families it was never fitted on.
_FAMILIES = {
    "Germanic": "german dutch norwegian swedish danish afrikaans swiss_german vlaams",
    "Romance": "spanish french portuguese italian romanian catalan",
    "Slavic": "russian ukrainian polish bulgarian bosnian croatian serbian slovenian "
    "macedonian czech",
    "other European": "lithuanian latvian finnish hungarian basque greek albanian "
    "armenian georgian",
    "Sino-Tibetan": "mandarin cantonese taiwanese tibetan bai",
    "Japanese and Korean": "japanese korean",
    "Indo-Iranian": "hindi gujarati bengali punjabi marathi sindhi oriya sinhala farsi "
    "kurdish pashto",
    "Dravidian": "tamil telugu",
    "Turkic and Mongolic": "turkish uzbek azerbaijani mongolian",
    "Afroasiatic": "arabic hebrew amharic somali hausa kambaata hadiyya",
    "Niger-Congo and other African": "yoruba igbo akan ga edo kiswahili zulu tswana "
    "sesotho bambara mandinka mandingo mende pulaar moore fang bamun baga gusii luo "
    "kanuri krio",
    "Southeast Asian and Austronesian": "thai lao khmer vietnamese indonesian tagalog "
    "cebuano tetun-dili tok_pisin lamotrekese",
    "Americas": "quechua yupik",
}
FAMILY = {lang: family for family, langs in _FAMILIES.items() for lang in langs.split()}


@dataclass(frozen=True)
class Rated:
    id: str  # the archive's sample, e.g. "afrikaans1"
    rating: float  # listeners' mean, 1 (very foreign) to 7 (native-like)
    language: str
    sex: str  # male or female
    onset: int | None  # age they started English
    residence: float | None  # years in an English-speaking country

    @property
    def wav(self) -> Path:
        return corpus.CACHE / "saa" / f"{self.id}.wav"


def speakers() -> list[Rated]:
    path = FOLDER / "us_ratings.csv"
    if not path.exists():
        corpus._download(RATINGS, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8"), delimiter=" "))
    return [
        Rated(
            r["id"],
            float(r["Nativelikeness"]),
            r["native.language"],
            "male" if r["gender"] == "m" else "female",
            _number(r["age.of.english.onset"], int),
            _number(r["length.of.english.residence"], float),
        )
        for r in rows
    ]


def recording(s: Rated) -> Path:
    if not s.wav.exists():
        mp3 = s.wav.with_suffix(".mp3")
        corpus._download(f"{corpus.SAA}/audio/{s.id}.mp3", mp3)
        audio.to_wav(mp3, s.wav)
    return s.wav


def measure_all(accent: Accent, progress: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Every rated speaker, measured as the bench measures (or read from its cache)."""
    bench, text = run.Bench(accent), corpus.text(accent)
    rated = speakers()
    out = []
    for i, s in enumerate(rated):
        about = {"speaker": s.id, "group": "rated", "language": s.language, "sex": s.sex,
                 "rating": s.rating, "onset": s.onset, "residence": s.residence}  # fmt: skip
        try:
            r = bench.measure(f"rated/{s.id}", partial(recording, s), text, about)
        except (OSError, audio.AudioError) as e:
            r = about | {"error": str(e), "new": True}
        if r.pop("new"):
            progress(f"{i + 1}/{len(rated)} {s.id}: {run.brief(r)}")
        out.append(r)
    return out


def _number[T: (int, float)](x: str, kind: Callable[[str], T]) -> T | None:
    try:
        return kind(x)
    except ValueError:
        return None
