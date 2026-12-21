"""speechocean762: each dimension against human scores of its own part of speech.

Zhang et al. (2021), "speechocean762: An Open-Source Non-native English Speech Corpus for
Pronunciation Assessment" (Interspeech; openslr.org/101, CC BY 4.0): Mandarin speakers read
English sentences; five experts scored each sentence's accuracy, fluency and prosody (0-10),
each word's stress (10 right, 5 wrong) and each phone (0 wrong or missing, 1 accented,
2 right). The listener ratings of the rated bench say how accented a speaker sounds overall;
these say whether a dimension measures its own part: vowels against the vowels' phone
scores, word stress against the words' stress scores, and so on.

The test half (2,500 sentences, Hugging Face mispeech/speechocean762), adults only (the
reference voices and the aligner are adults'), a fixed sample, into the bench's cache:

    uv run python -m bench.so762
"""

import random
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from bench import run
from bench.corpus import CACHE
from schwazzle.accent import DEFAULT, Accent, load

FOLDER = CACHE / "so762"
URL = (
    "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/"
    "test-00000-of-00001.parquet"
)
SAMPLE = 300
ADULT = 16

# Each dimension and the experts' score of its part (higher is better, so a dimension that
# measures its part correlates negatively).
CHECKS = {
    "vowels": "vowel phones",
    "consonants": "consonant phones",
    "word_stress": "word stress",
    "rhythm": "prosody",
    "intonation": "prosody",
    "pace": "fluency",
    "pauses": "fluency",
    "connected": "fluency",
}


def sentences() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    path = FOLDER / "test.parquet"
    if not path.exists():
        from bench import corpus

        corpus._download(URL, path)
    rows = pq.read_table(path).to_pylist()
    adults = [r for r in rows if r["age"] >= ADULT]
    random.Random(0).shuffle(adults)
    return adults[:SAMPLE]


def labels(r: dict[str, Any]) -> dict[str, float]:
    """The experts' scores of each part, 0 (worst) to 1."""
    vowel: list[float] = []
    consonant: list[float] = []
    for w in r["words"]:
        for ph, score in zip(w["phones"], w["phones-accuracy"], strict=False):
            (vowel if ph[-1:].isdigit() else consonant).append(score / 2)
    long = [w for w in r["words"] if sum(p[-1:].isdigit() for p in w["phones"]) >= 2]
    return {
        "vowel phones": float(np.mean(vowel)) if vowel else float("nan"),
        "consonant phones": float(np.mean(consonant)) if consonant else float("nan"),
        "word stress": float(np.mean([w["stress"] == 10 for w in long])) if long else float("nan"),
        "prosody": r["prosodic"] / 10,
        "fluency": r["fluency"] / 10,
        "accuracy": r["accuracy"] / 10,
    }


def measure_all(accent: Accent, progress: Any = print) -> list[dict[str, Any]]:
    bench = run.Bench(accent)
    out = []
    picked = sentences()
    for i, r in enumerate(picked):
        key = f"so762/{r['speaker']}-{i:03d}"
        wav = FOLDER / f"{r['speaker']}-{i:03d}.wav"
        if not wav.exists():
            wav.write_bytes(r["audio"]["bytes"])
        text = r["text"].capitalize() + "."
        about = {"speaker": key, "group": "so762", "sex": "male" if r["gender"] == "m" else
                 "female", "labels": labels(r)}  # fmt: skip
        try:
            m = bench.measure(key, partial(Path, wav), text, about)
        except Exception as e:  # one sentence the app refuses shouldn't stop the rest
            m = about | {"error": str(e), "new": True}
        if m.pop("new"):
            progress(f"{i + 1}/{len(picked)} {key}: {run.brief(m)}")
        out.append(m)
    return out


def check(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each dimension against the experts' score of its part, and against every other part
    (rho; negative: more distance, worse score)."""
    ok = [r for r in results if r.get("distances")]
    parts = sorted({k for r in ok for k in r["labels"]})
    out = {}
    for dim in CHECKS:
        row = {}
        for part in parts:
            pairs = [
                (r["distances"][dim], r["labels"][part])
                for r in ok
                if r["distances"].get(dim) is not None and not np.isnan(r["labels"][part])
            ]
            if len(pairs) > 10:
                x, y = zip(*pairs, strict=True)
                row[part] = round(float(spearmanr(x, y)[0]), 3)
        out[dim] = {"own": CHECKS[dim], "rho": row, "n": len(ok)}
    return out


if __name__ == "__main__":
    accent = load(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    res = measure_all(accent)
    for dim, c in check(res).items():
        print(dim, c["own"], c["rho"].get(c["own"]), c["rho"])
