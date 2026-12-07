"""Accent score: how much a speech classifier hears the target accent, and what moves it.

The classifier (set per accent in accent.yaml, from Hugging Face) is a wav2vec 2.0 model
fine-tuned to name a speaker's accent among many (American, Spanish, Indian, ...). Its
probability for the target accent is the score: 0.17 means it gives "American" a 17% chance.
It judges the whole recording at once, without the text, much as a listener does.

What moves it is found by changing one thing and scoring again (a counterfactual):

- corrections: your recording resynthesised with its durations, its F0 contour or its vowels
  set to the reference's, and with all three (resynth.py; BREAKDOWN). Resynthesis itself
  changes the sound a little, so each version is compared with the plain resynthesis, not
  with the original. All three together leave what resynthesis can't change: consonants,
  voice quality, and how the classifier hears your voice itself (Breakdown.gap);
- words: your recording with one word replaced by near-silence. Taking any word away changes
  the score a little (less speech to judge), so each word's effect is counted from the median
  effect: a word whose removal raises the score more than most sounded foreign to the
  classifier, compared with your other words.

Shown relative to the reference voice saying the same text (`relative`, `points`): the native
voice is 100, and a change of 0.1 in probability when the native gets 0.5 is 20 points.

One recording's score is noisy (a few points either way).
"""

import functools
import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth

from schwazzle.align import Alignment

log = logging.getLogger("schwazzle")

RATE = 16000
MUTE_LEVEL = 1e-4  # amplitude of the noise that replaces a word (silence would be unnatural)

# probability of the target accent, for 16 kHz mono samples
Probability = Callable[[np.ndarray], float]
# probability of every accent the classifier knows, for 16 kHz mono samples
Distribution = Callable[[np.ndarray], dict[str, float]]


# The corrections whose effect on the score is measured, each alone and all together (ALL).
BREAKDOWN = ("duration", "intonation", "vowels")
ALL = "+".join(BREAKDOWN)


@dataclass(frozen=True)
class Breakdown:
    """What the score is made of: yours, your plain resynthesis's, and each correction's
    change from that (BREAKDOWN alone, and ALL), as probabilities of the target accent."""

    you: float
    plain: float
    fixes: dict[str, float]

    def gap(self, reference: float) -> dict[str, int] | None:
        """The points between you and the native voice (100), split: `explained` by timing,
        pitch and vowels together, `left` after them (consonants, voice quality), and what
        resynthesis alone costs or adds (`resynthesis`, part of neither). None without a gap
        or without ALL."""
        you = points(self.you, reference)
        if ALL not in self.fixes or you >= 100 or reference <= 0:
            return None
        plain = points(self.plain, reference)
        corrected = points(self.plain + self.fixes[ALL], reference)
        return {
            "points": 100 - you,
            "resynthesis": plain - you,
            "explained": corrected - plain,
            "left": max(0, 100 - corrected),
        }

    def to_dict(self, reference: float) -> dict[str, Any]:
        return {
            "you": round(self.you, 3),
            "plain": round(self.plain, 3),
            "fixes": {k: round(v, 3) for k, v in self.fixes.items()},
            "fix_points": {k: points(v, reference) for k, v in self.fixes.items()},
            "gap": self.gap(reference),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Breakdown":
        fixes = {str(k): float(v) for k, v in d["fixes"].items()}
        return cls(float(d["you"]), float(d["plain"]), fixes)


@dataclass(frozen=True)
class WordEffect:
    index: int  # the word's index in the text
    word: str
    change: float  # how much more the score rises without this word than without a typical
    # one of yours; >0: it sounds more foreign than your other words

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "word": self.word, "change": round(self.change, 3)}


@dataclass(frozen=True)
class AccentScore:
    target: str  # the accent scored, e.g. "American"
    you: float  # probability of `target` for your recording
    reference: float  # the same for the reference voice saying the same text
    fixes: dict[str, float]  # correction (BREAKDOWN, ALL) -> its score minus the plain
    # resynthesis's
    words: tuple[WordEffect, ...]
    accents: tuple[tuple[str, float], ...] = ()  # the accents heard in you, most likely first
    plain: float | None = None  # the plain resynthesis's score (None: stored before it was)

    def to_dict(self) -> dict[str, Any]:
        ref = self.reference
        return {
            "target": self.target,
            "you": round(self.you, 3),
            "reference": round(ref, 3),
            "fixes": {k: round(v, 3) for k, v in self.fixes.items()},
            "words": [w.to_dict() | {"points": points(w.change, ref)} for w in self.words],
            # relative to the native voice (100)
            "score": points(self.you, ref, cap=True),
            "fix_points": {k: points(v, ref) for k, v in self.fixes.items()},
            "accents": [[a, round(p, 3)] for a, p in self.accents],
            "plain": None if self.plain is None else round(self.plain, 3),
            "gap": None
            if self.plain is None
            else Breakdown(self.you, self.plain, self.fixes).gap(ref),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AccentScore":
        return cls(
            str(d["target"]),
            float(d["you"]),
            float(d["reference"]),
            {str(k): float(v) for k, v in d["fixes"].items()},
            tuple(
                WordEffect(int(w["index"]), str(w["word"]), float(w["change"])) for w in d["words"]
            ),
            tuple((str(a), float(p)) for a, p in d.get("accents", ())),
            None if d.get("plain") is None else float(d["plain"]),
        )


def points(p: float, reference: float, cap: bool = False) -> int:
    """Probability (or a change in it) `p` in points of the native voice's `reference` = 100;
    `cap`: at most 100 (sounding more native than the native voice means sounding native)."""
    if reference <= 0:
        return 0
    x = round(100 * p / reference)
    return min(100, x) if cap else x


def samples(wav: Path) -> np.ndarray:
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    x: np.ndarray = sound.resample(RATE).values[0].astype(np.float32)
    return x


def mute(x: np.ndarray, spans: Iterable[tuple[float, float]]) -> np.ndarray:
    """`x` with the stretches `spans` (seconds) replaced by near-silence."""
    rng = np.random.default_rng(0)
    y = x.copy()
    for start, end in spans:
        a, b = max(0, int(start * RATE)), min(len(x), int(end * RATE))
        if b > a:
            y[a:b] = rng.normal(0, MUTE_LEVEL, b - a).astype(np.float32)
    return y


def word_effects(
    x: np.ndarray, alignment: Alignment, base: float, probability: Probability
) -> tuple[WordEffect, ...]:
    """Each word's effect on the score: the score with that word muted, minus `base`, minus
    the median of that over the words."""
    out: list[WordEffect] = []
    for i, w in enumerate(alignment.words):
        if int(min(len(x), int(w.end * RATE))) <= int(w.start * RATE):
            continue
        out.append(WordEffect(i, w.label, probability(mute(x, [(w.start, w.end)])) - base))
    if not out:
        return ()
    typical = float(np.median([w.change for w in out]))
    return tuple(WordEffect(w.index, w.word, w.change - typical) for w in out)


def distribution(model: str) -> Distribution:
    """The probability of every accent, from Hugging Face classifier `model`."""

    def accents(x: np.ndarray) -> dict[str, float]:
        net, extractor, labels = _load(model)
        import torch

        with torch.inference_mode():
            inputs = extractor(x, sampling_rate=RATE, return_tensors="pt")
            p = net(**inputs).logits[0].softmax(-1).tolist()
        return {label: float(p[i]) for i, label in enumerate(labels)}

    return accents


def classifier(model: str, target: str) -> Probability:
    """The probability of accent `target` from Hugging Face classifier `model`."""
    accents = distribution(model)

    def probability(x: np.ndarray) -> float:
        _check_target(model, target)
        return accents(x)[target]

    return probability


def _check_target(model: str, target: str) -> None:
    labels = _load(model)[2]
    if target not in labels:
        raise ValueError(f"{model} has no accent {target!r}; it has {', '.join(labels)}")


_LOAD_LOCK = threading.Lock()


def _load(model: str) -> tuple[Any, Any, tuple[str, ...]]:
    with _LOAD_LOCK:
        return _load_once(model)


@functools.cache
def _load_once(model: str) -> tuple[Any, Any, tuple[str, ...]]:
    """The network, its feature extractor, and its accent labels in output order."""
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

    log.info("loading accent classifier %s", model)
    net = AutoModelForAudioClassification.from_pretrained(model).eval()
    labels = tuple(str(net.config.id2label[i]) for i in range(len(net.config.id2label)))
    return net, AutoFeatureExtractor.from_pretrained(model), labels


def warm_up(model: str, target: str) -> None:
    try:
        _check_target(model, target)
    except Exception:
        log.exception("couldn't load the accent classifier %s", model)
