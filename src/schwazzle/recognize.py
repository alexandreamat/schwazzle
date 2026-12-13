"""Phone recognition: which sounds a recording contains, heard without being told the text.

The aligner (align.py) is told the text and finds where each expected sound is, so it can
only ever report the expected sounds. A phone recognizer listens with no text: if you say
"sink" for "think", it reports [s] where the aligner reports /θ/. Comparing the two finds
the classic segmental errors (mispronunciation detection):

- substitution: another sound in place of the expected one ("sink" for "think");
- deletion: an expected sound not heard ("wan" for "want");
- insertion: a sound heard that the text does not have ("eSpain" for "Spain").

The recognizer is a wav2vec 2.0 model fine-tuned with CTC (connectionist temporal
classification) to write IPA symbols, one decision per 20 ms frame. Which model is set per
accent (accent.yaml), from Hugging Face; it is downloaded on first use (about 1.3 GB) and
kept in memory. Some models write a diphthong or an affricate as two symbols ([a][ɪ],
[t][ʃ]); they are joined back using the accent's own symbols (`split_phones`). Others write
a vowel and its r as one symbol ([ɑːɹ]); it is split into the accent's symbols.

The same pass keeps what the network makes of each frame halfway through (`frames`): a
long list of numbers per 20 ms in which sounds the network tells apart lie far apart. Your
sound is compared with the reference's there (`unlike`), with nothing chosen by hand: how
unlike the two sound to a network trained to write down sounds in many languages.
"""

import functools
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth

log = logging.getLogger("schwazzle")

RATE = 16000  # Hz, what wav2vec 2.0 models take
FRAME = 0.02  # s, one CTC decision
IGNORED = "͡ˌˈ"  # tie bar, secondary and primary stress marks
# The network's layer kept for comparing sounds: of its 24, a middle one, where it has turned
# sound into phonetic detail and not yet into the symbols it writes (middle layers compare
# speakers' pronunciation best: Bartelds et al. 2022).
LAYER = 12


@dataclass(frozen=True)
class Heard:
    ipa: str
    start: float  # s
    end: float  # s
    word: int  # which run of sounds the recognizer wrote as one word (it may run words together)

    def to_dict(self) -> dict[str, Any]:
        return {"ipa": self.ipa, "start": round(self.start, 3), "end": round(self.end, 3)}


@dataclass(frozen=True)
class Recognition:
    heard: tuple[Heard, ...]
    labels: tuple[str, ...]  # the recognizer's symbol for each column of `posteriors`
    posteriors: np.ndarray  # frames x symbols: the probability of each symbol, per frame
    frames: np.ndarray | None = None  # frames x numbers: the network's LAYER, unit length
    model: str = ""  # the recognizer that heard it

    def segment(self, start: float, end: float) -> np.ndarray:
        """The network's frames from `start` to `end` s (at least one)."""
        assert self.frames is not None
        a = min(max(0, int(start / FRAME)), len(self.frames) - 1)
        return self.frames[a : max(a + 1, int(round(end / FRAME)))].astype(np.float32)

    def chance(self, ipa: str, start: float, end: float) -> float:
        """The highest probability the recognizer gave sound `ipa` (its first symbol, for
        a sound it writes as several) anywhere between `start` and `end` s. CTC puts a
        sound's probability in a spike of one or two frames, so the highest is the measure."""
        cols = [i for i, label in enumerate(self.labels) if label == ipa]
        cols = cols or [i for i, label in enumerate(self.labels) if label == ipa[:1]]
        a, b = max(0, int(start / FRAME)), int(np.ceil(end / FRAME)) + 1
        if not cols or a >= min(b, len(self.posteriors)):
            return 0.0
        return float(self.posteriors[a:b, cols].max())


def recognize(wav: Path, model: str, symbols: frozenset[str]) -> Recognition:
    """The sounds heard in `wav` by recognizer `model` (a Hugging Face model id), joined into
    `symbols` (the accent's IPA symbols) where the model writes one sound as several."""
    sound = parselmouth.Sound(str(wav))
    if sound.n_channels > 1:
        sound = sound.convert_to_mono()
    x = sound.resample(RATE).values[0].astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    net, labels, blank = _load(model)
    import torch

    with torch.inference_mode():
        out = net(torch.from_numpy(x)[None], output_hidden_states=True)
        posteriors = out.logits[0].softmax(-1).numpy()
        hidden = out.hidden_states[LAYER][0].numpy()
    frames = hidden / (np.linalg.norm(hidden, axis=1, keepdims=True) + 1e-8)
    best = posteriors.argmax(-1).tolist()
    # CTC: a symbol repeated over frames is one symbol; the blank separates real repeats.
    chars: list[tuple[str, int]] = []  # (symbol, first frame)
    previous = None
    for frame, k in enumerate(best):
        if k != previous and k != blank:
            chars.append((labels.get(k, ""), frame))
        previous = k
    names = tuple(
        "".join(ch for ch in labels.get(i, "") if ch not in IGNORED)
        for i in range(posteriors.shape[1])
    )
    return Recognition(
        split_phones(chars, symbols, len(best)),
        names,
        posteriors.astype(np.float16),
        frames.astype(np.float16),
        model,
    )


def unlike(
    a: Recognition, a_span: tuple[float, float], b: Recognition, b_span: tuple[float, float]
) -> float | None:
    """How unlike sound `a_span` of `a` and `b_span` of `b` (start, end in s) are to the
    network: the cosine distance of their frames (0: the same, 1: unrelated), averaged
    along the best way of lining up their frames in time (dynamic time warping), so a longer
    or shorter sound is not unlike for that. None without frames."""
    if a.frames is None or b.frames is None:
        return None
    x, y = a.segment(*a_span), b.segment(*b_span)
    cost = 1 - x @ y.T
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = cost[i - 1, j - 1]  # a diagonal step counts twice: it moves in both
            acc[i, j] = min(acc[i - 1, j] + c, acc[i, j - 1] + c, acc[i - 1, j - 1] + 2 * c)
    return float(acc[n, m] / (n + m))


def split_phones(
    chars: list[tuple[str, int]], symbols: frozenset[str], n_frames: int
) -> tuple[Heard, ...]:
    """Recognizer symbols (with their first frame) to phones: spaces mark words, the longest
    run of symbols that is one of `symbols` becomes one phone. A phone lasts until the next
    one starts (CTC marks onsets, not ends), at most 0.3 s."""
    words: list[list[tuple[str, int]]] = [[]]
    for c, f in chars:
        c = "".join(ch for ch in c if ch not in IGNORED).replace("|", " ")
        if not c.strip():
            if c and words[-1]:
                words.append([])
            continue
        pieces = None if c in symbols else _pieces(c, symbols)
        words[-1] += [(piece, f) for piece in pieces or [c]]
    longest = max((len(s) for s in symbols), default=1)
    found: list[tuple[str, int, int]] = []  # ipa, first frame, word
    for w, word in enumerate(w for w in words if w):
        i = 0
        while i < len(word):
            for n in range(min(longest, len(word) - i), 0, -1):
                joined = "".join(c for c, _ in word[i : i + n])
                if n == 1 or joined in symbols:
                    found.append((joined, word[i][1], w))
                    i += n
                    break
    out = []
    for k, (ipa, frame, w) in enumerate(found):
        nxt = found[k + 1][1] if k + 1 < len(found) else n_frames
        start = frame * FRAME
        out.append(Heard(ipa, start, min(nxt * FRAME, start + 0.3), w))
    return tuple(out)


def _pieces(symbol: str, symbols: frozenset[str]) -> list[str] | None:
    """`symbol` as a run of `symbols` ([ɑːɹ]: [ɑː] [ɹ]), the longest first; None if it isn't
    one (a sound of another language)."""
    if not symbol:
        return []
    for n in range(len(symbol), 0, -1):
        if symbol[:n] in symbols and (rest := _pieces(symbol[n:], symbols)) is not None:
            return [symbol[:n], *rest]
    return None


def read(path: Path) -> Recognition:
    with np.load(path) as f:
        heard = json.loads(str(f["heard"]))
        return Recognition(
            tuple(Heard(h["ipa"], h["start"], h["end"], h["word"]) for h in heard),
            tuple(str(x) for x in f["labels"]),
            f["posteriors"],
            f["frames"] if "frames" in f.files else None,
            str(f["model"]) if "model" in f.files else "",
        )


def write(r: Recognition, path: Path) -> None:
    """Save to `path` (.npz)."""
    heard = json.dumps([h.to_dict() | {"word": h.word} for h in r.heard], ensure_ascii=False)
    with path.open("wb") as f:
        arrays: dict[str, Any] = {
            "heard": heard,
            "labels": np.array(r.labels),
            "posteriors": r.posteriors,
            "model": np.array(r.model),
        }
        if r.frames is not None:
            arrays["frames"] = r.frames
        np.savez_compressed(f, **arrays)


_LOAD_LOCK = threading.Lock()


def _load(model: str) -> tuple[Any, dict[int, str], int]:
    with _LOAD_LOCK:  # one download and one copy in memory, however many requests ask
        return _load_once(model)


@functools.cache
def _load_once(model: str) -> tuple[Any, dict[int, str], int]:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCTC

    log.info("loading phone recognizer %s", model)
    net = AutoModelForCTC.from_pretrained(model).eval()
    vocab = json.loads(Path(hf_hub_download(model, "vocab.json")).read_text(encoding="utf-8"))
    if vocab and isinstance(next(iter(vocab.values())), dict):  # {language: {symbol: id}}
        vocab = next(iter(vocab.values()))
    labels = {int(i): str(s) for s, i in vocab.items() if not str(s).startswith(("[", "<"))}
    return net, labels, int(net.config.pad_token_id)


def warm_up(model: str) -> None:
    """Load (and if needed download) `model` now, so the first attempt does not wait."""
    try:
        _load(model)
    except Exception:
        log.exception("couldn't load the phone recognizer %s", model)
