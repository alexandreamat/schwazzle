"""The randomised bench: short phrases, as the app is used, by many speakers, recorded
through random setups (channel.py), each checked against what it makes sense to expect.

Clips (who says what):
- Kokoro: the accent's panel voices but the reference ones, each reading a few of the
  habits session's sentences (synthetic natives: the best case);
- LibriSpeech dev-clean (openslr.org/12, CC BY 4.0): 40 people reading books aloud, mostly
  American, a few sentences each whose words are all in the aligner's dictionary;
- speechocean762 (Hugging Face mispeech/speechocean762, Apache 2.0): Mandarin speakers of
  English, adults only, each sentence scored by five experts (0-10), and each sound (0-2).

Trials: each clip as recorded ("clean"), and the natives' also through CHANNELS random
setups, seeded by the clip, so a trial can be made again exactly.

Everything is downloaded or made once into the cache (corpus.CACHE), never committed.
"""

import json
import random
import re
import tarfile
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from bench import channel, corpus, run
from bench.channel import Channel
from bench.corpus import CACHE
from schwazzle import audio, tts
from schwazzle.accent import Accent
from schwazzle.align import pronunciations

SEED = 11
KOKORO_LINES = 3  # sentences per Kokoro voice
# Kokoro voices left out: not how people speak
ODD = {"am_santa": "a Santa Claus voice", "af_nicole": "whispers"}
LIBRI_LINES, LIBRI_WORDS = 2, (5, 14)
SO_SPEAKERS, SO_LINES = 30, 6
CHANNELS = 2  # random setups per native clip, besides the recording as it is

LIBRI = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
SO762 = "https://huggingface.co/datasets/mispeech/speechocean762/resolve/main/data/"
SO762 += "test-00000-of-00001.parquet"


@dataclass(frozen=True)
class Clip:
    id: str
    source: str  # kokoro, librispeech or speechocean
    group: str  # native, learner or synthetic
    speaker: str
    sex: str  # male or female
    text: str
    wav: str  # relative to CACHE
    expert: dict[str, Any] | None = None  # speechocean762's scores


@dataclass(frozen=True)
class Trial:
    id: str
    clip: Clip
    channel: Channel

    @property
    def wav(self) -> Path:
        if self.channel == channel.CLEAN:
            return CACHE / self.clip.wav
        return CACHE / "trials" / "audio" / f"{self.id}.wav"


def clips(accent: Accent) -> list[Clip]:
    found = CACHE / "trials" / "clips.json"
    if found.exists():
        listed = [Clip(**d) for d in json.loads(found.read_text())]
        if all((CACHE / c.wav).exists() for c in listed):
            return listed
    out = _kokoro(accent) + _librispeech(accent) + _speechocean()
    found.parent.mkdir(parents=True, exist_ok=True)
    found.write_text(json.dumps([asdict(c) for c in out], indent=1))
    return out


def trials(all_clips: list[Clip]) -> list[Trial]:
    out = []
    for c in all_clips:
        out.append(Trial(f"{c.id}~clean", c, channel.CLEAN))
        if c.group == "learner":
            continue
        for k in range(CHANNELS):
            rng = np.random.default_rng([SEED, k, *map(ord, c.id)])
            out.append(Trial(f"{c.id}~{k}", c, channel.random_channel(rng)))
    return out


def measure_all(accent: Accent, progress: Any = print) -> list[dict[str, Any]]:
    """Every trial, measured (or read from the cache)."""
    all_clips = clips(accent)
    babble = [CACHE / c.wav for c in all_clips if c.source == "librispeech"]
    bench, out = run.Bench(accent), []
    todo = trials(all_clips)
    for i, t in enumerate(todo):
        c = t.clip
        about = {"trial": t.id, "clip": c.id, "source": c.source, "group": c.group,
                 "speaker": c.speaker, "sex": c.sex, "expert": c.expert,
                 "channel": t.channel.to_dict(), "tier": t.channel.tier}  # fmt: skip
        r = bench.measure(f"trials/{t.id}", partial(_recording, t, babble), c.text, about)
        if r.pop("new"):
            progress(f"{i + 1}/{len(todo)} {t.id} [{t.channel.tier}]: {run.brief(r)}")
        out.append(r)
    return out


def _recording(t: Trial, babble: list[Path]) -> Path:
    if not t.wav.exists():
        t.wav.parent.mkdir(parents=True, exist_ok=True)
        others = [b for b in babble if b != CACHE / t.clip.wav]
        seed = int(np.random.default_rng([SEED, *map(ord, t.id)]).integers(2**31))
        channel.apply(CACHE / t.clip.wav, t.wav, t.channel, seed, others)
    return t.wav


# ---------- Kokoro ----------


def _kokoro(accent: Accent) -> list[Clip]:
    assert accent.session is not None
    sentences = list(accent.session.sentences)
    out = []
    for voice in accent.panel:
        if voice in accent.voices or voice in ODD:
            continue
        rng = random.Random(f"{SEED}-{voice}")
        for k, text in enumerate(rng.sample(sentences, KOKORO_LINES)):
            wav = CACHE / "trials" / "kokoro" / f"{voice}-{k}.wav"
            if not wav.exists():
                wav.parent.mkdir(parents=True, exist_ok=True)
                raw = wav.with_suffix(".raw.wav")
                tts.synthesize(text, raw, voice=voice, lang=accent.tts_lang)
                audio.to_wav(raw, wav)
                raw.unlink()
            sex = "male" if voice.startswith("am_") else "female"
            out.append(Clip(f"kokoro-{voice}-{k}", "kokoro", "synthetic", voice, sex, text,
                            _rel(wav)))  # fmt: skip
    return out


# ---------- LibriSpeech ----------


def _librispeech(accent: Accent) -> list[Clip]:
    archive = CACHE / "downloads" / "librispeech-dev-clean.tar.gz"
    if not archive.exists():
        corpus._download(LIBRI, archive)
    known = pronunciations(accent.aligner.dictionary) if accent.aligner else {}
    with tarfile.open(archive) as tar:
        names = {m.name: m for m in tar.getmembers()}
        speakers_txt = _read(tar, names["LibriSpeech/SPEAKERS.TXT"]).decode()
        sex = {}
        for line in speakers_txt.splitlines():
            f = [x.strip() for x in line.split("|")]
            if len(f) >= 3 and f[2] == "dev-clean":
                sex[f[0]] = "male" if f[1] == "M" else "female"
        lines: dict[str, list[tuple[str, str]]] = {}
        for name, m in sorted(names.items()):
            if not name.endswith(".trans.txt"):
                continue
            for line in _read(tar, m).decode().splitlines():
                utt, _, text = line.partition(" ")
                words = text.lower().split()
                n = len(words)
                if LIBRI_WORDS[0] <= n <= LIBRI_WORDS[1] and all(w in known for w in words):
                    lines.setdefault(utt.split("-")[0], []).append((utt, " ".join(words)))
        out = []
        for spk in sorted(lines):
            rng = random.Random(f"{SEED}-{spk}")
            for utt, text in rng.sample(lines[spk], min(LIBRI_LINES, len(lines[spk]))):
                wav = CACHE / "trials" / "librispeech" / f"{utt}.wav"
                if not wav.exists():
                    s, c, _ = utt.split("-")
                    flac = names[f"LibriSpeech/dev-clean/{s}/{c}/{utt}.flac"]
                    _convert(_read(tar, flac), ".flac", wav)
                out.append(Clip(f"libri-{utt}", "librispeech", "native", spk, sex[spk], text,
                                _rel(wav)))  # fmt: skip
    return out


# ---------- speechocean762 ----------


def _speechocean() -> list[Clip]:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]  # only the bench needs it

    path = CACHE / "downloads" / "so762-test.parquet"
    if not path.exists():
        corpus._download(SO762, path)
    cols = ["speaker", "gender", "age", "text", "total", "accuracy", "fluency", "prosodic"]
    rows = pq.read_table(path, columns=cols).to_pylist()
    adults = sorted({r["speaker"] for r in rows if r["age"] >= 16})
    chosen = set(random.Random(SEED).sample(adults, min(SO_SPEAKERS, len(adults))))
    picked: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r["speaker"] in chosen:
            picked.setdefault(r["speaker"], []).append(i)
    wanted = {i for spk, ix in picked.items() for i in random.Random(f"{SEED}-{spk}").sample(
        ix, min(SO_LINES, len(ix)))}  # fmt: skip
    table = pq.read_table(path, columns=["audio", "words"])
    out = []
    for i in sorted(wanted):
        r = rows[i]
        wav = CACHE / "trials" / "speechocean" / f"{r['speaker']}-{i}.wav"
        if not wav.exists():
            _convert(table.column("audio")[i].as_py()["bytes"], ".wav", wav)
        words = table.column("words")[i].as_py()
        expert = {k: r[k] for k in ("total", "accuracy", "fluency", "prosodic")}
        expert["words"] = [
            {"text": w["text"].lower(), "phones": w["phones"], "scores": w["phones-accuracy"]}
            for w in words
        ]
        text = re.sub(r"\s+", " ", r["text"].lower()).strip()
        sex = "male" if r["gender"] == "m" else "female"
        out.append(Clip(f"so-{r['speaker']}-{i}", "speechocean", "learner", r["speaker"], sex,
                        text, _rel(wav), expert))  # fmt: skip
    return out


def _read(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    f = tar.extractfile(member)
    assert f is not None
    return f.read()


def _convert(data: bytes, suffix: str, wav: Path) -> None:
    wav.parent.mkdir(parents=True, exist_ok=True)
    src = wav.with_suffix(".src" + suffix)
    src.write_bytes(data)
    audio.to_wav(src, wav)
    src.unlink()


def _rel(p: Path) -> str:
    return str(p.relative_to(CACHE))
