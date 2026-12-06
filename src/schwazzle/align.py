"""Forced alignment: where each word and phone of a known transcript starts and ends.

Montreal Forced Aligner (MFA) does the work. It lives in its own conda environment, so it is
called as a command, never imported. Alignments are Praat TextGrids, so one corrected by
hand in Praat can be fed back in.
"""

import os
import shlex
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

import parselmouth
from parselmouth.praat import call

# Labels that mark no speech. MFA writes "", "sil" or "<eps>" for pauses and "spn" for a word
# it could not pronounce; other aligners use "sp".
SILENCE = frozenset({"", "sil", "sp", "spn", "<eps>"})

MFA_ENV = "SCHWAZZLE_MFA"
MFA_INSTALL_HINT = (
    "Install Montreal Forced Aligner (conda create -n mfa -c conda-forge "
    "montreal-forced-aligner) and the models named in the accent's accent.yaml (mfa model "
    f"download ...), then put `mfa` on PATH or set {MFA_ENV}, e.g. "
    f"{MFA_ENV}='conda run -n mfa mfa'. See README."
)


class AlignmentError(RuntimeError):
    pass


class AlignerMissing(AlignmentError):
    """The aligner is not installed or not found: a setup problem, not the recording's."""


class UnknownWordsError(AlignmentError):
    def __init__(self, path: Path, words: list[str]) -> None:
        super().__init__(f"{path}: no pronunciation for {', '.join(words)}")
        self.words = words


# MFA keeps shared state under its root directory; one run at a time.
_MFA_LOCK = threading.Lock()


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    label: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Alignment:
    """Words and phones, speech only (pauses dropped), in time order."""

    words: tuple[Interval, ...]
    phones: tuple[Interval, ...]

    def word_index_at(self, t: float) -> int:
        """Index into `words` of the word spoken at time `t`, or -1 in a pause."""
        for i, w in enumerate(self.words):
            if w.start <= t < w.end:
                return i
        return -1

    def word_at(self, t: float) -> str:
        i = self.word_index_at(t)
        return self.words[i].label if i >= 0 else ""


def read_textgrid(path: Path) -> Alignment:
    """Read a TextGrid with a words tier and a phones tier (MFA's tier names)."""
    tg = parselmouth.read(str(path))
    tiers: dict[str, list[Interval]] = {}
    for i in range(1, int(call(tg, "Get number of tiers")) + 1):
        name = str(call(tg, "Get tier name", i))
        if not call(tg, "Is interval tier", i):
            continue
        tiers[name] = [
            Interval(
                float(call(tg, "Get start time of interval", i, j)),
                float(call(tg, "Get end time of interval", i, j)),
                str(call(tg, "Get label of interval", i, j)).strip(),
            )
            for j in range(1, int(call(tg, "Get number of intervals", i)) + 1)
        ]
    words, phones = _tier(tiers, "words", path), _tier(tiers, "phones", path)
    unknown = [w.label for w in words if _covers_unknown(w, phones)]
    if unknown:
        raise UnknownWordsError(path, unknown)
    return Alignment(_speech(words), _speech(phones))


def align_mfa(
    audio: Path,
    text: str,
    *,
    acoustic_model: str,
    dictionary: str,
    g2p_model: str | None = None,
    save_to: Path | None = None,
) -> Alignment:
    """Align `audio` to `text` with MFA; `save_to` keeps the TextGrid.

    Tries `mfa align_one` first (about 20 s). It cannot pronounce words missing from the
    dictionary, and its G2P option crashes in MFA 3.4, so if any word is unknown it falls
    back to `mfa align` (about 50 s), whose `g2p_model` guesses pronunciations from spelling.
    """
    command = shlex.split(os.environ.get(MFA_ENV, "mfa"))
    if not command or shutil.which(command[0]) is None:
        raise AlignerMissing(f"Montreal Forced Aligner not found.\n{MFA_INSTALL_HINT}")
    with _MFA_LOCK, tempfile.TemporaryDirectory(prefix="schwazzle-mfa-") as tmp:
        corpus = Path(tmp, Path(tmp).name)  # MFA names its work folder after the corpus
        corpus.mkdir()
        wav, lab = corpus / f"utt{audio.suffix.lower()}", corpus / "utt.lab"
        shutil.copyfile(audio, wav)
        lab.write_text(text.strip() + "\n", encoding="utf-8")

        textgrid = Path(tmp, "one.TextGrid")
        _run([*command, "align_one", "-q", str(wav), str(lab), dictionary, acoustic_model,
              str(textgrid)], textgrid)  # fmt: skip
        try:
            alignment = read_textgrid(textgrid)
        except UnknownWordsError:
            if not g2p_model:
                raise
            out = Path(tmp, "out")
            args = [*command, "align", "-q", "--clean", "--single_speaker", "-j", "1"]
            args += ["--g2p_model_path", g2p_model, str(corpus), dictionary, acoustic_model]
            textgrid = out / "utt.TextGrid"
            _run([*args, str(out)], textgrid)
            alignment = read_textgrid(textgrid)
        if save_to is not None:
            shutil.copyfile(textgrid, save_to)
        return alignment


def _run(args: list[str], output: Path) -> None:
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not output.exists():
        log = (result.stdout + result.stderr).strip().splitlines()[-15:]
        raise AlignmentError("MFA failed:\n" + "\n".join(log))


def _tier(tiers: dict[str, list[Interval]], kind: str, path: Path) -> list[Interval]:
    # Multi-speaker MFA output names tiers "<speaker> - words".
    for name, intervals in tiers.items():
        if name == kind or name.endswith(f" - {kind}"):
            return intervals
    raise AlignmentError(f"{path}: no '{kind}' tier (found: {', '.join(tiers) or 'none'})")


def _speech(intervals: list[Interval]) -> tuple[Interval, ...]:
    return tuple(iv for iv in intervals if iv.label not in SILENCE)


def _covers_unknown(word: Interval, phones: list[Interval]) -> bool:
    return any(p.label == "spn" and word.start <= p.start and p.end <= word.end for p in phones)
