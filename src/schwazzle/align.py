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
from dataclasses import dataclass
from pathlib import Path

import parselmouth
from parselmouth.praat import call

# Labels that mark no speech. MFA writes "" for pauses and "spn" for a word it could not
# pronounce; other aligners use "sil" and "sp".
SILENCE = frozenset({"", "sil", "sp", "spn", "<eps>"})

MFA_ENV = "SCHWAZZLE_MFA"
MFA_INSTALL_HINT = (
    "Install Montreal Forced Aligner and its English models:\n"
    "  conda create -n mfa -c conda-forge montreal-forced-aligner\n"
    "  conda run -n mfa mfa model download acoustic english_us_arpa\n"
    "  conda run -n mfa mfa model download dictionary english_us_arpa\n"
    "  conda run -n mfa mfa model download g2p english_us_arpa\n"
    f"then put `mfa` on PATH or set {MFA_ENV}, e.g. {MFA_ENV}='conda run -n mfa mfa'."
)


class AlignmentError(RuntimeError):
    pass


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

    def word_at(self, t: float) -> str:
        for w in self.words:
            if w.start <= t < w.end:
                return w.label
        return ""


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
        raise AlignmentError(f"{path}: no pronunciation for {', '.join(unknown)}")
    return Alignment(_speech(words), _speech(phones))


def align_mfa(
    audio: Path,
    text: str,
    *,
    acoustic_model: str = "english_us_arpa",
    dictionary: str = "english_us_arpa",
    g2p_model: str | None = "english_us_arpa",
    save_to: Path | None = None,
) -> Alignment:
    """Align `audio` to `text` with MFA. `g2p_model` guesses pronunciations of words missing
    from the dictionary; without it such words cannot be aligned. `save_to` keeps the
    TextGrid."""
    command = shlex.split(os.environ.get(MFA_ENV, "mfa"))
    if not command or shutil.which(command[0]) is None:
        raise AlignmentError(f"Montreal Forced Aligner not found.\n{MFA_INSTALL_HINT}")
    with tempfile.TemporaryDirectory(prefix="schwazzle-mfa-") as tmp:
        corpus, out = Path(tmp, "corpus"), Path(tmp, "out")
        corpus.mkdir()
        shutil.copyfile(audio, corpus / f"utt{audio.suffix.lower()}")
        (corpus / "utt.lab").write_text(text.strip() + "\n", encoding="utf-8")
        args = [*command, "align", "--clean", "--single_speaker", "-j", "1"]
        if g2p_model:
            args += ["--g2p_model_path", g2p_model]
        args += [str(corpus), dictionary, acoustic_model, str(out)]
        result = subprocess.run(args, capture_output=True, text=True, check=False)
        textgrid = out / "utt.TextGrid"
        if result.returncode != 0 or not textgrid.exists():
            log = (result.stdout + result.stderr).strip().splitlines()[-15:]
            raise AlignmentError("MFA failed:\n" + "\n".join(log))
        if save_to is not None:
            shutil.copyfile(textgrid, save_to)
        return read_textgrid(textgrid)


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
