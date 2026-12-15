"""Forced alignment: where each word and phone of a known transcript starts and ends.

Montreal Forced Aligner (MFA) does the work. It lives in its own conda environment, so it is
run as a separate process, never imported. Alignments are Praat TextGrids, so one corrected
by hand in Praat can be fed back in.

`mfa align_one` spends about 4 of its 4.5 seconds loading models. So a worker (mfa/worker.py)
runs in MFA's environment, with MFA's own Python, keeps the models loaded and aligns a
recording in a fraction of a second. If it can't be started, the command is used.
"""

import functools
import json
import logging
import math
import os
import queue
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import parselmouth
from parselmouth.praat import call

# Labels that mark no speech. MFA writes "", "sil" or "<eps>" for pauses and "spn" for a word
# it could not pronounce; other aligners use "sp".
SILENCE = frozenset({"", "sil", "sp", "spn", "<eps>"})

log = logging.getLogger("schwazzle")

MFA_ENV = "SCHWAZZLE_MFA"
# The Python of MFA's environment, for the worker; by default worked out from MFA_ENV.
MFA_PYTHON_ENV = "SCHWAZZLE_MFA_PYTHON"
WORKER_START, WORKER_ANSWER = 300.0, 120.0  # s to wait for it to load, and for an answer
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
        worker = _worker(command, acoustic_model, dictionary, g2p_model)
        if worker is None or not worker.align(wav, text, textgrid):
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


class _Worker:
    """mfa/worker.py, running: one request at a time (callers hold _MFA_LOCK)."""

    def __init__(self, python: list[str], models: list[str]) -> None:
        script = Path(__file__).parent / "mfa" / "worker.py"
        self.errors = tempfile.TemporaryFile("w+", encoding="utf-8")  # its messages, for the log
        self.process = subprocess.Popen(
            [*python, str(script), *models],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            text=True,
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        if not self._answer(WORKER_START).get("ready"):
            self.close()
            self.errors.seek(0)
            last = self.errors.read()[-1500:].strip()
            raise AlignmentError(f"the aligner worker didn't start: {last or 'no message'}")

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put("")  # it ended

    def _answer(self, timeout: float) -> dict[str, object]:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            return {}
        try:
            answer = json.loads(line) if line else {}
        except ValueError:
            return {}
        return answer if isinstance(answer, dict) else {}

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def align(self, wav: Path, text: str, out: Path) -> bool:
        """Align `wav` to `text` into TextGrid `out`; False if the worker failed."""
        assert self.process.stdin is not None
        try:
            request = {"wav": str(wav), "text": text, "out": str(out)}
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
        except OSError:
            return False
        answer = self._answer(WORKER_ANSWER)
        if not answer:  # no answer: it hangs or died; the next call starts another
            self.close()
        elif not answer.get("ok"):
            log.warning("aligner worker: %s", answer.get("error"))
        return bool(answer.get("ok")) and out.exists()

    def close(self) -> None:
        if self.alive:
            self.process.kill()


_workers: dict[tuple[str, ...], _Worker | None] = {}
_failed: dict[tuple[str, ...], float] = {}  # when a worker last failed to start
WARM_TRIES, WARM_PAUSE = 5, 5.0  # starting the worker at warm-up: tries, s between them
WORKER_RETRY = 60.0  # s before trying to start a worker again (a start can fail on a busy machine)


def _worker(
    command: list[str], acoustic_model: str, dictionary: str, g2p_model: str | None
) -> _Worker | None:
    """The running worker for these models, started if need be; None if it can't be (it is
    then tried again after WORKER_RETRY)."""
    models = [acoustic_model, dictionary, *([g2p_model] if g2p_model else [])]
    key = (*command, *models)
    found = _workers.get(key)
    if found is not None and found.alive:
        return found
    if time.monotonic() - _failed.get(key, -math.inf) < WORKER_RETRY:
        return None
    python = _mfa_python(command)
    worker = None
    if python is not None:
        try:
            worker = _Worker(python, models)
        except (OSError, AlignmentError) as e:
            log.warning("couldn't start the aligner worker; using the mfa command instead: %s", e)
            _failed[key] = time.monotonic()
    _workers[key] = worker
    return worker


def _mfa_python(command: list[str]) -> list[str] | None:
    """The command for MFA's own Python: SCHWAZZLE_MFA_PYTHON; or SCHWAZZLE_MFA with its last
    word, mfa, replaced by python ("conda run -n mfa mfa" -> "conda run -n mfa python"); or,
    for a bare mfa, the Python its script starts with."""
    if env := os.environ.get(MFA_PYTHON_ENV):
        return shlex.split(env)
    if not command or Path(command[-1]).name != "mfa":
        return None
    if len(command) > 1:
        return [*command[:-1], "python"]
    exe = shutil.which(command[0])
    if exe is None:
        return None
    try:
        first = Path(exe).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    return shlex.split(first[2:]) if first.startswith("#!") else None


@functools.cache
def pronunciations(dictionary: str) -> dict[str, tuple[str, ...]]:
    """Each word of an MFA dictionary (a downloaded one's name, or a file) with its first
    pronunciation, as phone labels; {} if the file can't be found."""
    return {w: ps[0] for w, ps in variants(dictionary).items()}


@functools.cache
def variants(dictionary: str) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Each word of an MFA dictionary with all its pronunciations, the first first; {} if the
    file can't be found."""
    path = Path(dictionary)
    if not path.is_file():
        root = Path(os.environ.get("MFA_ROOT_DIR") or Path.home() / "Documents" / "MFA")
        path = root / "pretrained_models" / "dictionary" / f"{dictionary}.dict"
    out: dict[str, list[tuple[str, ...]]] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    for line in text.splitlines():
        fields = line.split("\t") if "\t" in line else line.split(maxsplit=1)
        if len(fields) >= 2:
            ps = out.setdefault(fields[0].lower(), [])
            p = tuple(fields[-1].split())
            if p not in ps:
                ps.append(p)
    return {w: tuple(ps) for w, ps in out.items()}


def warm_up(acoustic_model: str, dictionary: str, g2p_model: str | None) -> None:
    """Start the aligner worker now (it takes a while to load), not on the first take."""
    command = shlex.split(os.environ.get(MFA_ENV, "mfa"))
    if command and shutil.which(command[0]) is not None:
        # right after a restart, the last server's worker may still be letting go of MFA's
        # files: a few tries, a few seconds apart
        for _ in range(WARM_TRIES):
            with _MFA_LOCK:
                _failed.clear()
                if _worker(command, acoustic_model, dictionary, g2p_model) is not None:
                    return
            time.sleep(WARM_PAUSE)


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
