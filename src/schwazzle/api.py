"""The practice service: everything a front end needs, with no web code in it.

A front end (the web app today) asks for a reference recording of a phrase, then sends
an attempt and gets the comparison back. Results are dataclasses with JSON-ready
`to_dict()`. Files live under one data folder:

    refs/<key>/ref.wav, ref.TextGrid,         reference voice, cached per accent+voice+text
               ref.heard.npz                  what the phone recognizer heard in it
    attempts/<key>/<id>/upload.*, you.wav, you.TextGrid, you.heard.npz, result.json,
                        corrected-<fixes>.wav   your voice with durations/F0 corrected
    habits/<id>/session.json                    a habits session: its lines to read
               /line-<n>.json                   what line n showed (an attempt each)
               /diagnosis.json                  accent score and what each habit costs
    attempts/.../habit-<id>.wav                 your line with one habit corrected
    *.accents.json                              the accent classifier on that recording
"""

import hashlib
import json
import logging
import math
import random
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from schwazzle import (
    audio,
    distance,
    habits,
    live,
    recognize,
    resynth,
    score,
    spectrum,
    stress,
    tts,
)
from schwazzle import today as today_
from schwazzle.accent import Accent, Habit
from schwazzle.align import (
    AlignerMissing,
    Alignment,
    AlignmentError,
    UnknownWordsError,
    align_mfa,
    read_textgrid,
)
from schwazzle.align import pronunciations as dictionary_pronunciations
from schwazzle.align import variants as dictionary_variants
from schwazzle.compare import Comparison, compare
from schwazzle.measure import Analysis, Phone, analyze, quality, speech_time
from schwazzle.problem import Problem
from schwazzle.recognize import Recognition
from schwazzle.spectrum import Spectrogram

log = logging.getLogger("schwazzle")

KEPT_REFERENCES = 64  # native references kept measured in memory (the latest used)
MAX_TEXT = 600  # characters; about a minute of speech
# Least speech per word before aligning is worth trying. Natives average 0.25-0.3 s a word;
# well below this, words are missing and the aligner would fail or force a nonsense fit.
MIN_SPEECH_PER_WORD = 0.12
# Most speech for the text before the take is refused as more than the text: per word, plus
# a margin (a slow learner takes about twice a native's 0.3 s).
MAX_SPEECH_PER_WORD, MAX_SPEECH_MARGIN = 1.0, 1.5
# A take is refused as too noisy when its voice stands less than MIN_SNR dB above the
# background (measure.quality: about 10 dB over steady noise, where vowels can no longer be
# measured), and as no speech at all under NO_VOICE_SNR (noise alone varies this little).
# Clipped: flat tops, and more than MAX_CLIPPED of its samples near its peak (clean speech
# with flat-looking tops: under 0.25%; 2.5 times too loud or more: 0.3-12%; less is too
# close to call, and harms little: bench/TRIALS.md, fair setups).
MIN_SNR, NO_VOICE_SNR, MAX_CLIPPED = 15.0, 6.0, 0.003
# Or the recognizer hears this many times the sounds it hears in the reference, plus a margin.
MAX_SOUNDS_RATIO, MAX_SOUNDS_MARGIN = 1.5, 4
_ATTEMPT_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


class UnknownAttempt(LookupError):
    pass


class UnknownSession(LookupError):
    pass


class AttemptError(Problem):
    """Something about the recording the user can fix (problem.Problem)."""


# (text, wav to write, voice, language)
Synthesize = Callable[[str, Path, str, str], None]
# (wav, text, TextGrid to write, accent)
Align = Callable[[Path, str, Path, Accent], Alignment]
# (wav, accent) -> phones heard
Recognize = Callable[[Path, Accent], Recognition]


def _synthesize(text: str, dst: Path, voice: str, lang: str) -> None:
    tts.synthesize(text, dst, voice=voice, lang=lang)


def _align(wav: Path, text: str, save_to: Path, accent: Accent) -> Alignment:
    a = accent.aligner
    return align_mfa(
        wav,
        text,
        acoustic_model=a.acoustic_model,
        dictionary=a.dictionary,
        g2p_model=a.g2p_model,
        save_to=save_to,
    )


def _recognize(wav: Path, accent: Accent) -> Recognition:
    assert accent.recognizer is not None
    return recognize.recognize(wav, accent.recognizer.model, accent.symbols)


@dataclass(frozen=True)
class Recording:
    audio: str  # path of the WAV, relative to the data folder
    analysis: Analysis

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio": self.audio,
            "analysis": self.analysis.to_dict(),
            # sentence stress: the word index that stands out, None if none clearly does
            "emphasis": stress.emphasis(self.analysis),
        }


@dataclass(frozen=True)
class Attempt:
    id: str
    text: str
    voice: str
    reference: Recording
    you: Recording
    comparison: Comparison
    # the accent's habits in this take, as the Accentometer counts them: every chance
    observations: tuple[habits.Observation, ...] = ()
    # the reference voice's vowel space, to place its vowels as on the vowel chart (each vowel
    # colored by its quality under the pitch line, `vowel_z`), and its vowels on it (their
    # colors); yours are placed with the native voice nearest yours (as on the live chart: a
    # deeper voice has lower resonances throughout, not other vowels)
    profile: live.Profile | None = None
    targets: tuple[live.Target, ...] = ()
    you_profile: live.Profile | None = None

    def to_dict(self) -> dict[str, Any]:
        about = {h.id: h for h in self.comparison.accent.habits}

        def recording(r: Recording, profile: live.Profile | None) -> dict[str, Any]:
            d = r.to_dict()
            if profile:
                d["vowel_z"] = live.vowel_track(r.analysis, profile)
            return d

        return {
            "id": self.id,
            "text": self.text,
            "voice": self.voice,
            "reference": recording(self.reference, self.profile),
            "you": recording(self.you, self.you_profile or self.profile),
            "vowel_targets": [t.to_dict() for t in self.targets if not t.diphthong],
            "comparison": self.comparison.to_dict(),
            "habits": [
                o.to_dict()
                | {
                    "name": about[o.habit].name,
                    "about": about[o.habit].about,
                    "part": about[o.habit].part,
                    "kind": about[o.habit].kind,
                }
                for o in self.observations
            ],
            # the Schwazzle score of this take, overall and per part of the accent
            "scores": habits.scores(self.comparison.accent, self.observations),
            # how far from the native model, one raw distance per dimension (distance.py)
            "distances": distance.measure(self.comparison),
            # and from them to the % native, every step (distance.py, scoring.py)
            **distance.report(self.comparison),
        }


@dataclass(frozen=True)
class LiveSetup:
    """What the live vowel chart needs for one reference voice."""

    reference: live.Profile  # the reference voice's vowel space: live, yours is taken as it
    targets: tuple[live.Target, ...]
    audio: str  # the reference saying the targets' example words
    tolerance: float  # z-score radius around a target that counts as on it

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference.to_dict(),
            "targets": [t.to_dict() for t in self.targets],
            "audio": self.audio,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class LineResult:
    """What one read line of a habits session gave: its attempt, or why it couldn't be
    used."""

    index: int
    attempt: str = ""  # attempt id
    you_audio: str = ""
    ref_audio: str = ""
    recognized: bool = False  # the phone recognizer ran on it
    observations: tuple[habits.Observation, ...] = ()
    error: str = ""

    def to_dict(self, *, observations: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "attempt": self.attempt,
            "you_audio": self.you_audio,
            "ref_audio": self.ref_audio,
            "recognized": self.recognized,
            "error": self.error,
        }
        if observations:
            d["observations"] = [o.to_dict() for o in self.observations]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LineResult":
        return cls(
            int(d["index"]),
            str(d["attempt"]),
            str(d["you_audio"]),
            str(d["ref_audio"]),
            bool(d["recognized"]),
            tuple(habits.Observation.from_dict(o) for o in d.get("observations", [])),
            str(d["error"]),
        )


@dataclass(frozen=True)
class SessionVowels:
    """Every vowel read in a habits session, on the vowel chart: yours placed in the vowel
    space of the panel voice nearest your pitch, the native voice's (the same lines) in its
    own, each vowel's cloud as a circle (live.cluster). The same sentences, read the same way: a
    vowel in running speech sits nearer the middle than in a word said alone (the targets)."""

    tokens: tuple[tuple[int, live.Token], ...]  # (line index, vowel)
    native: tuple[tuple[int, live.Token], ...]
    # at a glance: the stressed vowels both said (not the accent's unstressed-only ones, /ə/),
    # a diphthong where it starts, and your vowel space against the native one as a whole
    glance: tuple[str, ...] = ()
    distortion: live.Distortion | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": [{"line": i, **t.to_dict()} for i, t in self.tokens],
            "native": [{"line": i, **t.to_dict()} for i, t in self.native],
            "yours_clusters": _clusters(self.tokens),
            "native_clusters": _clusters(self.native),
            "glance": list(self.glance),
            "distortion": self.distortion.to_dict() if self.distortion else None,
        }


def _ends(found: Sequence[tuple[int, live.Token]], ipa: str) -> tuple[Any, Any]:
    """The mean start and end of diphthong `ipa` (over those measured with both)."""
    m = np.mean([t.points for _, t in found if t.ipa == ipa and len(t.points) == 2], axis=0)
    return m[0], m[1]


def _start(found: Sequence[tuple[int, live.Token]], ipa: str) -> tuple[float, float]:
    """The mean place of vowel `ipa`, of a diphthong where it starts."""
    m = np.mean([t.points[0] for _, t in found if t.ipa == ipa], axis=0)
    return float(m[0]), float(m[1])


def _clusters(found: Sequence[tuple[int, live.Token]]) -> dict[str, list[dict[str, Any]]]:
    """Each vowel's circle (a diphthong's at its onset and at its offset), if it has 3 or
    more."""
    out = {}
    for ipa in dict.fromkeys(t.ipa for _, t in found):
        pts = [t.points for _, t in found if t.ipa == ipa]
        size = max(len(p) for p in pts)
        same = np.array([p for p in pts if len(p) == size])
        circles = [live.cluster(same[:, k]) for k in range(size)]
        if all(circles):
            out[ipa] = [c.to_dict() for c in circles if c]
    return out


@dataclass(frozen=True)
class HabitsSession:
    """A habits session and where the evidence stands on each habit, most likely yours
    first."""

    id: str
    voice: str
    mergers: tuple[str, ...]
    plan: tuple[habits.Line, ...]
    started: float  # time.time()
    length: int  # lines in a session at most
    lines: tuple[LineResult, ...]  # the lines analyzed so far, in reading order
    standings: tuple[habits.Standing, ...]
    confidence: float  # how sure, to decide a habit

    @property
    def finished(self) -> bool:
        """Every habit seen decided, or the last line read."""
        return self.progress == 100

    @property
    def progress(self) -> int:
        """How far the session is, in percent: the share of lines read, or of habits
        decided if that is more."""
        decided = sum(s.state in habits.DECIDED for s in self.standings) / len(self.standings)
        return math.floor(100 * min(1, max(decided, len(self.lines) / self.length)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "voice": self.voice,
            "mergers": list(self.mergers),
            "plan": [line.to_dict() for line in self.plan],
            "started": round(self.started, 1),
            "progress": self.progress,
            "lines": [line.to_dict(observations=False) for line in self.lines],
            "habits": [s.to_dict() for s in self.standings],
            "finished": self.finished,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class HabitEffect:
    """How much one habit costs you on the accent score: the score's change when it is
    corrected in lines where it showed.

    method: "resynthesis" (your recording with the habit corrected where it showed, against
    the plain resynthesis) or "muting" (the words where it showed replaced by silence, against
    the same number of your other words muted: how much more those words pull the score down
    than your others; rougher). gain: the change in a line where it shows (`per_line`) times
    the share of lines it shows in: what correcting it everywhere would be worth on average.
    """

    habit: Habit
    state: str
    method: str
    gain: float
    per_line: float
    share: float  # of the lines where it had a chance, those where it showed
    lines: int  # lines measured
    plain: str = ""  # resynthesis: one measured line, as it was and corrected
    fixed: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "habit": self.habit.to_dict(),
            "state": self.state,
            "method": self.method,
            "gain": round(self.gain, 3),
            "per_line": round(self.per_line, 3),
            "share": round(self.share, 3),
            "lines": self.lines,
            "plain": self.plain,
            "fixed": self.fixed,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], accent: Accent) -> "HabitEffect":
        habit = next(h for h in accent.habits if h.id == d["habit"]["id"])
        return cls(
            habit,
            str(d["state"]),
            str(d["method"]),
            float(d["gain"]),
            float(d["per_line"]),
            float(d["share"]),
            int(d["lines"]),
            str(d["plain"]),
            str(d["fixed"]),
        )


@dataclass(frozen=True)
class Diagnosis:
    """A habits session's accent score, and which habits move it most."""

    target: str  # the accent aimed for, e.g. "American"
    you: float  # its probability, averaged over your lines
    reference: float  # the same for the native voice saying the same lines
    accents: tuple[tuple[str, float], ...]  # the accents heard in you, most likely first
    lines: tuple[int, ...]  # the lines scored
    effects: tuple[HabitEffect, ...]  # biggest gain first

    def to_dict(self) -> dict[str, Any]:
        ref = self.reference
        return {
            "target": self.target,
            "you": round(self.you, 3),
            "reference": round(ref, 3),
            "accents": [[a, round(p, 3)] for a, p in self.accents],
            "lines": list(self.lines),
            "effects": [e.to_dict() | {"points": score.points(e.gain, ref)} for e in self.effects],
            "score": score.points(self.you, ref, cap=True),  # the native voice: 100
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], accent: Accent) -> "Diagnosis":
        return cls(
            str(d["target"]),
            float(d["you"]),
            float(d["reference"]),
            tuple((str(a), float(p)) for a, p in d["accents"]),
            tuple(int(i) for i in d["lines"]),
            tuple(e for e in (_effect(x, accent) for x in d["effects"]) if e is not None),
        )


def _effect(d: dict[str, Any], accent: Accent) -> HabitEffect | None:
    try:
        return HabitEffect.from_dict(d, accent)
    except StopIteration:  # a habit no longer in the accent's list
        return None


# The diagnosis scores at most this many of a session's lines (the latest), and measures each
# habit on at most EFFECT_LINES of the lines where it showed most; it needs MIN_DIAGNOSIS
# lines analyzed.
DIAGNOSIS_LINES, EFFECT_LINES, MIN_DIAGNOSIS = 20, 3, 3
TOP_ACCENTS = 4

_ORDER = {"found": 0, "occasional": 1, "checking": 2, "waiting": 3, "cleared": 4, "unavailable": 5}
_ORDER["unreliable"] = 6
# A habits session's plan starts with FIRST_LINES and grows as you read (habits_more), up
# to PLAN_LINES, more than anyone reads in one.
FIRST_LINES, PLAN_LINES = 6, 120
SENTENCE_WORDS = 3  # an attempt of this many words or more counts as a sentence, for habits


class Practice:
    def __init__(
        self,
        data_dir: Path,
        accent: Accent,
        *,
        synthesize: Synthesize = _synthesize,
        align: Align = _align,
        recognize: Recognize | None = _recognize,
        probability: score.Probability | None = None,
        accents: score.Distribution | None = None,
        pronunciations: habits.Pronunciations | None = None,
    ) -> None:
        """`pronunciations`: of the habits session's words, to choose lines; by default
        from the aligner's dictionary."""
        self.data_dir = data_dir.resolve()
        self._pronunciations = pronunciations
        self.accent = accent
        self._synthesize = synthesize
        self._align = align
        self._recognize = recognize if accent.recognizer else None
        if probability is None and accent.scorer:
            probability = score.classifier(accent.scorer.model, accent.scorer.target)
        self._probability = probability
        if accents is None and accent.scorer:
            accents = score.distribution(accent.scorer.model)
        self._accents = accents
        self._locks: dict[str, threading.Lock] = {}
        self._live: dict[str, LiveSetup] = {}
        self._places: dict[str, tuple[live.Profile, dict[str, live.Points]]] = {}
        self._targets: dict[str, live.Points] | None = None
        self._locks_lock = threading.Lock()
        # native references measured once: every take of a text compares with the same ones
        self._references: OrderedDict[str, Recording] = OrderedDict()

    def reference(self, text: str, voice: str | None = None) -> Recording:
        """The native reference for `text`: synthesized, aligned and measured once, then
        read from the cache."""
        text, voice = self._check(text, voice)
        key = self._key(text, voice)
        folder = self.data_dir / "refs" / key
        wav, textgrid = folder / "ref.wav", folder / "ref.TextGrid"
        with self._lock(key):
            if key in self._references:
                self._references.move_to_end(key)
                return self._references[key]
            if not textgrid.exists():
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp:
                    raw = Path(tmp, "tts.wav")
                    self._synthesize(text, raw, voice, self.accent.tts_lang)
                    audio.to_wav(raw, wav)
                self._align(wav, text, textgrid, self.accent)
            recording = self._recording(wav, read_textgrid(textgrid))
            self._references[key] = recording
            if len(self._references) > KEPT_REFERENCES:
                self._references.popitem(last=False)
            return recording

    def attempt(
        self, text: str, upload: Path, voice: str | None = None, mergers: Iterable[str] = ()
    ) -> Attempt:
        """Measure a recording of `text` (any audio format) and compare it with the
        reference. `mergers`: ids of the accent's mergers to treat as one sound."""
        text, voice = self._check(text, voice)
        self.accent.with_mergers(mergers)  # an unknown merger fails here, before any work
        ref = self.reference(text, voice)
        key = self._key(text, voice)
        attempt_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        folder = self.data_dir / "attempts" / key / attempt_id
        folder.mkdir(parents=True)
        kept = folder / f"upload{upload.suffix.lower()}"
        shutil.copyfile(upload, kept)
        wav = folder / "you.wav"
        audio.to_wav(kept, wav)
        _check_speech(wav, text)
        try:
            alignment = self._align(wav, text, folder / "you.TextGrid", self.accent)
        except AlignerMissing:
            raise
        except UnknownWordsError as e:
            raise AttemptError(
                "UNKNOWN-WORDS",
                f"I don't know how to pronounce: {', '.join(e.words)}. Check the spelling, "
                "or try other words.",
            ) from e
        except AlignmentError as e:
            raise AttemptError(
                "NO-MATCH",
                "I couldn't match your recording to the words. Say the whole text, clearly "
                "and in order, somewhere quiet, then try again.",
            ) from e
        return self._judge(folder, text, voice, sorted(set(mergers)), ref, alignment)

    def today(self, sound: str | None, seed: str) -> today_.Material:
        """Words and phrases to practice `sound` (an IPA symbol; None: phrases only) today."""
        return today_.material(
            self.accent, dictionary_variants(self.accent.aligner.dictionary), sound, seed
        )

    def duel(self, sound: str, other: str, seed: str) -> today_.Duel:
        """A duel between `sound` (IPA) and `other`, the one you say instead: words to
        confirm the habit, then minimal pairs."""
        return today_.duel(
            self.accent, dictionary_variants(self.accent.aligner.dictionary), sound, other, seed
        )

    def native_check(
        self, text: str, voice: str | None = None, mergers: Iterable[str] = ()
    ) -> Attempt:
        """Another native voice saying `text`, judged against the reference exactly as your
        take is: how the native fares on every score (a native is never perfect: voices
        differ, and so do measurements). The other voice: the panel's nearest in pitch to the
        reference. Its own attempt id, the same each time for this text and voice."""
        text, voice = self._check(text, voice)
        mergers = sorted(set(mergers))
        ref = self.reference(text, voice)
        taken = {voice, *self._melody_voices(voice)}  # it would be judged against itself
        others = {v: p for v, p in self.profiles().items() if v not in taken}
        f0 = ref.analysis.median_f0
        other = live.nearest_voice(others, f0) if f0 else next(iter(others))
        key = self._key(text, voice)
        tag = hashlib.sha256(f"{key}\n{other}".encode()).hexdigest()[:6]
        folder = self.data_dir / "attempts" / key / f"00000000-000000-{tag}"
        theirs = self.reference(text, other)
        with self._lock(f"native-{key}-{other}"):
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "you.wav").exists():
                shutil.copyfile(self.file(theirs.audio), folder / "you.wav")
            textgrid = folder / "you.TextGrid"
            alignment = (
                read_textgrid(textgrid)
                if textgrid.exists()
                else self._align(folder / "you.wav", text, textgrid, self.accent)
            )
            return self._judge(folder, text, other, mergers, ref, alignment)

    def reanalyze(self, attempt_id: str) -> Attempt:
        """Attempt `attempt_id` measured and judged again by the current code (after an
        update), from its saved recording, alignment and phone recognition."""
        folder = self._attempt_folder(attempt_id)
        saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        text, voice, mergers = saved["text"], saved["voice"], saved.get("mergers", [])
        alignment = read_textgrid(folder / "you.TextGrid")
        return self._judge(folder, text, voice, mergers, self.reference(text, voice), alignment)

    def _judge(
        self,
        folder: Path,
        text: str,
        voice: str,
        mergers: list[str],
        ref: Recording,
        alignment: Alignment,
    ) -> Attempt:
        """Measure the aligned recording in attempt `folder`, compare it with the reference
        and count the habits in it; saved as result.json."""
        accent = self.accent.with_mergers(mergers)
        wav = folder / "you.wav"
        ref_heard = self._heard(
            self.file(ref.audio), self.file(ref.audio).with_suffix(".heard.npz")
        )
        # the recognizer listens while your recording is measured: neither needs the other
        with ThreadPoolExecutor(max_workers=1) as pool:
            listening = (
                pool.submit(self._heard, wav, folder / "you.heard.npz")
                if ref_heard is not None
                else None
            )
            you = self._recording(wav, alignment)
            you_heard = listening.result() if listening else None
        heard = (ref_heard, you_heard) if ref_heard is not None and you_heard is not None else None
        if heard and len(heard[1].heard) > (
            MAX_SOUNDS_RATIO * len(heard[0].heard) + MAX_SOUNDS_MARGIN
        ):
            raise AttemptError(
                "TOO-MUCH-SPEECH", f"That was more than the text. Say just: “{text}”."
            )
        setup = self.live_setup(voice) if self.accent.calibration else None
        yours = None
        if setup and you.analysis.median_f0:
            yours = self.nearest_profile(you.analysis.median_f0)
            ref = replace(ref, analysis=live.place(ref.analysis, setup.reference))
            you = replace(you, analysis=live.place(you.analysis, yours))
        natives = [self.reference(text, v).analysis for v in self._melody_voices(voice)]
        comparison = compare(ref.analysis, you.analysis, accent, heard, natives)
        # a few words are read as a list of words; more, as a sentence
        line = habits.Line("sentence" if len(text.split()) >= SENTENCE_WORDS else "words", text)
        found = habits.observe(accent.habits, line, comparison, ref.analysis, you.analysis, accent)
        result = Attempt(
            folder.name, text, voice, ref, you, comparison, tuple(found),
            setup.reference if setup else None, setup.targets if setup else (), yours,
        )  # fmt: skip
        saved = result.to_dict() | {"mergers": mergers}
        (folder / "result.json").write_text(json.dumps(saved), encoding="utf-8")
        return result

    def corrected(self, attempt_id: str, fixes: list[str]) -> str:
        """Your recording from attempt `attempt_id` with `fixes` (see resynth.FIXES) applied;
        made once, then cached. Returns its path relative to the data folder."""
        fixes = sorted(set(fixes))
        if unknown := set(fixes) - set(resynth.FIXES):
            raise ValueError(f"unknown correction: {', '.join(sorted(unknown))}")
        folder = self._attempt_folder(attempt_id)
        return self._resynthesis(folder, f"corrected-{'+'.join(fixes) or 'none'}", fixes)

    def _resynthesis(
        self, folder: Path, name: str, fixes: Iterable[str], spans: resynth.Spans | None = None
    ) -> str:
        """`folder`'s recording with `fixes` (within `spans`), saved once as `name`.wav."""
        dst = folder / f"{name}.wav"
        with self._lock(folder.name):
            if not dst.exists():
                saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                ref = self.reference(saved["text"], saved["voice"]).analysis
                wav = folder / "you.wav"
                you = analyze(wav, read_textgrid(folder / "you.TextGrid"), accent=self.accent)
                norms = None
                if self.accent.calibration and you.median_f0:  # as the attempt was judged
                    yours = self.nearest_profile(you.median_f0)
                    ref = live.place(ref, self.live_setup(saved["voice"]).reference)
                    you, norms = live.place(you, yours), (yours.mean, yours.sd)
                comparison = compare(ref, you, self.accent)
                part = dst.with_suffix(".part.wav")
                resynth.correct(wav, you, ref, comparison, fixes, part, spans, norms)
                part.rename(dst)
        return str(dst.relative_to(self.data_dir))

    def spectrum(self, attempt_id: str, who: str, start: float, end: float) -> spectrum.Slice:
        """Spectral slice (FFT and LPC envelope) at the middle of [start, end] in the
        reference ("ref") or your recording ("you") of an attempt."""
        if who not in ("ref", "you"):
            raise ValueError("who must be 'ref' or 'you'")
        if not 0 <= start < end or end - start > 2:
            raise ValueError("choose a stretch of up to 2 seconds")
        folder = self._attempt_folder(attempt_id)
        saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        side = saved["reference" if who == "ref" else "you"]
        ceiling = float(side["analysis"]["settings"]["formant_ceiling"])
        return spectrum.spectral_slice(self.file(side["audio"]), start, end, ceiling=ceiling)

    def spectrograms(self, attempt_id: str, who: str) -> dict[str, Spectrogram]:
        """The reference's ("ref") or your recording's ("you") spectrograms in an attempt, on a
        log frequency scale up to the formant ceiling: "wide" shows the formants as dark bands,
        "narrow" the harmonics (the pitch line must lie on the lowest)."""
        if who not in ("ref", "you"):
            raise ValueError("who must be 'ref' or 'you'")
        folder = self._attempt_folder(attempt_id)
        saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        side = saved["reference" if who == "ref" else "you"]
        ceiling = float(side["analysis"]["settings"]["formant_ceiling"])
        wav = self.file(side["audio"])
        return {
            name: spectrum.spectrogram(wav, top=ceiling, window=window, bottom=spectrum.LOG_BOTTOM)
            for name, window in (("wide", spectrum.WIDE), ("narrow", spectrum.NARROW))
        }

    def live_setup(self, voice: str | None = None) -> LiveSetup:
        """The vowel targets for live practice, where the panel voices agree (`targets`), with
        `voice`'s vowel space and its recording of the vowels' example words."""
        if not self.accent.calibration:
            raise ValueError("live practice isn't set up for this accent")
        _, voice = self._check(self.accent.calibration, voice)
        if voice not in self._live:
            examples = self.reference(live.examples_text(self.accent), voice)
            self._live[voice] = LiveSetup(
                self.vowel_places(voice)[0],
                live.targets(examples.analysis, self.targets(), self.accent),
                examples.audio,
                live.ON_TARGET,
            )
        return self._live[voice]

    def vowel_places(self, voice: str) -> tuple[live.Profile, dict[str, live.Points]]:
        """A reference voice's vowel space, and where it says each vowel in it: from its
        recordings of the calibration words in a few orders and of the words of each vowel not
        among them, which are cached like any other."""
        if voice not in self._places:
            takes = [self.reference(t, voice).analysis for t in live.calibration_takes(self.accent)]
            profile = live.Profile.of(takes[0])
            done = live.calibrated(takes, self.accent)
            words = {
                v.ipa: self.reference(", ".join(v.target_words), voice).analysis
                for v in dict.fromkeys(p for p in self.accent.phones.values() if p.vowel)
                if v.target_words and v.ipa not in done
            }
            self._places[voice] = (profile, live.vowel_places(takes, words, self.accent, profile))
        return self._places[voice]

    def targets(self) -> dict[str, live.Points]:
        """Each vowel where the panel voices agree to put it (live.consensus)."""
        if self._targets is None:
            apart = [[self.accent.phone(p).ipa for p in m.phones] for m in self.accent.mergers]
            places = [self.vowel_places(v)[1] for v in self.accent.panel]
            self._targets = live.consensus(places, apart)
        return self._targets

    def _melody_voices(self, voice: str) -> list[str]:
        """The voices whose melody yours is compared with besides `voice`'s."""
        return [v for v in self.accent.melody_voices if v != voice and v in self.accent.panel]

    def profiles(self) -> dict[str, live.Profile]:
        """Every panel voice's vowel space, to place a voice with the one nearest it."""
        return {v: self.vowel_places(v)[0] for v in self.accent.panel}

    def nearest_profile(self, f0: float) -> live.Profile:
        """The vowel space of the panel voice whose pitch is nearest `f0` (Hz)."""
        profiles = self.profiles()
        return profiles[live.nearest_voice(profiles, f0)]

    def voice_to_hear(self, f0: float) -> str:
        """The voice to listen to whose pitch is nearest `f0` (Hz)."""
        profiles = self.profiles()
        return live.nearest_voice({v: profiles[v] for v in self.accent.voices}, f0)

    def word_vowel(
        self, upload: Path, ipa: str, voice: str | None = None
    ) -> tuple[tuple[float, float], ...]:
        """One recorded try at a vowel's example word: the aligner finds the word's sounds,
        and the vowel `ipa` is measured over its span, as the targets are, in the z-scores of
        the panel voice nearest yours. Empty if it couldn't be measured."""
        setup = self.live_setup(voice)
        target = next((t for t in setup.targets if t.ipa == ipa), None)
        if target is None:
            raise ValueError(f"no target vowel {ipa!r}")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp, "try.wav")
            audio.to_wav(upload, wav)
            _check_speech(wav, target.example)
            try:
                alignment = self._align(wav, target.example, Path(tmp, "try.TextGrid"), self.accent)
            except AlignerMissing:
                raise
            except AlignmentError as e:
                raise AttemptError(
                    "WORD-NOT-FOUND", f"I couldn't find “{target.example}” in that. Try again."
                ) from e
            analysis = analyze(wav, alignment, accent=self.accent)
        if analysis.median_f0 is None:
            return ()
        return live.word_vowel(analysis, self.accent, self.nearest_profile(analysis.median_f0), ipa)

    def accent_score(self, attempt_id: str, quick: bool = False) -> score.AccentScore:
        """How much the accent classifier hears the target accent in an attempt, in the
        reference saying the same text, and what changes it (see score.py). Takes a minute;
        `quick`: without what changes it, a second or two. Made once, then read from the
        attempt's folder."""
        if self._probability is None or self.accent.scorer is None:
            raise ValueError("there is no accent classifier for this accent")
        p = self._probability
        folder = self._attempt_folder(attempt_id)
        cached, cached_quick = folder / "score.json", folder / "score-quick.json"
        with self._lock(attempt_id + ":score"):
            for f in (cached, *([cached_quick] if quick else [])):
                if f.exists():
                    return score.AccentScore.from_dict(json.loads(f.read_text("utf-8")))
            saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            x = score.samples(folder / "you.wav")
            you = p(x)
            ref = self._reference_score(saved["text"], saved["voice"])
            heard: tuple[tuple[str, float], ...] = ()
            if self._accents is not None:
                d = self._accents_of(folder / "you.wav")
                heard = tuple(sorted(d.items(), key=lambda kv: -kv[1])[:TOP_ACCENTS])
            result = score.AccentScore(
                self.accent.scorer.target,
                you,
                ref,
                ()
                if quick
                else score.word_effects(x, read_textgrid(folder / "you.TextGrid"), you, p),
                heard,
            )
            stored = result.to_dict()
            (cached_quick if quick else cached).write_text(json.dumps(stored), encoding="utf-8")
            # as stored (rounded), so that it reads the same now as from the cache later
            result = score.AccentScore.from_dict(stored)
        return result

    def _reference_score(self, text: str, voice: str) -> float:
        assert self._probability is not None
        rec = self.reference(text, voice)
        wav = self.file(rec.audio)
        cached = wav.with_suffix(".score.json")
        if not cached.exists():
            cached.write_text(json.dumps(self._probability(score.samples(wav))), "utf-8")
        return float(json.loads(cached.read_text("utf-8")))

    def habits_start(
        self,
        voice: str | None = None,
        mergers: Iterable[str] = (),
        seed: int | None = None,
        confidence: float | None = None,
    ) -> HabitsSession:
        """A new habits session: its first lines to read, and every habit waiting for its
        first chance. `confidence`: how sure to be before deciding a habit (default: the
        accent's)."""
        _, voice = self._check("x", voice)
        if confidence is not None and not 0.5 <= confidence < 1:
            raise ValueError("confidence must be between 0.5 and 1")
        mergers = tuple(m.id for m in self.accent.with_mergers(mergers).merged)
        session_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        folder = self.data_dir / "habits" / session_id
        folder.mkdir(parents=True)
        saved = {
            "voice": voice,
            "mergers": list(mergers),
            "plan": [],
            "started": time.time(),
            "confidence": confidence,
            "seed": session_id if seed is None else seed,
        }
        (folder / "session.json").write_text(json.dumps(saved), encoding="utf-8")
        return self.habits_more(session_id, FIRST_LINES)

    def habits_more(self, session_id: str, upto: int) -> HabitsSession:
        """Make the plan of a habits session at least `upto` lines long (at most
        PLAN_LINES): the new lines give chances to the habits the evidence so far leaves
        undecided (habits.extend). Lines already planned never change."""
        folder = self._session_folder(session_id)
        with self._lock(f"habits-{session_id}"):
            status = self.habits_status(session_id)
            n = min(upto, PLAN_LINES) - len(status.plan)
            if n > 0:
                saved = json.loads((folder / "session.json").read_text(encoding="utf-8"))
                rng = random.Random(f"{saved['seed']}-{len(status.plan)}")
                if self._pronunciations is None:
                    self._pronunciations = dictionary_pronunciations(self.accent.aligner.dictionary)
                more = habits.extend(
                    self.accent, status.plan, rng, n, status.standings, self._pronunciations
                )
                saved["plan"] += [line.to_dict() for line in more]
                part = folder / "session.part"
                part.write_text(json.dumps(saved), encoding="utf-8")
                part.replace(folder / "session.json")
        return self.habits_status(session_id)

    def habits_line(self, session_id: str, index: int, upload: Path) -> HabitsSession:
        """Analyze your reading of line `index` of a habits session (any audio format) and
        add what it shows to the evidence. A recording the analysis can't use is kept as an
        error on that line, not raised: the session goes on with the next."""
        folder = self._session_folder(session_id)
        saved = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        if not 0 <= index < len(saved["plan"]):
            raise ValueError("there is no such line in this session")
        line = habits.Line(**saved["plan"][index])
        try:
            attempt = self.attempt(line.text, upload, saved["voice"], saved["mergers"])
        except AttemptError as e:
            result = LineResult(index, error=str(e))
        else:
            c = attempt.comparison
            found = habits.observe(
                self.accent.habits, line, c, attempt.reference.analysis, attempt.you.analysis,
                c.accent,
            )  # fmt: skip
            result = LineResult(
                index,
                attempt.id,
                attempt.you.audio,
                attempt.reference.audio,
                any(p.heard is not None for p in c.pairs),
                tuple(found),
            )
        target = folder / f"line-{index}.json"
        part = target.with_suffix(".part")
        part.write_text(json.dumps(result.to_dict()), encoding="utf-8")
        part.replace(target)
        return self.habits_status(session_id)

    def habits_vowels(self, session_id: str) -> SessionVowels:
        """Every vowel read so far in a habits session, yours and the native voice's on the
        same lines, on the vowel chart (SessionVowels)."""
        status = self.habits_status(session_id)
        read = []
        for r in status.lines:
            if r.attempt and not r.error:
                folder = self._attempt_folder(r.attempt)
                saved = json.loads((folder / "result.json").read_text("utf-8"))
                read.append((r.index, saved))

        def phones(saved: dict[str, Any], who: str) -> list[Phone]:
            return [Phone.of_row(row) for row in saved[who]["analysis"]["phones"]]

        # both speakers through the same steps: each one's vowels scaled for the length of
        # its vocal tract against the native voice's on the same lines (the native voice's
        # own factor is 1), then placed in the native voice's vowel space
        space = self.vowel_places(status.voice)[0]
        said = {who: [(i, phones(x, who)) for i, x in read] for who in ("you", "reference")}
        vowels = {
            who: [
                p for _, ps in lines for p in ps if p.formants and self.accent.phone(p.phone).vowel
            ]
            for who, lines in said.items()
        }
        if not all(vowels.values()):
            return SessionVowels((), ())

        def placed(who: str) -> tuple[tuple[int, live.Token], ...]:
            profile = live.scaled(space, vowels[who], vowels["reference"])
            return tuple(
                (i, t) for i, ps in said[who] for t in live.tokens(ps, self.accent, profile)
            )

        mine, theirs = placed("you"), placed("reference")
        mark = self.accent.stress_marks[:1]
        unstressed = {p.ipa for k, p in self.accent.phones.items() if mark and k.endswith(mark)}
        both = {t.ipa for _, t in mine} & {t.ipa for _, t in theirs}
        # a diphthong that moves from one vowel to another (/aj/ of "price") has no one place;
        # one that moves less than a target's radius (/ij/ of "fleece") counts where it starts
        moves = {
            t.ipa
            for _, t in theirs
            if len(t.points) > 1
            and np.linalg.norm(np.subtract(*_ends(theirs, t.ipa))) >= live.ON_TARGET
        }
        glance = tuple(
            ipa
            for ipa in dict.fromkeys(p.ipa for p in self.accent.phones.values() if p.vowel)
            if ipa in both and ipa not in unstressed and ipa not in moves
        )
        shape = live.distortion(
            [_start(theirs, v) for v in glance], [_start(mine, v) for v in glance]
        )
        return SessionVowels(mine, theirs, glance, shape)

    def habits_status(self, session_id: str) -> HabitsSession:
        """Where the evidence of a habits session stands now."""
        folder = self._session_folder(session_id)
        saved = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        lines = sorted(
            (
                LineResult.from_dict(json.loads(f.read_text(encoding="utf-8")))
                for f in folder.glob("line-*.json")
            ),
            key=lambda r: r.index,
        )
        seen: dict[str, list[tuple[int, habits.Observation]]] = {}
        for r in lines:
            for o in r.observations:
                seen.setdefault(o.habit, []).append((r.index, o))
        session = self.accent.session
        assert session is not None
        confidence = float(saved.get("confidence") or session.confidence)
        recognized = any(r.recognized for r in lines) or (self._recognize is not None and not lines)
        standings = [
            habits.judge(
                h,
                seen.get(h.id, []),
                confidence=confidence,
                min_items=session.min_items,
                recognized=recognized,
                progress=len(lines) / session.lines,
            )
            for h in self.accent.habits
        ]
        standings.sort(key=lambda s: (_ORDER[s.state], -s.p))
        return HabitsSession(
            session_id,
            saved["voice"],
            tuple(saved["mergers"]),
            tuple(habits.Line(**x) for x in saved["plan"]),
            float(saved["started"]),
            session.lines,
            tuple(lines),
            tuple(standings),
            confidence,
        )

    def habits_diagnosis(self, session_id: str) -> Diagnosis:
        """The accent score of a habits session (the classifier on its latest lines, and on
        the native voice saying them), and how much each habit seen so far costs on it: the
        habits are corrected one at a time and the lines scored again (see HabitEffect).
        Takes a minute or two; kept until more lines are analyzed."""
        if self._accents is None or self.accent.scorer is None:
            raise ValueError("there is no accent classifier for this accent")
        status = self.habits_status(session_id)
        lines = [r for r in status.lines if not r.error][-DIAGNOSIS_LINES:]
        if len(lines) < MIN_DIAGNOSIS:
            raise ValueError(f"read at least {MIN_DIAGNOSIS} lines first")
        folder = self._session_folder(session_id)
        cached = folder / "diagnosis.json"
        indices = tuple(r.index for r in lines)
        with self._lock(session_id + ":diagnosis"):
            if cached.exists():
                old = Diagnosis.from_dict(json.loads(cached.read_text("utf-8")), self.accent)
                if old.lines == indices:
                    return old
            result = self._diagnose(status, lines)
            stored = result.to_dict()
            cached.write_text(json.dumps(stored), encoding="utf-8")
            result = Diagnosis.from_dict(stored, self.accent)  # as stored, as above
        return result

    def _diagnose(self, status: HabitsSession, lines: list[LineResult]) -> Diagnosis:
        assert self.accent.scorer is not None
        target = self.accent.scorer.target
        yours = [self._accents_of(self.file(r.you_audio)) for r in lines]
        native = [self._accents_of(self.file(r.ref_audio)) for r in lines]
        labels = sorted({k for d in yours for k in d})
        mean = {k: float(np.mean([d.get(k, 0.0) for d in yours])) for k in labels}
        heard = sorted(mean.items(), key=lambda kv: -kv[1])[:TOP_ACCENTS]
        effects = []
        for standing in status.standings:
            if standing.state not in ("found", "occasional", "checking") or not standing.hits:
                continue
            effect = self._habit_effect(standing, lines, target)
            if effect is not None:
                effects.append(effect)
        effects.sort(key=lambda e: -e.gain)
        return Diagnosis(
            target,
            mean.get(target, 0.0),
            float(np.mean([d.get(target, 0.0) for d in native])),
            tuple(heard),
            tuple(r.index for r in lines),
            tuple(effects),
        )

    def _habit_effect(
        self, standing: habits.Standing, lines: list[LineResult], target: str
    ) -> HabitEffect | None:
        h = standing.habit
        chances = {r.index: [o for o in r.observations if o.habit == h.id] for r in lines}
        chances = {i: os for i, os in chances.items() if os}
        hit_lines = [r for r in lines if any(o.hit for o in chances.get(r.index, []))]
        if not hit_lines:
            return None
        hit_lines.sort(key=lambda r: -sum(o.hit for o in chances[r.index]))
        method = "resynthesis" if h.kind in habits.CORRECTIONS else "muting"
        gains: list[float] = []
        plain = fixed = ""
        for r in hit_lines[:EFFECT_LINES]:
            hits = [o for o in chances[r.index] if o.hit]
            folder = self._attempt_folder(r.attempt)
            if method == "resynthesis":
                whole = h.kind in habits.WHOLE_LINE
                spans = None if whole else [o.you_time for o in hits if o.you_time]
                base = self._resynthesis(folder, "corrected-none", [])
                better = self._resynthesis(
                    folder, f"habit-{h.id}", habits.CORRECTIONS[h.kind], spans
                )
                before = self._accents_of(self.file(base)).get(target, 0.0)
                after = self._accents_of(self.file(better)).get(target, 0.0)
                gains.append(after - before)
                plain, fixed = plain or base, fixed or better
            else:
                gain = self._muting_gain(folder, hits, target)
                if gain is not None:
                    gains.append(gain)
        if not gains:
            return None
        share = len(hit_lines) / len(chances)
        per_line = float(np.mean(gains))
        return HabitEffect(
            h, standing.state, method, per_line * share, per_line, share, len(gains), plain, fixed
        )

    def _muting_gain(
        self, folder: Path, hits: list[habits.Observation], target: str
    ) -> float | None:
        """The score with the words where a habit showed muted, minus the score with as
        many of your other words muted (the most similar in length)."""
        assert self._accents is not None
        words = read_textgrid(folder / "you.TextGrid").words
        times = [o.you_time for o in hits if o.you_time]
        hit = [w for w in words if any(w.start <= (a + b) / 2 < w.end for a, b in times)]
        others = [w for w in words if w not in hit]
        if not hit or len(others) < len(hit):
            return None
        length = float(np.mean([w.end - w.start for w in hit]))
        others.sort(key=lambda w: abs(w.end - w.start - length))
        x = score.samples(folder / "you.wav")
        muted = self._classify(score.mute(x, [(w.start, w.end) for w in hit])).get(target, 0.0)
        control = others[: len(hit)]
        baseline = self._classify(score.mute(x, [(w.start, w.end) for w in control]))
        return muted - baseline.get(target, 0.0)

    def _classify(self, x: np.ndarray) -> dict[str, float]:
        """The accent classifier on samples `x`; if it can't run, an error the user can read
        (details in the log)."""
        assert self._accents is not None
        try:
            return self._accents(x)
        except Exception as e:
            log.exception("accent classifier failed")
            raise ValueError(
                "The accent classifier couldn't run on this server, so there is no score. "
                "The details are in the server log."
            ) from e

    def _accents_of(self, wav: Path) -> dict[str, float]:
        """The accent classifier on `wav`, cached next to it."""
        assert self._accents is not None
        cached = wav.with_suffix(".accents.json")
        if cached.exists():
            return {str(k): float(v) for k, v in json.loads(cached.read_text("utf-8")).items()}
        result = self._classify(score.samples(wav))
        cached.write_text(json.dumps(result), encoding="utf-8")
        return result

    def _session_folder(self, session_id: str) -> Path:
        folder = self.data_dir / "habits" / session_id
        if not _ATTEMPT_ID.match(session_id) or not (folder / "session.json").is_file():
            raise UnknownSession(session_id)
        return folder

    def saved(self, attempt_id: str) -> dict[str, Any]:
        """Attempt `attempt_id` as it was saved (result.json), with its scores."""
        folder = self._attempt_folder(attempt_id)
        d: dict[str, Any] = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if "scores" not in d:  # saved before scores were kept
            seen = [habits.Observation.from_dict(o) for o in d.get("habits", [])]
            d["scores"] = habits.scores(self.accent, seen)
        return d

    def _attempt_folder(self, attempt_id: str) -> Path:
        found = (
            list((self.data_dir / "attempts").glob(f"*/{attempt_id}/result.json"))
            if _ATTEMPT_ID.match(attempt_id)
            else []
        )
        if not found:
            raise UnknownAttempt(attempt_id)
        return found[0].parent

    def file(self, relative: str) -> Path:
        """A file under the data folder, for serving; refuses anything outside it."""
        path = (self.data_dir / relative).resolve()
        if not path.is_relative_to(self.data_dir) or not path.is_file():
            raise FileNotFoundError(relative)
        return path

    def _heard(self, wav: Path, cache: Path) -> Recognition | None:
        """Phones the recognizer hears in `wav`, cached in `cache`. None if there is no
        recognizer or it failed: the rest of the analysis goes on without it."""
        if self._recognize is None:
            return None
        assert self.accent.recognizer is not None
        if cache.exists():
            kept = recognize.read(cache)
            if kept.model == self.accent.recognizer.model:
                return kept
        try:
            heard = self._recognize(wav, self.accent)
        except Exception:
            log.exception("phone recognition failed on %s", wav)
            return None
        recognize.write(heard, cache)
        return heard

    def _recording(self, wav: Path, alignment: Alignment) -> Recording:
        analysis = analyze(wav, alignment, accent=self.accent)
        return Recording(str(wav.relative_to(self.data_dir)), analysis)

    def _check(self, text: str, voice: str | None) -> tuple[str, str]:
        text = " ".join(text.split())
        if not text:
            raise ValueError("say something: the text is empty")
        if len(text) > MAX_TEXT:
            raise ValueError(f"text too long ({len(text)} characters; at most {MAX_TEXT})")
        voice = voice or self.accent.default_voice
        if voice not in self.accent.panel:
            raise ValueError(f"unknown voice {voice!r}")
        return text, voice

    def _key(self, text: str, voice: str) -> str:
        raw = f"{self.accent.code}\n{voice}\n{text}".encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def _lock(self, key: str) -> threading.Lock:
        with self._locks_lock:
            return self._locks.setdefault(key, threading.Lock())


def _check_speech(wav: Path, text: str) -> None:
    """Refuse a recording with far too little speech for `text`, in words the user can act
    on, instead of letting the aligner fail on it."""
    heard, words, q = speech_time(wav), len(text.split()), quality(wav)
    if q.clipped > MAX_CLIPPED:
        raise AttemptError(
            "CLIPPED",
            "That was too loud for the microphone, so it came out distorted. Hold the phone "
            "a little further away, or speak a little softer, and record again.",
        )
    if NO_VOICE_SNR <= q.snr < MIN_SNR:
        raise AttemptError(
            "TOO-NOISY",
            "I could hardly hear your voice over the background noise, so I can't measure "
            "your accent reliably. Find somewhere quieter, or hold the phone closer, and "
            "record again.",
        )
    if heard < 0.15:
        raise AttemptError(
            "NO-SPEECH",
            "I couldn't hear any speech in that. Say it again, a little louder or closer to the "
            "microphone.",
        )
    if heard < MIN_SPEECH_PER_WORD * words:
        raise AttemptError(
            "TOO-LITTLE-SPEECH",
            f"I heard only about {heard:.1f} seconds of speech, too little for "
            f"{words} words. Say the whole text and record again.",
        )
    if heard > MAX_SPEECH_PER_WORD * words + MAX_SPEECH_MARGIN:
        raise AttemptError("TOO-MUCH-SPEECH", f"That was more than the text. Say just: “{text}”.")
