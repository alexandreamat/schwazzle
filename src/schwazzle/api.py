"""The practice service: everything a front end needs, with no web code in it.

A front end (the web app today) asks for a reference recording of a phrase, then sends
an attempt and gets the comparison back. Results are dataclasses with JSON-ready
`to_dict()`. Files live under one data folder:

    refs/<key>/ref.wav, ref.TextGrid,         reference voice, cached per accent+voice+text
               ref.heard.npz                  what the phone recogniser heard in it
    attempts/<key>/<id>/upload.*, you.wav, you.TextGrid, you.heard.npz, result.json,
                        corrected-<fixes>.wav   your voice with durations/F0 corrected
"""

import hashlib
import json
import logging
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from schwazzle import audio, live, recognize, resynth, score, spectrum, tts
from schwazzle.accent import Accent
from schwazzle.align import (
    AlignerMissing,
    Alignment,
    AlignmentError,
    UnknownWordsError,
    align_mfa,
    read_textgrid,
)
from schwazzle.compare import Comparison, compare
from schwazzle.measure import Analysis, analyze, speech_time
from schwazzle.recognize import Recognition

log = logging.getLogger("schwazzle")

MAX_TEXT = 600  # characters; about a minute of speech
# Least speech per word before aligning is worth trying. Natives average 0.25-0.3 s a word;
# well below this, words are missing and the aligner would fail or force a nonsense fit.
MIN_SPEECH_PER_WORD = 0.12
_ATTEMPT_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


class UnknownAttempt(LookupError):
    pass


class AttemptError(ValueError):
    """Something about the recording the user can fix. The message is in plain words, ready
    to show as it is."""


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
        return {"audio": self.audio, "analysis": self.analysis.to_dict()}


@dataclass(frozen=True)
class Attempt:
    id: str
    text: str
    voice: str
    reference: Recording
    you: Recording
    comparison: Comparison

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "voice": self.voice,
            "reference": self.reference.to_dict(),
            "you": self.you.to_dict(),
            "comparison": self.comparison.to_dict(),
        }


@dataclass(frozen=True)
class Calibration:
    """Your voice measured from the calibration words: its vowel space, for the live chart,
    and where each of those vowels landed, to show on it."""

    profile: live.Profile
    vowels: tuple[live.Target, ...]  # in your own z-scores, comparable with the targets
    audio: str  # your recording

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "vowels": [v.to_dict() for v in self.vowels],
            "audio": self.audio,
        }


@dataclass(frozen=True)
class LiveSetup:
    """What the live vowel chart needs for one reference voice."""

    calibration: str  # the words to say once, so your vowel space can be measured
    reference: live.Profile  # the reference voice's vowel space
    targets: tuple[live.Target, ...]
    audio: str  # the reference saying the targets' example words
    tolerance: float  # z-score radius around a target that counts as on it
    expected: dict[str, live.Expected]  # Words mode: each target's vowel in its word
    words: bool  # whether Words mode is available (there is a phone recogniser)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration,
            "reference": self.reference.to_dict(),
            "targets": [t.to_dict() for t in self.targets],
            "audio": self.audio,
            "tolerance": self.tolerance,
            "words": self.words,
        }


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
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.accent = accent
        self._synthesize = synthesize
        self._align = align
        self._recognize = recognize if accent.recognizer else None
        if probability is None and accent.scorer:
            probability = score.classifier(accent.scorer.model, accent.scorer.target)
        self._probability = probability
        self._locks: dict[str, threading.Lock] = {}
        self._live: dict[str, LiveSetup] = {}
        self._locks_lock = threading.Lock()

    def reference(self, text: str, voice: str | None = None) -> Recording:
        """The native reference for `text`: synthesised, aligned and measured once, then
        read from the cache."""
        text, voice = self._check(text, voice)
        key = self._key(text, voice)
        folder = self.data_dir / "refs" / key
        wav, textgrid = folder / "ref.wav", folder / "ref.TextGrid"
        with self._lock(key):
            if not textgrid.exists():
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp:
                    raw = Path(tmp, "tts.wav")
                    self._synthesize(text, raw, voice, self.accent.tts_lang)
                    audio.to_wav(raw, wav)
                self._align(wav, text, textgrid, self.accent)
        return self._recording(wav, read_textgrid(textgrid))

    def attempt(
        self, text: str, upload: Path, voice: str | None = None, mergers: Iterable[str] = ()
    ) -> Attempt:
        """Measure a recording of `text` (any audio format) and compare it with the
        reference. `mergers`: ids of the accent's mergers to treat as one sound."""
        text, voice = self._check(text, voice)
        accent = self.accent.with_mergers(mergers)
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
                f"I don't know how to pronounce: {', '.join(e.words)}. Check the spelling, "
                "or try other words."
            ) from e
        except AlignmentError as e:
            raise AttemptError(
                "I couldn't match your recording to the words. Say the whole text, clearly "
                "and in order, somewhere quiet, then try again."
            ) from e
        you = self._recording(wav, alignment)
        ref_heard = self._heard(
            self.file(ref.audio), self.file(ref.audio).with_suffix(".heard.npz")
        )
        you_heard = self._heard(wav, folder / "you.heard.npz") if ref_heard is not None else None
        heard = (ref_heard, you_heard) if ref_heard is not None and you_heard is not None else None
        comparison = compare(ref.analysis, you.analysis, accent, heard)
        result = Attempt(attempt_id, text, voice, ref, you, comparison)
        (folder / "result.json").write_text(json.dumps(result.to_dict()), encoding="utf-8")
        return result

    def corrected(self, attempt_id: str, fixes: list[str]) -> str:
        """Your recording from attempt `attempt_id` with `fixes` (see resynth.FIXES) applied;
        made once, then cached. Returns its path relative to the data folder."""
        fixes = sorted(set(fixes))
        if unknown := set(fixes) - set(resynth.FIXES):
            raise ValueError(f"unknown correction: {', '.join(sorted(unknown))}")
        folder = self._attempt_folder(attempt_id)
        dst = folder / f"corrected-{'+'.join(fixes) or 'none'}.wav"
        with self._lock(attempt_id):
            if not dst.exists():
                saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
                ref = self.reference(saved["text"], saved["voice"]).analysis
                wav = folder / "you.wav"
                you = analyze(wav, read_textgrid(folder / "you.TextGrid"), accent=self.accent)
                comparison = compare(ref, you, self.accent)
                part = dst.with_suffix(".part.wav")
                resynth.correct(wav, you, ref, comparison, fixes, part)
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

    def live_setup(self, voice: str | None = None) -> LiveSetup:
        """The reference voice's vowel space and vowel targets, for live practice. Made from
        two reference recordings (the calibration words, the vowels' example words), which
        are cached like any other."""
        if not self.accent.calibration:
            raise ValueError("live practice isn't set up for this accent")
        _, voice = self._check(self.accent.calibration, voice)
        if voice not in self._live:
            profile = live.Profile.of(self.reference(self.accent.calibration, voice).analysis)
            examples = self.reference(live.examples_text(self.accent), voice)
            self._live[voice] = LiveSetup(
                self.accent.calibration,
                profile,
                live.targets(examples.analysis, self.accent, profile, self.file(examples.audio)),
                examples.audio,
                live.ON_TARGET,
                live.expectations(examples.analysis, self.accent),
                self._recognize is not None,
            )
        return self._live[voice]

    def listen(self, x: Any, rate: float) -> list[tuple[str, float, float]]:
        """Words mode: the sounds the phone recogniser hears in samples `x` (symbol, start,
        end in s). Empty if there is no recogniser or it failed."""
        if self._recognize is None:
            return []
        import parselmouth

        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp, "try.wav")
            parselmouth.Sound(x, sampling_frequency=rate).save(str(wav), "WAV")
            try:
                heard = self._recognize(wav, self.accent).heard
            except Exception:
                log.exception("phone recognition failed on a live try")
                return []
        return [(h.ipa, h.start, h.end) for h in heard]

    def calibrate(self, upload: Path, voice: str | None = None) -> Calibration:
        """Your vowel space and voice, from a recording of the calibration words."""
        if not self.accent.calibration:
            raise ValueError("live practice isn't set up for this accent")
        attempt = self.attempt(self.accent.calibration, upload, voice)
        analysis = attempt.you.analysis
        profile = live.Profile.of(analysis)
        wav = self.file(attempt.you.audio)
        mine = live.vowels(analysis, self.accent, profile, wav)
        return Calibration(profile, mine, attempt.you.audio)

    def accent_score(self, attempt_id: str) -> score.AccentScore:
        """How much the accent classifier hears the target accent in an attempt, in the
        reference saying the same text, and what changes it (see score.py). Takes a few
        seconds; made once, then read from the attempt's folder."""
        if self._probability is None or self.accent.scorer is None:
            raise ValueError("there is no accent classifier for this accent")
        p = self._probability
        folder = self._attempt_folder(attempt_id)
        cached = folder / "score.json"
        with self._lock(attempt_id + ":score"):
            if cached.exists():
                return score.AccentScore.from_dict(json.loads(cached.read_text("utf-8")))
            saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            x = score.samples(folder / "you.wav")
            you = p(x)
            ref = self._reference_score(saved["text"], saved["voice"])
            variants = {
                "+".join(f) or "none": p(score.samples(self.file(self.corrected(attempt_id, f))))
                for f in ([], ["duration"], ["intonation"], ["duration", "intonation"])
            }
            baseline = variants.pop("none")
            result = score.AccentScore(
                self.accent.scorer.target,
                you,
                ref,
                {k: v - baseline for k, v in variants.items()},
                score.word_effects(x, read_textgrid(folder / "you.TextGrid"), you, p),
            )
            cached.write_text(json.dumps(result.to_dict()), encoding="utf-8")
        return result

    def _reference_score(self, text: str, voice: str) -> float:
        assert self._probability is not None
        rec = self.reference(text, voice)
        wav = self.file(rec.audio)
        cached = wav.with_suffix(".score.json")
        if not cached.exists():
            cached.write_text(json.dumps(self._probability(score.samples(wav))), "utf-8")
        return float(json.loads(cached.read_text("utf-8")))

    def history(self) -> list[dict[str, Any]]:
        """Every scored attempt, oldest first: when, what was said, both scores."""
        out = []
        for f in (self.data_dir / "attempts").glob("*/*/score.json"):
            try:
                s = json.loads(f.read_text("utf-8"))
                saved = json.loads((f.parent / "result.json").read_text("utf-8"))
            except (OSError, ValueError):
                continue
            out.append(
                {
                    "id": f.parent.name,
                    "text": saved["text"],
                    "voice": saved["voice"],
                    "you": s["you"],
                    "reference": s["reference"],
                }
            )
        return sorted(out, key=lambda a: a["id"])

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
        """Phones the recogniser hears in `wav`, cached in `cache`. None if there is no
        recogniser or it failed: the rest of the analysis goes on without it."""
        if self._recognize is None:
            return None
        if cache.exists():
            return recognize.read(cache)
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
        if voice not in self.accent.voices:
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
    heard, words = speech_time(wav), len(text.split())
    if heard < 0.15:
        raise AttemptError(
            "I couldn't hear any speech. Check that the right microphone is on and not muted, "
            "then record again, a little closer to it."
        )
    if heard < MIN_SPEECH_PER_WORD * words:
        raise AttemptError(
            f"I heard only about {heard:.1f} seconds of speech, too little for "
            f"{words} words. Say the whole text and record again."
        )
