# schwazzle

Hear how foreign you sound, why, and what the fix sounds like in your own voice.

Record a phrase. schwazzle compares it with a native reference saying the same words and tells you:

- **how foreign** it sounds: one accent score, e.g. "93% Spanish";
- **why**: which sounds, and which features of them (vowel quality, duration, pitch, rhythm), pull the score;
- **what the fix sounds like**: your own recording, corrected toward the reference.

Praat has the measurements but no score; accent apps have the score but no explanation. schwazzle joins the two.

## Pipeline

```
you.wav + text ──► align ──► measure ──► normalise ──┐
                                                     ├──► compare ──► report + plots
ref.wav + text ──► align ──► measure ──► normalise ──┘
you.wav ──► score ──► "93% Spanish"
you.wav ──► resynth (one feature corrected) ──► score again ──► that feature's share of the accent
```

## Plan

1. **Measure**: a WAV plus its transcript. Montreal Forced Aligner gives each
   phone's start and end; Parselmouth (Praat's algorithms) gives F1–F3, pitch, intensity and duration
   per phone. Lobanov normalisation removes vocal-tract-length differences between speakers.
2. **Compare**: run the same pipeline on a reference (local TTS such as Piper, or
   a native recording). Per-phone deviation table ("/i/ F2 +200 Hz, 30 ms long, pitch peak late") and
   plots: vowel chart with arrows you → target, pitch contour overlay, duration bars.
3. **Score**: a pretrained accent classifier (e.g. SpeechBrain CommonAccent)
   gives the headline number.
4. **Resynthesise**: pitch and duration with PSOLA (clean); formants by warping
   the LPC filter's poles to the target formants and refiltering the original excitation (expect
   artifacts; the visual target stays the main guide).
5. **Explain**: correct one feature at a time with step 4, re-score, and report the drop as that
   feature's share of the accent ("fixing vowel durations: 93% → 71%").
6. **Practice loop**: keep every attempt per phrase, chart the score over time.

## Where it is going

The end product is a website usable from a phone (perhaps an app later): record in the browser,
get the score, the reasons and the corrected audio back. A Python backend (FastAPI) runs the
pipeline; the page only records and displays. All the work sits in the library
(`schwazzle.api.Practice`), and every result has a JSON-ready `to_dict()`.

Nothing about a language is in the code. Each target accent is a folder of YAML files in
`src/schwazzle/accents/<code>/`:

- `accent.yaml`: aligner models and reference voices;
- `phones.yaml`: the aligner's sound labels, with IPA symbol and example word;
- `repertoire.yaml`: the practice items.

Only `en-US` exists so far. Its repertoire: Wells' lexical sets (the vowel keywords KIT,
DRESS, ...), vowel contrasts, hard consonants, patterns beyond single sounds (aspiration, flap
t, vowel length, stress, reduction, linking, rhythm, intonation), Please Call Stella, The
North Wind and the Sun, and Harvard sentences. Together they contain every sound of American
English (checked by a test).

## Risks

- Formant tracking needs per-speaker tuning (the formant ceiling especially).
- Step 5 is only as good as the resynthesis: pitch and duration attributions should hold, formant
  ones will be rough.
- Montreal Forced Aligner installs through conda, the one awkward dependency.
- The aligner is told which sounds to expect, so it cannot hear an added or dropped sound
  ("eSpain" for "Spain"). That needs phone recognition, later.

## Running it

```
uv sync
uv run schwazzle          # http://localhost:8000
```

The page is a three-step wizard: choose a text, listen to the native speaker and record
yourself, then the results:

- **where you differ most** from the reference, biggest first, each in plain words;
- **listen and compare** in the browser's own players: reference, you, and you corrected;
- **look closer**, for the whole text or one chosen word, one tab per aspect of speech in the
  usual phonetic terms: **alignment** (your waveform cut into its sounds, under the
  reference's), segmental (single sounds) **vowel quality** (vowel chart, arrows show where to
  move) and **consonant voicing**, prosody (across sounds) **duration & rhythm** and
  **intonation** (pitch melody in semitones from each speaker's usual pitch). Long texts are
  drawn phrase by phrase, cut where the native speaker pauses.

Tapping a sound plays just that recording (the reference's or yours), in its player. After
the results, **Try again** records the same text and says how the count of differing sounds
changed. The page follows the system's light or dark mode. Recordings with far too little
speech for the text, and aligner failures, come back as plain advice; technical details go to
the server log.

**You, corrected**: your own recording with its duration & rhythm and/or intonation
changed to match the reference (Praat's PSOLA: the voice stays yours, only timing and melody
change). Listen for which correction makes the biggest difference: that is the one to practise
first. Vowel quality and voicing need the vocal-tract filter changed and are not offered yet.
The same corrected versions are how a future accent score will be broken down: re-score each
one, and the drop is that aspect's share of the accent (step 5). The page follows the system's
light or dark mode. Recordings with far too little speech for the text, and aligner failures,
come back as plain advice; technical details go to the server log. Settings by environment: `SCHWAZZLE_DATA` (where references and attempts are
kept, default `./data`), `SCHWAZZLE_ACCENT` (default `en-US`), `SCHWAZZLE_MODELS` (reference
voice files, default `~/.cache/schwazzle`; about 350 MB, downloaded on first use), `HOST`,
`PORT`.

A phone browser only allows the microphone over https (or on localhost). Over plain http on a
local network, use "Upload a recording", which opens the phone's recorder.

The reference voice is Kokoro (open model, Apache 2.0) through `kokoro-onnx`.

### Montreal Forced Aligner

It lives in its own conda environment and is called as a command:

```
conda create -n mfa -c conda-forge montreal-forced-aligner
conda run -n mfa mfa model download acoustic english_us_arpa
conda run -n mfa mfa model download dictionary english_us_arpa
conda run -n mfa mfa model download g2p english_us_arpa
export SCHWAZZLE_MFA="conda run -n mfa mfa"   # or put mfa on PATH
```

Without conda, micromamba (a small stand-alone conda, `brew install micromamba` on macOS)
does the same: replace `conda` with `micromamba` above, set
`MAMBA_ROOT_PREFIX=~/micromamba`, and use `SCHWAZZLE_MFA="micromamba run -n mfa mfa"`.

Model names come from the accent's `accent.yaml`. One alignment takes a few seconds once the
aligner is warm. A word missing from the dictionary switches to a slower mode (about a minute)
in which the g2p model guesses its pronunciation from the spelling.

## Development

```
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # also runs the real aligner (needs it installed)
```

Test audio: `tests/data/arctic_a0007.wav` from CMU ARCTIC (licence in
`tests/data/COPYING.cmu_arctic`).
