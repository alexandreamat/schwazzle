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

1. **Measure** (`schwazzle analyze`): a WAV plus its transcript. Montreal Forced Aligner gives each
   phone's start and end; Parselmouth (Praat's algorithms) gives F1–F3, pitch, intensity and duration
   per phone. Lobanov normalisation removes vocal-tract-length differences between speakers.
2. **Compare** (`schwazzle compare`): run the same pipeline on a reference (local TTS such as Piper, or
   a native recording). Per-phone deviation table ("/i/ F2 +200 Hz, 30 ms long, pitch peak late") and
   plots: vowel chart with arrows you → target, pitch contour overlay, duration bars.
3. **Score** (`schwazzle score`): a pretrained accent classifier (e.g. SpeechBrain CommonAccent)
   gives the headline number.
4. **Resynthesise** (`schwazzle resynth`): pitch and duration with PSOLA (clean); formants by warping
   the LPC filter's poles to the target formants and refiltering the original excitation (expect
   artifacts; the visual target stays the main guide).
5. **Explain**: correct one feature at a time with step 4, re-score, and report the drop as that
   feature's share of the accent ("fixing vowel durations: 93% → 71%").
6. **Practice loop**: keep every attempt per phrase, chart the score over time.

## Where it is going

The end product is a website usable from a phone (perhaps an app later): record in the browser,
get the score, the reasons and the corrected audio back. A Python backend runs the pipeline; the
front end only records and displays. The CLI comes first because it is the quickest way to
develop and test the pipeline, but it is just one front end: all the work sits in the library
(`schwazzle.api`), and every result has a JSON-ready `to_dict()`, so the backend wraps the same
calls.

## Risks

- Formant tracking needs per-speaker tuning (the formant ceiling especially).
- Step 5 is only as good as the resynthesis: pitch and duration attributions should hold, formant
  ones will be rough.
- Montreal Forced Aligner installs through conda, the one awkward dependency.

## Usage

```
schwazzle analyze me.wav "And you always want to see it in the superlative degree."
schwazzle analyze me.wav --alignment me.TextGrid --format csv   # skip the aligner
```

One row per phone: duration, voicing (share of the phone with the voice on), pitch, intensity,
and for vowels F1–F3 in Hz plus their Lobanov z-scores. `--format json` gives the same as the
backend will. `--save-alignment me.TextGrid` keeps the aligner's timings to reuse, or to correct
in Praat and pass back with `--alignment`.

### Montreal Forced Aligner

It lives in its own conda environment and is called as a command:

```
conda create -n mfa -c conda-forge montreal-forced-aligner
conda run -n mfa mfa model download acoustic english_us_arpa
conda run -n mfa mfa model download dictionary english_us_arpa
conda run -n mfa mfa model download g2p english_us_arpa
export SCHWAZZLE_MFA="conda run -n mfa mfa"   # or put mfa on PATH
```

The g2p model guesses pronunciations of words missing from the dictionary. One alignment takes
about a minute, mostly start-up.

## Development

```
uv sync
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # also runs the real aligner (needs it installed)
```

Test audio: `tests/data/arctic_a0007.wav` from CMU ARCTIC (licence in
`tests/data/COPYING.cmu_arctic`).
