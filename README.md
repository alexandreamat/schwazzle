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
6. **Practice loop**: keep every attempt per phrase, chart the score over time. CLI first; a web UI
   later if it earns its place.

## Risks

- Formant tracking needs per-speaker tuning (the formant ceiling especially).
- Step 5 is only as good as the resynthesis: pitch and duration attributions should hold, formant
  ones will be rough.
- Montreal Forced Aligner installs through conda, the one awkward dependency.

## Development

```
uv sync
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
```
