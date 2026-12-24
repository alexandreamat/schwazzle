# schwazzle

Accent analysis: score a recorded phrase against a native reference, explain the score per
sound and feature, resynthesize the fix. Plan and pipeline: README.md.

## Architecture

- End goal: a website usable from a phone (maybe an app later), with a Python backend.
  No CLI: the owner does not want one.
- All logic lives in the library; `schwazzle.api.Practice` is the service. `web.py`
  (FastAPI) and the one page (`static/index.html` with the shared basics: recording,
  playing, vowel colors, the measurement views; `static/live.js` with the screens, live
  vowels and the Lab's recording; `static/lab.js` with the Lab's timeline and its tabs per
  part of the accent; `static/accent.js` the result screen (score and makeup) and the old one-paragraph test;
  `static/today.js` Today and the exercises; `static/habits.js` the Accentometer, the test; `static/bench.js` the bench page;
  plain JS, shared globals) only pass input and show output. Live analysis is server-side
  too: the page streams the microphone over a WebSocket and live.py measures it.
  Results are dataclasses with a JSON-ready `to_dict()`.
- Nothing language-specific in Python. Accents are folders of YAML in
  `src/schwazzle/accents/<code>/` (accent.yaml, phones.yaml, repertoire.yaml, habits.yaml,
  words.yaml, sentences.yaml, anatomy.yaml), loaded by `accent.py`. Everything is organized
  by the anatomy of the accent (anatomy.yaml: segmentals, prosody); habits belong to a part. Must eventually support any accent or language.
- Transcription: modern IPA (diphthongs as vowel + j/w, e.g. FLEECE /ij/), one symbol per
  label. The recognizer's own symbols are kept separately (phones.yaml `heard`); diphthongs
  are marked by `offglide`, never inferred from the symbol. Mergers (cot–caught...) are
  settings in accent.yaml, off by default; the owner wants splits kept apart by default.
- Montreal Forced Aligner is an external command (own conda env), never a Python import.
  Command from `$SCHWAZZLE_MFA`, default `mfa`. `mfa/worker.py` runs under MFA's own Python
  (kalpy, models loaded once); align.py falls back to the command if it can't start.
- Reference voice: Kokoro via kokoro-onnx; model files from GitHub releases into
  `$SCHWAZZLE_MODELS`.
- Phone recognizer (mispronunciation detection): a wav2vec 2.0 CTC model from Hugging Face,
  set per accent in accent.yaml, via transformers/torch (recognize.py, mdd.py). Optional at
  run time: if it can't load, attempts are analyzed without it.

## The score's goal (owner's, 2026-12-17)

The score follows the dissection of speech the research agrees on, one dimension per leaf:

- Segmentals: vowels (diphthongs included), consonants. Each counts every kind of error:
  said as another sound, dropped, extra.
- Prosody: stress, rhythm (strong vs weak syllables, reduced vowels), intonation.
- Fluency: speed, pauses (repairs: not for read text).
- Connected speech: linking, flapping, assimilation. The owner cares about it: it must count,
  even if only a little.

Target: the highest agreement with listeners' ratings (learners left out, r) for each
dimension on its own, leading to the best overall r with no extreme weights: no dimension at
0, none taking it all. When the fit drops or a weight collapses, improve that measurement;
never go back to a category named after one mistake that happens to predict well.

## Checks

```
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # real aligner, about 20 s
```

mypy is strict. Test audio is CMU ARCTIC; keep its license file next to it.

## Cloud sessions

The GitHub API and micro.mamba.pm are blocked, so `mfa model download` and the usual
micromamba installer fail, but GitHub release downloads and conda-forge work:

```
mkdir -p ~/.local/bin ~/Documents/MFA/pretrained_models/{acoustic,dictionary,g2p}
curl -sL -o ~/.local/bin/micromamba https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
chmod +x ~/.local/bin/micromamba
MAMBA_ROOT_PREFIX=~/micromamba micromamba create -y -n mfa -c conda-forge montreal-forced-aligner python=3.12
M=https://github.com/MontrealCorpusTools/mfa-models/releases/download
D=~/Documents/MFA/pretrained_models
curl -sL -o $D/acoustic/english_us_arpa.zip $M/acoustic-english_us_arpa-v3.0.0/english_us_arpa.zip
curl -sL -o $D/dictionary/english_us_arpa.dict $M/dictionary-english_us_arpa-v3.0.0/english_us_arpa.dict
curl -sL -o $D/g2p/english_us_arpa.zip $M/g2p-english_us_arpa-v2.0.0/english_us_arpa.zip
export MAMBA_ROOT_PREFIX=~/micromamba SCHWAZZLE_MFA="micromamba run -n mfa mfa"
```

Kokoro files: `curl -sL -o $SCHWAZZLE_MODELS/<file>
https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/<file>` for
kokoro-v1.0.onnx and voices-v1.0.bin (or let tts.py download them).

Also blocked: Hugging Face (Piper voices, the phone recognizer: its slow test skips), BAS WebMAUS, most speech
corpora. PyPI and conda-forge work.

## Style

Be concise. For a choice: options, deciding facts, one recommendation. Explain technical
terms (phonetics, signal processing) in plain words; assume no phonetics background.
