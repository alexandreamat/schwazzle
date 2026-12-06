# schwazzle

Accent analysis: score a recorded phrase against a native reference, explain the score per
sound and feature, resynthesise the fix. Plan and pipeline: README.md.

## Architecture

- End goal: a website usable from a phone (maybe an app later), with a Python backend.
  The CLI is only the first front end.
- All logic lives in the library. Front ends call `schwazzle.api` and only parse input and
  format output. Results are dataclasses with a JSON-ready `to_dict()`.
- Montreal Forced Aligner is an external command (own conda env), never a Python import.
  Command from `$SCHWAZZLE_MFA`, default `mfa`.

## Checks

```
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # real aligner, about a minute
```

mypy is strict. Test audio is CMU ARCTIC; keep its licence file next to it.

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

Also blocked: Hugging Face (Piper voices, SpeechBrain models), BAS WebMAUS, most speech
corpora. PyPI and conda-forge work.

## Style

Be concise. For a choice: options, deciding facts, one recommendation. Explain technical
terms (phonetics, signal processing) in plain words; assume no phonetics background.
