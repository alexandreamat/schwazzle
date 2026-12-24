# schwazzle

How native does your English sound, why, and what to practice. Record yourself; schwazzle
compares you with native voices saying the same words, scores you as American listeners
would, splits the score into the parts of an accent, and shows where each part showed.

<!-- status:start -->
## Where it stands (December 2026)

*Written by `bench/fit.py` each time the score is fitted.*

![How well the score agrees with American listeners](docs/status.png)

**Does the score rank learners the way American listeners do?** Tested on 265 learners and 30 American natives reading “Please call Stella” (Speech Accent Archive), rated 1 to 7 by 1,143 American listeners (Wieling et al. 2014). Every speaker is scored by a fit that never saw them.

- **82% of pairs of learners** come out in the listeners' order (50% would be a coin toss).
- **Correlation r = 0.79** with the listeners' ratings (1: same order and spacing, 0: no relation); rank correlation ρ = 0.82.
- **Natives:** the median native scores 75; one in ten scores below 46. The listeners put every American native near the top, so this is the weakest point.

**What the score is made of** (its share of a learner's gap to native, and how well that measure alone ranks learners, ρ):

- Vowels: 30% (ρ alone 0.84)
- Consonants: 23% (ρ alone 0.76)
- Connected speech: 17% (ρ alone 0.64)
- Rhythm: 8% (ρ alone 0.52)
- Pace: 8% (ρ alone 0.48)
- Pauses: 7% (ρ alone 0.54)
- Intonation: 5% (ρ alone 0.51)
- Word stress: 2% (ρ alone 0.23)
<!-- status:end -->

## What's built

- **The test** (Accentometer): read line after line, random words then a sentence, until
  the score is sure (its 80% band 12 points wide, usually about 30 lines). The lines are
  pooled into one take's worth: each dimension over all its chances (a list of words counts
  for the sounds and word stress only). Then the score, where you sit among natives, a donut
  of what your accent is made of, and per dimension the places it showed, each with ▶ You and
  ▶ Native: only what showed in two lines or more, one-off slips left out. The habits it
  detected come after, secondary.
- **Your accent, one paragraph**: the old test, “Please call Stella” read once; Learn more
  opens the take in the Lab.
- **Today**: one focus a week, the one low-level habit that costs you most, with its
  exercises and a weekly test.
- **Exercises**: vowels and diphthongs on a live chart (the server measures the microphone
  as you speak); a consonant said as another, as a confirm round (is it a habit? five words)
  then a duel of word pairs (very and berry: the recognizer judges which word it heard). The
  Exercises panel runs any of them on any sound, and phrases checked on any other part.
- **Lab**: say a word or a phrase; one timeline per speaker (spectrogram, pitch, formants,
  words and sounds) and a tab per part of the accent, you and the native side by side, and
  your take corrected toward the native's.
- **Bench**: the score against the listeners, every speaker playable and openable in the Lab.
- **Access**: a private link per person, through a tunnel to the server on the owner's Mac.

Not built yet: exercises for word stress, rhythm, intonation, pace, pauses and connected
speech (mockups in `reports/journey`), accounts, an iPhone app.

Why the test moved (owner, 2026-12-23; checked 2026-12-24): “Please call Stella” fitted and
validated the score, and the same score holds on short lines. Stella cut into its five
sentences, each scored alone and pooled, gives r .98 with the whole passage's score and ρ .80
with the listeners (.82 whole; 121 learners); natives stay near (median 70 against 75). On
300 speechocean762 sentences it agrees with the experts at ρ .82, sentence by sentence. The
owner's five Accentometer sessions, each on other lines, gave 39 to 43; single readings of
Stella ranged from 22 to 62.

## How the score works

```
your take + text ──► align (MFA) ──► measure (Parselmouth) ──┐
your take ─────────► recognize phones (wav2vec 2.0) ─────────┤
                                                             ├──► 8 distances ──► score
native voices + text ──► align, measure, recognize ──────────┘
```

1. **Measure**: the aligner gives each sound's start and end; Praat's algorithms give pitch,
   formants, loudness and duration; a phone recognizer writes what it heard, without the
   text. The same for native voices (Kokoro) saying the same words.
2. **Eight distances** from the native model (distance.py), one per dimension of the
   dissection of speech the research agrees on: segmentals (vowels, consonants), prosody
   (word stress, rhythm, intonation), fluency (pace, pauses) and connected speech. Each is
   divided by how much natives vary on it (σ), so they share one unit.
3. **Weights**: each dimension counts by how well it alone ranks learners as the listeners
   did (its share is its own r², correlation weights: Dawes 1979). None is 0, none takes it
   all. Only the overall scale and the curve's steepness are fitted.
4. **Score** = 100 / (1 + D^k), D the weighted sum. Fitted by `bench/fit.py` to the
   listeners' ratings (scoring.yaml), which also rewrites “Where it stands” above.

## Accents are files

Nothing about a language is in the code. Each target accent is a folder of YAML files in
`src/schwazzle/accents/<code>/`, organized by the anatomy of the accent:

- `accent.yaml`: aligner models, reference voices, phone recognizer, mergers;
- `phones.yaml`: the aligner's sound labels, with IPA symbol, example word, the
  recognizer's symbol, and for a diphthong its offglide;
- `anatomy.yaml`: the parts of the accent (segmentals, prosody);
- `scoring.yaml`: the fitted score;
- `repertoire.yaml`: the practice items; `habits.yaml`, `words.yaml`, `sentences.yaml`: the
  habits the Accentometer looks for, each in one part, and the words and sentences it gives.

Only `en-US` exists so far.

**Transcription**: modern IPA for General American, not the dictionary tradition.
Diphthongs are a vowel plus the glide they end in: FLEECE /ij/, FACE /ej/, PRICE /aj/,
CHOICE /oj/, GOOSE /ʉw/, GOAT /ow/, MOUTH /aw/ (Lindsey, *English After RP*; Trager & Smith).
No length marks. STRUT /ɐ/, schwa /ə/, NURSE /ɝ/, lettER /ɚ/, happY /i/. Diphthongs are
compared by onset, offset and how far they move. Mergers many natives make (cot–caught) are
settings, off by default: splits are kept apart.

## Measurements worth knowing

**Formants** (measure.py). A voice is a buzz at its pitch plus overtones; the mouth's
resonances (formants) only show as which overtones are loud. Fitted straight to the sound,
Praat's tracker lands on single overtones in a higher voice, so the overtones are smoothed out
first (cepstrum above 0.6 pitch periods dropped) and the tracker fitted to the outline left.

**Native vowel targets** (live.py). All 20 of Kokoro's American voices say Hillenbrand's h_d
words (heed, hid, hayed...) three times; each is placed in its own vowel space (Lobanov
z-scores), and a vowel's target is the median over the voices. Your vowels are placed with
the panel voice nearest yours.

**Live analysis**. The page streams the microphone over a WebSocket; the server measures each
new 50 ms and sends a frame every 20 ms (loudness, pitch, F1/F2).

**Phone recognition**. Alignment is told the text, so it only finds the expected sounds; the
recognizer (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, trained on many languages, so it writes
a tapped r or a pure [o]) hears what was said. A sound is judged only where the recognizer
heard the native voice as expected. Optional: without it the rest goes on.

**You, corrected** (resynth.py): your recording with its durations and pitch (PSOLA) and
vowels (formants moved in your own voice's filter) set to the native's. The voice stays
yours. Consonants can't be changed this way.

## Running it

```
uv sync
uv run schwazzle          # http://localhost:8000
```

**Private access** (access.py). Through a tunnel (`cloudflared tunnel --url
http://localhost:8000`), only those with a key get in, once `data/access.json` exists: each
person has a link, `/access/<key>`, which sets a cookie for 400 days. This computer itself
needs no key. Keys are stored hashed; `access.add(data_dir, person)` makes one.

**Nothing goes unanswered.** Two watchdogs (index.html, live.js `unanswered`): a tap must
change the screen or start a sound within 1.5 s (NO-RESPONSE); while the microphone is on,
voice must get something drawn within 2 s (NOTHING-SHOWN, NO-VOICE). Every error has a code
and a message in plain words (web.py `fail`), and every code is logged.

**Logs and recordings** (trace.py): `data/logs/events.jsonl` (requests, page errors, freezes)
and `data/recordings/` (every recording the page sends, by day, with `index.jsonl` saying
what it was for and what came of it). Nothing is deleted.

### Montreal Forced Aligner

Its own conda environment, called as a command:

```
micromamba create -n mfa -c conda-forge montreal-forced-aligner
micromamba run -n mfa mfa model download acoustic english_us_arpa
micromamba run -n mfa mfa model download dictionary english_us_arpa
micromamba run -n mfa mfa model download g2p english_us_arpa
export MAMBA_ROOT_PREFIX=~/micromamba SCHWAZZLE_MFA="micromamba run -n mfa mfa"
```

The server starts a worker (`mfa/worker.py`) under MFA's own Python: models loaded once
(about 10 s), then a recording aligned in a few hundredths of a second. If it can't start, the
`mfa` command is used (a few seconds each).

## Bench

```
uv run pytest -m bench           # measures every speaker (an hour the first time, then cached)
uv run python -m bench.fit       # refits the score, rewrites “Where it stands” and the bench page
uv run python -m bench.so762     # each dimension against speechocean762's expert scores
```

The cache is in `$SCHWAZZLE_BENCH` (default `~/.cache/schwazzle-bench`): the Speech Accent
Archive recordings (CC BY-NC-SA 4.0), the listeners' ratings (Wieling et al. 2014, via
Bartelds et al. 2022), every take, and `fit.json` for the bench page. `bench/calibrate.py`
sets the Accentometer's tolerances from the natives.

## Development

```
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # also the real aligner and recognizer
uv run uvicorn schwazzle.web:default_app --factory --reload --reload-dir src
```

Test audio: `tests/data/arctic_a0007.wav` from CMU ARCTIC (license in
`tests/data/COPYING.cmu_arctic`).
