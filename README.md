# schwazzle

Hear how foreign you sound, why, and what the fix sounds like in your own voice.

Record a phrase. schwazzle compares it with a native reference saying the same words and tells you:

- **how native** it sounds: one score from 0 to 100, fitted to how American listeners rate accents;
- **why**: which sounds, and which features of them (vowel quality, duration, pitch, rhythm), pull the score;
- **what the fix sounds like**: your own recording, corrected toward the reference.

Praat has the measurements but no score; accent apps have the score but no explanation. schwazzle joins the two.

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

- **First visit:** read “Please call Stella”, get the score, where you sit among natives,
  a donut of what your accent is made of, and per dimension the places it showed, with
  ▶ You and ▶ Native for each.
- **Today:** one focus a week, the one low-level habit that costs you most, with its
  exercises.
- **Exercises:** vowels on a live chart (the server measures the microphone as you speak);
  consonants as a confirm round (is the swap a habit?) then a duel of word pairs (very and
  berry), the recognizer judging which word it heard.
- **Lab:** one timeline per speaker (spectrogram, pitch, formants, words and sounds) with a
  tab per part of the accent, you and the native side by side.
- **Bench:** the score checked against listeners (above), every bench speaker playable.
- **Access:** a private link per person through a tunnel to the server on the owner's Mac.

Not built yet: exercises for word stress, rhythm, intonation, pace, pauses and connected
speech (mocked up in reports/journey), accounts, an iPhone app.

## Pipeline

```
you.wav + text ──► align ──► measure ──► normalize ──┐
you.wav ─────────► recognize phones ─────────────────┤
                                                     ├──► compare ──► report + plots
ref.wav ─────────► recognize phones ─────────────────┤
ref.wav + text ──► align ──► measure ──► normalize ──┘
you.wav ──► score ──► "93% Spanish"
you.wav ──► resynth (one feature corrected) ──► score again ──► that feature's share of the accent
```

## Plan

1. **Measure**: a WAV plus its transcript. Montreal Forced Aligner gives each
   phone's start and end; Parselmouth (Praat's algorithms) gives F1–F3, pitch, intensity and duration
   per phone. Lobanov normalization removes vocal-tract-length differences between speakers:
   F1 and F2 as z-scores of a vowel space, the reference voice's own and, for you, the panel
   voice's nearest yours (live.py `place`), as on the vowel chart. Not the text's own vowels: a
   word has too few (two vowels give ±0.71 whatever was said, so "focus" said right was flagged).
   What the phone recognizer heard is shown in the accent's symbols ([oʊ] as /ow/).
2. **Compare**: run the same pipeline on a reference (local TTS such as Piper, or
   a native recording). Per-phone deviation table ("/i/ F2 +200 Hz, 30 ms long, pitch peak late") and
   plots: vowel chart with arrows you → target, pitch contour overlay, duration bars.
3. **Score** (done): a pretrained accent classifier gives the headline number, the probability
   of the target accent.
4. **Resynthesize** (done): pitch and duration with PSOLA; vowels by turning the LPC filter's
   roots nearest F1 and F2 to the target formants and refiltering the original excitation.
5. **Explain** (done): per habit in the habits session, correct it with step 4 (or mute its
   words), re-score, and show the change as the points that habit costs. Plus word muting.
6. **Practice loop** (done): levels from vowels to phrases, live feedback, every take scored
   against the native voice.

## Direction (December 2026)

For now schwazzle is a lab for its owner; making it user-friendly and hosting it come later.

**The anatomy of an accent** organizes everything: the code, the accent's files
(`anatomy.yaml`) and the page. Segmentals (single sounds): vowels, diphthongs, consonants,
voicing, mergers, connected speech. Prosody: word stress, rhythm, intonation. A habit is a
check inside one part, never a parallel structure. Checks describe what American speakers do
(what a phonologist would hear), never mistakes typical of one language.

**Scores.** A headline "% American", built from our own measurements to reproduce the accent
classifier (the target: agree so well that the classifier can go), and one score per part,
for you and for the native voice alike. Checked on the bench (bench/): the scatter of our
score against the classifier's, natives against learners, and the owner's ear.

**Steps.**

1. Restructure by anatomy: parts in `anatomy.yaml`, habits and comparison notes tagged with
   their part (done).
2. One Lab page, reusing what exists, in sound, word or phrase mode: on top a timeline per
   speaker on one time scale (spectrogram with the pitch line and formants over it, waveform
   shaded voiced, voiceless or silent, words and sounds); below, one tab per part, each with
   your score and the native's. A sidebar on a computer, tabs on a phone.
3. A bench page: our score against the classifier's, every bench speaker playable, and the
   owner's agree or disagree.
4. Sharper measurements, each checked on the bench: mergers and vowel distances within your
   own speech, dark l, the t tap, aspiration, voicing, connected speech found from the model.
5. Later: daily exercises from what the Lab shows, then the user-facing version and cheap
   hosting.

## Where it is going

The end product is a website usable from a phone (perhaps an app later): record in the browser,
get the score, the reasons and the corrected audio back. A Python backend (FastAPI) runs the
pipeline; the page only records and displays. All the work sits in the library
(`schwazzle.api.Practice`), and every result has a JSON-ready `to_dict()`.

Nothing about a language is in the code. Each target accent is a folder of YAML files in
`src/schwazzle/accents/<code>/`:

- `accent.yaml`: aligner models and reference voices;
- `phones.yaml`: the aligner's sound labels, with IPA symbol, example word, the phone
  recognizer's symbol, and for a diphthong its offglide;
- `repertoire.yaml`: the practice items;
- `anatomy.yaml`: the parts of the accent, in two branches (segmentals, prosody);
- `habits.yaml`, `words.yaml`, `sentences.yaml`: the speech habits the habits session looks
  for, each in one part, and the common words and sentences it gives to read.

### Transcription

Symbols follow a modern, IPA-compliant transcription of General American rather than the
dictionary tradition. Diphthongs are written as a vowel plus the glide they end in (j or w):
FLEECE /ij/, FACE /ej/, PRICE /aj/, CHOICE /oj/, GOOSE /ʉw/, GOAT /ow/, MOUTH /aw/, as in
Lindsey's *English After RP* and the American vowel+glide analysis (Trager & Smith, Labov)
that ARPAbet's IY, UW, EY, OW come from. No length marks. STRUT is /ɐ/ (central), schwa /ə/,
NURSE /ɝ/, lettER /ɚ/, happY /i/, affricates /t͡ʃ d͡ʒ/. Every label gets its own symbol.

Diphthongs are compared by their onset, their offset and how far they move, not by one point
in the middle.

Mergers that many native speakers make are settings (⚙︎ Settings, "Treat as the same sound"),
off by default and defined per accent in `accent.yaml`. So far: the cot–caught merger. When on,
the merged sounds show one symbol, the phone recognizer's symbols for them count as the same,
and your vowel may match the reference's token of either sound.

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
  ("eSpain" for "Spain"); phone recognition covers that, with a recognizer's own error rate.

## Running it

```
uv sync
uv run schwazzle          # http://localhost:8000
```

**Private access** (access.py). Reached through a tunnel (e.g. `cloudflared tunnel --url
http://localhost:8000`), the app lets in only those with a key, once `data/access.json`
exists: each person has a link, `/access/<key>`, which sets a cookie kept 400 days (HttpOnly,
Secure over https); without it every page, request and the live socket are refused. This
computer itself, not through the tunnel, needs no key. Keys are stored hashed with the
person they belong to, and every log line and recording says whose it is (`who`). A key is
made with `access.add(data_dir, person)`; to take one away, delete its line from
access.json.

The home page has a card for each level, the full check and the habits session:

1. **Vowels**, live: pick one (e.g. /ɪ/ as in "kit"); the vowel chart (F1 down, F2 left) shows a
   blue circle where the native speaker's vowel sits. By sound, a line follows your voice as
   you speak, nothing more. By word, nothing is drawn while you speak ("Listening…"): say the
   example word and pause, and its vowel is found and measured, drawn as a dot, and the circle
   turns green if it landed in it.

   **Vowel color.** The vowel triangle of phonetics, /i/ close front, /a/ open, /u/ close
   back, with a primary color at each corner (i blue, a red, u green); a vowel's color is its
   place in the triangle, its three distances to the corners (barycentric weights) mixed as
   light. Near a corner, that corner's color; in the middle (schwa), a gray; past an edge, the
   edge's. No standard vowel-to-color mapping turned up (normalization methods such as
   Watt–Fabricius use the same three corners, without colors). The triangle is fixed in the
   chart's normalized space (z-scores of each speaker's own vowel space, where every voice's
   vowels spread alike), so one triangle serves every voice, fitted around both native voices'
   vowels. The chart paints the colors inside a trapezoid, as on the IPA vowel chart (close
   vowels wide across the top, open ones narrower at the bottom; the owner's drawing), around
   the native targets with room to spare, corners rounded; the live dot takes the color of
   where it is. Strong colors, not pastels: on the Intonation chart the bands must
   tell the vowels apart (six candidates were drawn side by side; this one has the most
   contrast). The corners' hues are mixed in OKLab (a color space where equal steps look
   equal), then every hue is drawn as saturated as the screen allows at one lightness, so
   neighbors stay apart; only right at the middle (schwa) does a color fade toward gray
   (mixing as light gave pastels the owner couldn't tell apart). (Tried and dropped: one hand-set
   color per vowel, and a smooth blend over the whole square, which left the vowels crowding
   the middle nearly the same color.)
   The **Intonation** chart (Words, Phrases, the full check): the native speaker's pitch line
   above yours, one scale, one time line (yours time-aligned, so the words line up), two lanes
   so neither hides the other. Only what's needed: the lines, each speaker's median F0, the
   words. Behind each line, each vowel shaded in its color as that speaker said it (F1, F2 at
   every pitch frame inside it, their median; a diphthong from its start to its end), with the
   triangle beside as the key; the lines are then drawn in the text color, the lane names in
   the speakers' colors. Your vowels are placed with the native voice nearest yours, as on the
   live chart (a deeper voice has lower resonances throughout). The whole melody, as the ear
   hears it: a gap in the pitch (a voiceless consonant, s, f, t, th, has none; a creaky end
   loses it) of up to half a second is dotted across, a longer one is a pause. Only the vowel
   practice keeps to the vowels. Without vowel measurements (an accent with no calibration),
   no shading and the usual blue and orange lines.
2. **Diphthongs**, live: the seven of American English (/ij/ fleece, /ej/ face, /aj/ price,
   /oj/ choice, /ʉw/ goose, /ow/ goat, /aw/ mouth) as arrows, the native speaker's movement; your
   voice draws its path; by word, the start and end circles turn green where it started and ended.

The targets are the same whichever voice you listen to: where Kokoro's 20 American voices agree
(below). Your vowels are placed against the vowel space of the one of the 20 nearest yours: a
lower voice has every vowel resonance lower, and against the female voice the owner's FLEECE
never landed in its circle (0 of 218 frames; 88 of 239 against the male voice). The server
picks it every session from half a second of your voice, counted only in unbroken stretches of
voice (a room's noise passes as voice for a frame or two at a time; live.py `nearest_voice`).
Until you choose a voice to hear in Settings, it also switches that to the one nearest yours.
The chart never waits for the pick: until it's made, your vowels are placed with the voice
last used, from your first word (a noisy room once gave no half second of clear voice, and the
chart drew nothing for a whole take).

Two kinds of microphone button: **Live** (green, Vowels and Diphthongs: measured as you speak)
and **Record** (red dot: Words, Phrases and the full check, a take analyzed when you stop).
3. **Words**: one word from any item (or your own); nothing is drawn while you record (a live
   pitch line only made you wait twice); when you stop, the take is analyzed and you get, for
   a word of two or more syllables, its stress; then its intonation, phone recognition and
   duration & rhythm. Stress: each vowel's prominence for both speakers as a circle, the
   biggest filled (the stressed syllable), and under it its three cues, each against the
   word's mean: duration, intensity and F0 (stress.py; also a tab of the full check).
   Duration counts half (a word said alone draws out its last vowel) and later vowels get
   some pitch back (it drifts down over a word); with that, Kokoro's two voices are measured
   as the dictionary stresses 44 of 55 words, and the item Word stress keeps only words both
   get right.
4. **Phrases**: the same loop for one sentence at a time (an item's sentences are offered
   separately). The word the native speaker stresses is in bold in the sentence to say; after
   a take, sentence stress (the word each of you makes stand out: the pitch moves most on
   it, stress.py `emphasis`, the same measure as the Accentometer's main emphasis habit),
   duration & rhythm and intonation, and how native the take sounds:
   the quick accent score (one run of the classifier, a second or two; the full check's
   score with its words takes longer). Not on Words: on one word the classifier
   doesn't hear even the native voice as American (2-3% for "house" and "about", 35% for a
   sentence), so a word's score would be noise.

Under a word to say, its sounds in IPA with the dictionary's stressed vowel in bold.

Words and Phrases both offer your take corrected (timing, pitch and vowels set to the
native speaker's) next to yours (the native's is at the top, ▶ Native speaker); single sounds
and words play from Duration & rhythm only (the Phone recognition table there doesn't play,
so there are fewer ways to play the same thing). They zoom in: a phrase links to each of its
words (Words), a word to each of its vowels (Vowels or Diphthongs, that vowel selected).
Every take there, and in the full check, is also checked for the Accentometer's habits
(habits.py `observe`, on that one take): the section Accented speech habits lists those that
showed, each with your words and the native's to play, and how many others were checked and
didn't show. One take can't tell a habit from a slip; the Accentometer can. The full check
link opens on the same take, and from a word back to it.

Every recording, yours and the native voice's, is set to the same speech level when it comes
in (audio.py `level`: its speech at −20 dB, peaks under −1 dB), so they play equally loud: a
phone records some 25 dB below the synthesized voice.

**Accentometer** looks for patterns rather than single slips. You read line after line, at
most 30 (habits.yaml, `lines`), alternating six common words (`words.yaml`, the most frequent English
words the aligner knows) and a sentence (from `sentences.yaml`, everyday sentences written for
schwazzle, and the repertoire's Harvard sentences and passages). The lines are chosen as you
go: from the dictionary's pronunciations, each candidate line is worth the chances it would
give the habits still undecided, most for those with the fewest chances so far, per syllable
(so per second of reading); the best of a random draw is read next. The microphone streams;
tap Next (or press Enter) for the next line. Each line is sent for the full analysis as soon
as you move on, while you read the next; the native recordings of the coming lines are
prepared ahead.

The habits are defined per accent in `habits.yaml`, across every aspect measured elsewhere:
sounds the phone recognizer heard differently (th, r, v, z, sh/ch, y, h, ng, dropped final
consonants, extra vowels before "sp-" or after final consonants), vowel quality per lexical set
and diphthongs that hardly move, final voiced consonants losing their voice, weak vowels kept
long and no lengthening before voiced consonants, word stress, rhythm (nPVI: how much
neighboring vowels differ in length), pitch range, the fall at the end of statements, where
the main pitch movement falls, and pauses between words. Each habit gets chances (a word or
line where it could show) and hits. A beta-binomial model estimates how often it shows; it is
**found** when that rate is above a tolerance (how often a native would differ the same way:
25% by default, 35–45% for vowels and rhythm, set from a check where Kokoro's male voice read 24
lines against the female one and no habit was found) with 95% confidence (the session's
certainty, 80–99%, in Settings), **cleared** when below, each only after five different words or sentences,
so one odd word, said again and again, is not a habit. A habit whose rate sits near the
tolerance is decided once the rate is known well enough (its interval narrower than 0.3):
**occasional** if more likely above, cleared if below. So that a session always ends, the
certainty asked for eases as lines are read, down to 75% at the last line, where a habit
still undecided goes to occasional or cleared, whichever is likelier. While you read, the
screen is, top to bottom: the line to read (only that one, large), the counts found so far
(accented speech habits, occasional mistakes, in big figures), a bar for how far you are (the
share of lines read, or of habits decided if more), and Next and Stop at the bottom, in reach
of a thumb. The habits themselves are shown when you stop, the cleared ones left out. Each habit found, occasional or still checking links to its exercise: vowels and
diphthongs in the vowel gym, the rest in the Words or Phrases drill on the newest word or
sentence where it showed. You move to the next line with Next (or Enter). The session stops
when every habit is decided, or at the last line; found ones come with examples to play, yours
next to the native speaker's. Habits that need the phone recognizer show as "can't check here"
when it isn't running.

**Your vowels**, when you stop: every vowel read so far on the vowel chart, next to the
native voice reading the same lines (api.py `habits_vowels`). The same sentences, read the same
way: in running speech every vowel sits nearer the middle than in a word said alone, so the
targets (words said one by one) would wrongly show everyone's vowels squeezed in. Stressed
vowels only, and the unstressed ones with a symbol of their own (/ə/ of "about"); a reduced
/ɪ/ isn't compared with a stressed one. Just the centers, on a plain chart zoomed to where the
vowels are (the owner's rules: no dots and circles together, no ovals, nothing over the color
map, color only to pair two symbols). All vowels: each symbol where the native voice put it on
average, an arrow to the same symbol where you put it (symbols pushed apart a little where they
would cover each other). One vowel: two circles, native and yours, each centered on the mean, its radius the standard
deviation of the vowels (live.py `cluster`: F1 and F2 together, the root of their variances'
mean; about 39% of a round cloud falls inside), zoomed to the two circles, the other vowels
faint only where clear of them; a
diphthong as an arrow from where it starts to where it ends (a → j), each. (Tried and dropped:
your vowels as dots in their vowel's color over the color map, and ovals by principal component
analysis; too busy to read.) Your vowels are placed in the native voice's vowel space, scaled
for the length of your vocal tract by one factor (Nearey's log-mean of F1 to F3 over both
readings of the same lines): this keeps how far apart your vowels are. (Placing them with the
panel voice nearest your pitch, as before, put the owner's /æ/ where the native voice says
/ɛ/: that voice's citation words spread its vowels wider.) At a glance (Settings: arrows or grid) only the stressed vowels
(not the accent's unstressed-only ones, /ə/), a diphthong that barely moves (less than a target's
radius: /ij/, /ʉw/, /ow/) where it starts, one that moves from one vowel to another (/aj/)
left out. Arrows: the native symbol in gray, an arrow to yours in the vowel's color. Grid: the
native vowel space as a straight grid following the trapezoid, and the same grid carried by the
one straight-line map (affine: squeezed, stretched, slanted, shifted; live.py `distortion`,
least squares) that brings the native vowels nearest yours; its area against the native one is
the headline (the owner's session: 62%, nearly all front–back). (Also drawn and dropped: the outlines of both spaces,
one small chart per vowel, a ranked list, and a grid bent through every vowel exactly, a
thin-plate spline, which wobbled.) On the owner's 49-line session (411 vowels) the clouds of /æ/ and /ɑ/
sat clearly apart from the native ones, less open; /ɪ/ and /ə/ close to them.

When you stop (after at least three lines), the session is **scored and diagnosed**: the
accent classifier on your last 20 lines gives the score, with the native voice on the same
lines as 100, and the accents it hears most. Then each habit seen so far is
corrected on its own and the lines scored again, so the score is explained by your habits:

- timing and pitch habits (weak vowels long, no lengthening, pauses, rhythm, word stress, flat
  pitch, no final fall, main emphasis): your recording resynthesized with only the stretches
  where the habit showed set to the native speaker's timing or pitch (whole lines for rhythm,
  pitch range and emphasis), against the plain resynthesis. You can hear both;
- vowel habits (a lexical set's vowel, diphthongs said as one vowel): only those vowels moved
  to the native speaker's, in your voice (see You, corrected), against your recording;
- consonant and voicing habits, which resynthesis can't change: the words where the habit
  showed are silenced, against silencing as many of your other words; if the score rises
  more, those words pull it down. A rougher estimate.

Each habit is measured on up to three of the lines where it showed most. Its points in such a
line, times the share of lines it shows in, is what it costs on average: shown on the habit
itself ("−13 points"), only when it is a point or more (below that, or below zero, one take's
chance variation is bigger). The page doesn't say how it is measured, nor sum the points:
the habits overlap, so they don't add up to the points missing.

The live vowel chart opens straight away, with nothing to record first: your voice is placed
with the reference voice's vowel space (see Live analysis), so pick the reference voice nearest
yours in Settings. No page remembers anything between visits.

**Full check** is a three-step wizard: choose a text, listen to the native speaker and record
yourself, then the results:

- **where you differ** from the reference: the text's words in reading order, each over a
  stack of cells, one per aspect of speech that differs somewhere, shaded by the biggest
  difference in that word; tap a cell to open that word in that aspect's tab;
- **listen and compare** in the browser's own players: reference, you, and you corrected;
- **look closer**, for the whole text or one chosen word, one tab per aspect of speech in the
  usual phonetic terms: segmental **phone recognition** (substitutions, deletions and
  insertions, see below), **vowel quality** (needs a word chosen: an arrow from each vowel's
  onset to its offset in the Lobanov-normalized F1/F2 plane, a dot for vowels under 100 ms; per
  vowel both speakers' LPC spectral envelopes superimposed, frequency scaled to each speaker's
  formant ceiling, peaks marked F1–F3) and **consonant voicing** (voiced share of each
  consonant), prosody **duration & rhythm** (both recordings left to right, cut into phones by
  the aligner, yours scaled to the reference's speech rate; lines join matching phone starts, so
  a rhythm difference shows as slanting lines; phones far longer or shorter in red) and
  **intonation** (F0 contour in semitones from each speaker's median F0; tap a contour to hear
  that word in that recording). Long texts are drawn phrase by phrase, cut where the native
  speaker pauses.

Notes say what was measured ("recognized as [s] instead of /θ/", "duration ×1.8 the
reference's"), never articulation advice; vowel differences are shown on the charts, not as
numbers.

In step 2 you can listen back to your recording and redo it before analyzing; the chosen
reference voice is remembered in the browser. Tapping a sound or a word plays exactly that
stretch of one recording (the reference's or yours): cut from the audio already decoded for
the waveforms into a short WAV, played by a media element, not by seeking the native players
nor by Web Audio (an iPhone mutes Web Audio with the silent switch and, after recording, plays
it through the quiet earpiece); if it can't play, the screen in use says so (PLAY-ERROR); one thing plays at a time, and while
anything plays a line moves across the graphs at the point being heard. With a word selected,
**Practice just “word”** opens it in the Words level. After the results, **Try again** records
the same text and says how the count of differing sounds changed. The page follows the system's
light or dark mode. Recordings with far too little speech for the text, and aligner failures,
come back as plain advice, and so does a take with far more speech than the text (more than a
second a word plus 1.5 s, or the recognizer hearing over 1.5 times the reference's sounds plus
four): "Say just: …". Technical details go to the server log.

**Live analysis** (live.py). The page streams the microphone to the server over a WebSocket
(16-bit samples, about 16 kHz); the server measures each new 50 ms with the same algorithms as
the full analysis and sends back a frame every 20 ms: loudness, F0, and F1/F2 as z-scores
against the reference voice's vowel space, measured on a short list of words (accent.yaml,
`calibration`), using the median of the last five frames, so one frame where the tracker
confuses two formants doesn't jump the dot. Your own vowel space isn't measured, so a voice
much higher or lower than the reference's lands shifted: pick the nearest voice. On target
means within 0.65 standard deviations. The server measures the native voices when it starts,
so the first live session doesn't lag (it did by about a second).

**How formants are measured** (measure.py `formants`). A voice is a buzz at its pitch plus
overtones at every multiple of it; the mouth's resonances (formants) only show as which
overtones are loud. Praat's usual tracker (Burg's LPC) fitted straight to the sound tends to
land on single overtones when they are far apart, as in a higher voice: the female voice's
/ɪ/ read F1 735 Hz, 4 times her pitch, where American women average 483 (Hillenbrand et al.
1995). So the overtones are smoothed out first (the cepstrum above 0.6 pitch periods is
dropped) and LPC is fitted to what is left, the outline of the resonances. Live, it measures
every 5 ms: frame-to-frame steps of the dot went from 0.31 z (median, Burg every 20 ms) to
0.20, the largest from 1.31 to 1.00, at 10% of real time. (Tried and dropped: an outline that
links the harmonics' peaks instead of smoothing through them, the "true envelope" of Röbel and
Rodet. On the 20 panel voices below, a vowel landed nearest the same vowel of another voice
58-64% of the time, against 81% with smoothing: with few harmonics under F1, an outline through
their peaks bends toward the loudest one, as Burg did.)

**Where a native vowel sits** (the circle). Test: the male and female voices speak the same
accent, so after each is placed with its own vowel space, every vowel should land on the
other voice's same vowel (tests/test_live.py, slow). Real speakers pass it under Lobanov
(Hillenbrand's 45 men and 48 women: 12 of 12 vowels nearest their partner, raw Hz 2 of 12).
The native voices passed only 6 of 12 when measured with Burg on eight words per vowel ("cat,
bat, back..."): the tracker read the female voice's overtones, and the consonants around a
vowel pull it, so the same voice's words disagreed (half of the eight words matched the other
half 32-52% of the time). Now each voice says Hillenbrand's h_d words (heed, hid, hayed,
head, had, hod, hawed, hoed, hood, who'd, hud, heard: /h/ barely colors a vowel) three times
in different orders; a vowel's target is the median of its three, measured with the tracker
above: 11 of 12 match. The two voices still differ a little in "had" (the female voice opens
it more, as on the West Coast) and "hawed" (the male voice rounds it toward "hoed"); both are
American. So the targets don't hang on one voice's way of speaking: all 20 of Kokoro's American
voices (11 female, 9 male; accent.yaml `panel`) say the h_d words, each is placed in its own
vowel space, and a vowel's target is the median over the voices (live.py `consensus`). They
agree closely: a voice sits 0.13-0.38 z from the targets on average (af_nova 0.68, two vowels
misread). About half of them merge cot and caught ("hawed" within 0.65 z of "hod"); the
accent keeps the two apart by default, so those two targets come from the 10 voices that do
(0.77 z apart, against 0.49 with every voice). The voices to listen to keep them apart too:
am_michael (1.61 z) and af_bella (1.21; af_heart, the female voice before, says them 0.23
apart). Vowels without an h_d word (the diphthongs of "price", "mouth", "choice", the
unstressed ones) keep the median over their eight words (phones.yaml `words`). æ is barely
more open than ɛ in American English (Hillenbrand, men: F1 588 and 580 Hz), so their circles
can overlap; the two differ more in length and a slight glide. (Tried and dropped, on the
owner's 169 vowels from 33 takes: scaling your formants by vocal-tract length, measured from
formant spacing (ΔF), instead of picking the native voice nearest your pitch. It placed his
vowels no better on the male voice, 58% on target against 57%, and much worse on the female
one, 40%: two voices differ in more than size. Other normalizations, Nearey, Watt-Fabricius,
log-Lobanov, and a formant ceiling per voice, did no better than Lobanov on the native voices.)

Two ways to practice a vowel. By sound is real time (streaming): the frames are drawn as they
come, and nothing is detected or judged. By word is batch (record, then analyze), without a
record button: after 0.3 s without voice the page sends what it heard, the aligner finds the
example word's sounds in it, and the vowel is measured over its span exactly as the native
speaker's target was (its middle third; a diphthong's onset and offset), about 0.1 s of work.

**Nothing goes unanswered.** You never tap or talk into the void: two watchdogs, each in one
place, so no page can forget them (index.html, live.js `unanswered`). A tap on a button must
change the screen or start a sound within 1.5 s, or the screen says so (NO-RESPONSE). While the
microphone is on, it counts the seconds of sound from you (10 dB over the room's level, which
it tracks) since anything was last shown (any message, or a new dot or pitch line of your
voice; each calls `shown()`); at 2 s it says what's wrong: voice heard but nothing drawn of it
(NOTHING-SHOWN, the page's own words), or sound with no voice in it (NO-VOICE: too noisy, or
too far). The Accentometer waits 20 s, as a line takes a while to read, and says when it didn't
count a line it hardly heard. Replayed on every live take kept, it fires on exactly those that
drew nothing (a noisy room; a Diphthongs session) and on none of the rest. Crashes (JS-ERROR),
the server not answering (SERVER-TIMEOUT, NO-CONNECTION) and a silent microphone
(NO-MIC-SIGNAL) were already shown. Every code is logged. The server answers sound, so
silence from it is first checked against what the page sends: an iPhone pauses the
microphone's audio when a sound plays or the ringer switch or a call interrupts it, and the
page then sent nothing (the owner was told "the server has stopped answering"; the server
had received no sound at all). The page asks for the audio back by itself, and if it doesn't
come, says the microphone stopped (MIC-STOPPED).

**Errors explain themselves.** Every error answer has a code of its own and a message in plain
words (web.py `fail`): what you can fix (no speech, more than the text, words it can't
pronounce...: a `problem.Problem`, 422) shows only the message, which says what to do; a page
bug (400 BAD-REQUEST) or a fault on the server's side (5xx) shows its code too, to report it.
Every code is logged.

**Waiting looks like waiting.** A button that can't act yet (its native recording still being
made, its take being analyzed) is disabled and spins: `busy(button, on)`, one helper for every
such button, so it can't be tapped into nothing. A status line waiting on the server spins too
(`waiting(el, text)`), and the Full check hides its native player until there is something in it.

**Logs and recordings** (trace.py), for finding out why something was slow or wrong, and for
trying changes on real takes: `data/logs/events.jsonl` has each request's time, and the page's
errors, freezes and slow requests. `data/recordings/` keeps every recording the page sends
(live sessions, by-word tries, full checks, habits lines) as it came, by day;
`index.jsonl` lists each with what it was for (text, vowel, voice) and what came of it (the
result or the error), and a live session has its timings beside it (per 50 ms: when it came,
how long it took, the page's round trip and drawing). Nothing is deleted: a development
feature.

**Phone recognition** (mispronunciation detection). Forced alignment is told the text, so it
only ever finds the expected phones: say "sink" for "think" and it still reports /θ/. A phone
recognizer transcribes what it hears without the text: wav2vec 2.0 XLSR-53 fine-tuned on the
hand-transcribed part of L2-ARCTIC (non-native English), so it writes what was said rather than
what the English word should be (a model trained on native speech heard "sink" as "think").
Its phones are lined up with the expected ones by edit distance. A phone is judged only where
the same recognizer heard the native reference as expected, and flagged only where the
recognizer gave the expected phone little probability in that stretch (under 50% for a
substitution, 10% for a deletion: natives drop sounds in connected speech too). Tested on
Kokoro saying "I sink zis is ze sing zey want" (all four th→s/z found, no false alarm on the
correct sentence) and "eSpain … estreet" (both inserted vowels found). The model (about
1.3 GB, Apache-2.0; L2-ARCTIC itself is CC BY-NC) is set per accent in `accent.yaml`,
downloaded from Hugging Face on first use, and loaded when the server starts. If it can't be
loaded the rest of the analysis goes on without it, and the tab is hidden.

**Accent score** (score.py). After each take (full check, words, phrases) a card says how much
an accent classifier hears American English in it, as points of the native voice saying the
same text (native = 100, capped there), and which accents it hears most (a classification as
well as a score): wav2vec 2.0 fine-tuned to tell 28 accents of English apart (`ylacombe/accent-classifier`,
CC BY-NC 4.0, set per accent in `accent.yaml` with the label to aim for). Its probability for
"American" is the score. On the owner's takes it gave 15–45%, Kokoro's voices 63–78%. Then
**which words**: each word muted in turn; a word whose removal raises the score more than
your typical word sounded foreign to the classifier (red), less (green).

Dropped: splitting the missing points into timing, pitch and vowels (each set to the native
speaker's) and "what is left" (consonants, voice quality). The owner found it unreadable
(a correction could lose points, and the parts didn't add up), and the habits' own points
say the same thing per habit. Tried and rejected: a Spanish/English/Arabic/... L1
classifier (`dima806/multiple_accent_classification`) that answered 98–99% one way or the other
and flipped between takes of the same text, too coarse to follow progress.

**You, corrected**: your own recording with its duration & rhythm, intonation and/or vowels
changed to match the reference. Durations and F0 by Praat's PSOLA; vowels by moving F1 and F2
in the filter that linear prediction finds in your voice, toward the reference vowel's place
among its own vowels, scaled to yours (`resynth.py`; on Kokoro's male voice corrected toward
the female one, vowel differences fell by a quarter to two thirds). The voice stays yours.
Listen for which correction makes the biggest difference: that is the one to practice first.
Consonants and voicing can't be changed this way. The same corrected versions break the accent
score down (above).

A phone browser only allows the microphone over https (or on localhost), and the live levels
need it. Over plain http on a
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

Model names come from the accent's `accent.yaml`. The server starts a worker
(`src/schwazzle/mfa/worker.py`) with the Python of MFA's environment: it loads the models once
(about 10 s) and then aligns a recording in a few hundredths of a second. A word missing from
the dictionary gets a pronunciation guessed from its spelling by the g2p model (about 2 s, the
first time). The worker's Python is worked out from `SCHWAZZLE_MFA` (its last word `mfa`
replaced by `python`); set `SCHWAZZLE_MFA_PYTHON` if that is wrong. Without the worker the `mfa`
command is used: a few seconds per alignment, about a minute with an unknown word.

## Development

```
uv run ruff check --fix && uv run ruff format && uv run mypy && uv run pytest -q
uv run pytest -m slow   # also runs the real aligner (needs it installed)
```

While working on the page, run the server with reloading (the page and its scripts are read
fresh on each request; Python changes restart it):

```
uv run uvicorn schwazzle.web:default_app --factory --reload --reload-dir src
```

Test audio: `tests/data/arctic_a0007.wav` from CMU ARCTIC (license in
`tests/data/COPYING.cmu_arctic`).

## Phrases: intonation, rhythm, stress

Phrases shows one of three tabs at a time. prosody.py measures both recordings with the same
steps: strong syllables (the main stress of each content word; function words, accent.yaml,
are weak), each one's pitch peak, the nucleus (the last strong syllable) and the pitch fall
after it, and how short the weak vowels are next to the strong ones. Intonation draws pitch
only, strong syllables as dots and the nucleus as a ring; rhythm draws each syllable (vowel
to next vowel) with the strong ones in color. On the owner's 133 statements the native voice's
peaks stepped down (92%), its highest was never the nucleus, and it fell 2.4 semitones after
the nucleus (the owner: 0.7); its strong syllables were no more evenly spaced than the
owner's (both vary about 45%), so evenness is not shown. Full check is off the home screen,
still reachable from a take ("See every aspect of this take").
