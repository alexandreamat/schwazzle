# Randomised bench

Short phrases by Kokoro voices, LibriSpeech readers (natives) and speechocean762's
Mandarin speakers (learners, scored by experts), as recorded and through random
recording setups (bench/channel.py). Made by `uv run pytest -m bench`.

| check | measures | value | pass mark | cases | |
|---|---|---|---|---|---|
| natives-not-refused | natives through good setups refused | 0.00 | <= 0 | 186 | pass |
| bad-setups-do-not-mislead | natives' takes through bad setups scored more than 10 points off the clean take | 0.01 | <= 0.05 | 67 | pass |
| natives-score-high | natives' median score, as recorded | 98.00 | >= 90 | 128 | pass |
| setup-changes-little | points a good setup moves a native's score (median) | 1.48 | <= 5 | 58 | pass |
| fair-setup-changes-little | points a fair setup moves a native's score (median) | 1.67 | <= 10 | 116 | pass |
| habits-within-tolerance | habits natives show more often than their tolerance (as recorded) | 0.00 | <= 0 | 30 | pass |
| learners-below-natives | chance a native speaker scores above a learner (AUC) | 0.89 | >= 0.85 | 86 | pass |
| agrees-with-experts | rank agreement with speechocean762's experts, per speaker (Spearman) | 0.78 | >= 0.5 | 30 | pass |
| agrees-with-experts-per-line | the same, per sentence | 0.43 | >= 0.3 | 180 | pass |

## Refused takes, by setup

| tier | trials | refused | why |
|---|---|---|---|
| good | 366 | 0 |  |
| fair | 131 | 15 | CLIPPED 13, TOO-NOISY 2 |
| bad | 67 | 44 | CLIPPED 36, TOO-NOISY 8 |

## Habits: share of chances that were hits

A habit's tolerance is how often natives may show it. Natives above it, or
learners no higher than natives, mean the habit measures something else.

| habit | tolerance | native clean | native good | native fair | learner clean |
|---|---|---|---|---|---|
| th | 35% | 9% (181) | 10% (73) | 19% (176) | 70% (126) |
| r (not counted) | 25% | 1% (175) | 1% (70) | 5% (178) | 27% (94) |
| v (not counted) | 25% | 1% (80) | 3% (32) | 5% (83) | 28% (64) |
| z | 75% | 14% (92) | 26% (38) | 29% (93) | 40% (86) |
| sh-ch (not counted) | 25% | 1% (82) | 0% (41) | 7% (81) | 13% (46) |
| y | 25% | 0% (23) | 0% (10) | 9% (22) | 5% (42) |
| h (not counted) | 25% | 0% (68) | 3% (31) | 2% (61) | 20% (80) |
| ng (not counted) | 25% | 0% (53) | 0% (28) | 16% (44) | 51% (37) |
| final-consonants | 25% | 1% (681) | 1% (290) | 4% (630) | 10% (672) |
| vowel-before-s | 25% | 0% (24) | 0% (9) | 0% (29) | 0% (12) |
| vowel-after-consonant | 25% | 0% (797) | 1% (337) | 2% (746) | 11% (778) |
| kit (not counted) | 35% | 31% (121) | 27% (52) | 28% (118) | 53% (109) |
| fleece **over** (not counted) | 35% | 40% (93) | 50% (36) | 51% (82) | 50% (88) |
| dress | 75% | 42% (117) | 38% (58) | 46% (108) | 62% (91) |
| trap **over** (not counted) | 35% | 53% (123) | 70% (57) | 56% (117) | 68% (101) |
| strut | 45% | 36% (77) | 37% (35) | 44% (68) | 65% (103) |
| lot-thought | 85% | 39% (118) | 42% (53) | 52% (112) | 58% (103) |
| foot-goose (not counted) | 35% | 31% (80) | 19% (31) | 34% (70) | 55% (100) |
| nurse | 35% | 11% (18) | 12% (8) | 0% (16) | 40% (25) |
| schwa | 65% | 26% (384) | 26% (157) | 32% (359) | 56% (291) |
| flat-diphthongs | 60% | 31% (131) | 37% (49) | 47% (114) | 53% (143) |
| final-devoicing (not counted) | 25% | 11% (141) | 23% (53) | 14% (145) | 27% (135) |
| weak-vowels-long | 35% | 12% (702) | 11% (301) | 12% (641) | 38% (523) |
| lengthening-before-voiced | 45% | 9% (97) | 13% (45) | 10% (91) | 29% (110) |
| word-stress **over** (not counted) | 30% | 32% (280) | 30% (132) | 31% (252) | 37% (167) |
| even-rhythm | 35% | 27% (128) | 19% (58) | 22% (116) | 37% (168) |
| flat-pitch | 25% | 10% (128) | 17% (58) | 9% (116) | 52% (180) |
| no-final-fall | 25% | 6% (31) | 0% (9) | 16% (32) | 60% (15) |
| main-emphasis **over** (not counted) | 35% | 53% (32) | 44% (18) | 80% (25) | 65% (75) |
| pauses | 25% | 1% (1041) | 0% (451) | 1% (966) | 5% (1050) |

## Speakers, lines as recorded judged together

| who | speakers | score p10 | median | p90 |
|---|---|---|---|---|
| synthetic | 16 | 96 | 99 | 100 |
| native | 40 | 95 | 97 | 100 |
| learner | 30 | 83 | 90 | 97 |

## speechocean762: experts' mean score against Schwazzle's

| experts (0-10) | speakers | Schwazzle median |
|---|---|---|
| 0-6 | 8 | 83 |
| 6-7 | 4 | 89 |
| 7-8 | 6 | 90 |
| 8-9 | 11 | 92 |
| 9-10 | 1 | 98 |
