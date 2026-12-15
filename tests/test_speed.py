"""How long a take keeps you waiting, with the real models: a warm analysis of a sentence
must stay quick, or this fails (see SENTENCE_BUDGET)."""

import os
import shlex
import shutil
import time
from pathlib import Path

import pytest
from conftest import SAMPLE_TEXT, SAMPLE_WAV

from schwazzle.accent import load
from schwazzle.align import MFA_ENV
from schwazzle.api import Practice

# seconds for a warm analysis of the sample sentence (about 3 s of speech): a word takes
# well under it, a paragraph about four times it
SENTENCE_BUDGET = 1.5


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which(shlex.split(os.environ.get(MFA_ENV, "mfa"))[0]) is None,
    reason=f"Montreal Forced Aligner not installed (`mfa` on PATH, or set {MFA_ENV})",
)
def test_a_warm_take_is_quick(tmp_path: Path) -> None:
    practice = Practice(tmp_path, load())
    practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)  # loads the models and makes the reference
    start = time.perf_counter()
    practice.attempt(SAMPLE_TEXT, SAMPLE_WAV)
    took = time.perf_counter() - start
    assert took < SENTENCE_BUDGET, f"a warm take took {took:.2f} s (budget {SENTENCE_BUDGET} s)"
