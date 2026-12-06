import os
import shlex
import shutil
from pathlib import Path

import pytest
from conftest import SAMPLE_TEXT, SAMPLE_TEXTGRID, SAMPLE_WAV, write_textgrid

from schwazzle.accent import load
from schwazzle.align import MFA_ENV, AlignmentError, align_mfa, read_textgrid


def test_read_textgrid_drops_pauses() -> None:
    a = read_textgrid(SAMPLE_TEXTGRID)
    assert [w.label for w in a.words] == SAMPLE_TEXT.lower().rstrip(".").split()
    assert len(a.phones) == 38
    assert a.phones[0].label == "AE1" and a.phones[0].start == pytest.approx(0.40)
    assert all(p.label and p.duration > 0 for p in a.phones)
    assert a.word_at(1.65) == "see"
    assert a.word_at(0.1) == ""  # leading pause


def test_read_textgrid_needs_both_tiers(tmp_path: Path) -> None:
    path = write_textgrid(tmp_path / "w.TextGrid", {"words": [(0, 1, "hi")]})
    with pytest.raises(AlignmentError, match="no 'phones' tier"):
        read_textgrid(path)


def test_read_textgrid_reports_unknown_words(tmp_path: Path) -> None:
    path = write_textgrid(
        tmp_path / "spn.TextGrid",
        {
            "words": [(0, 0.5, "hello"), (0.5, 1, "schwazzle")],
            "phones": [(0, 0.2, "HH"), (0.2, 0.5, "OW1"), (0.5, 1, "spn")],
        },
    )
    with pytest.raises(AlignmentError, match="no pronunciation for schwazzle"):
        read_textgrid(path)


def test_missing_mfa_explains_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MFA_ENV, "no-such-mfa-command")
    with pytest.raises(AlignmentError, match="conda create"):
        align_mfa(SAMPLE_WAV, SAMPLE_TEXT, acoustic_model="x", dictionary="x")


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which(shlex.split(os.environ.get(MFA_ENV, "mfa"))[0]) is None,
    reason=f"Montreal Forced Aligner not installed (`mfa` on PATH, or set {MFA_ENV})",
)
def test_mfa_reproduces_saved_alignment(tmp_path: Path) -> None:
    saved = tmp_path / "out.TextGrid"
    models = load().aligner
    a = align_mfa(
        SAMPLE_WAV,
        SAMPLE_TEXT,
        acoustic_model=models.acoustic_model,
        dictionary=models.dictionary,
        save_to=saved,
    )
    ref = read_textgrid(SAMPLE_TEXTGRID)
    assert [p.label for p in a.phones] == [p.label for p in ref.phones]
    assert max(abs(p.start - q.start) for p, q in zip(a.phones, ref.phones, strict=True)) < 0.02
    assert read_textgrid(saved) == a
