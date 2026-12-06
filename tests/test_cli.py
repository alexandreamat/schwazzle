import csv
import io
import json

import pytest
from conftest import SAMPLE_TEXTGRID, SAMPLE_WAV

from schwazzle.cli import STEPS, build_parser, main


def test_every_step_is_a_subcommand() -> None:
    parser = build_parser()
    for name in STEPS:
        args = ["x.wav"] if name == "score" else ["x.wav", "hello"]
        if name in ("compare", "resynth"):
            args += ["--ref", "ref.wav"]
        assert parser.parse_args([name, *args]).command == name


def test_unimplemented_step_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["score", "x.wav"]) == 2
    assert "not implemented" in capsys.readouterr().err


def analyze(capsys: pytest.CaptureFixture[str], fmt: str) -> str:
    argv = ["analyze", str(SAMPLE_WAV), "--alignment", str(SAMPLE_TEXTGRID), "--format", fmt]
    assert main(argv) == 0
    return capsys.readouterr().out


def test_analyze_table(capsys: pytest.CaptureFixture[str]) -> None:
    lines = analyze(capsys, "table").splitlines()
    assert lines[0].startswith("# pitch range")
    assert lines[1].split()[:2] == ["word", "phone"]
    assert len(lines) == 2 + 38


def test_analyze_csv(capsys: pytest.CaptureFixture[str]) -> None:
    rows = list(csv.DictReader(io.StringIO(analyze(capsys, "csv"))))
    assert len(rows) == 38 and rows[0]["phone"] == "AE1"


def test_analyze_json(capsys: pytest.CaptureFixture[str]) -> None:
    data = json.loads(analyze(capsys, "json"))
    assert data["settings"]["formant_ceiling"] == 5000
    assert data["phones"][16]["phone"] == "S" and data["phones"][16]["f0_hz"] is None


def test_analyze_needs_text_or_alignment(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_:
        main(["analyze", str(SAMPLE_WAV)])
    assert exit_.value.code == 2
    assert "transcript or --alignment" in capsys.readouterr().err


def test_analyze_reports_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(SAMPLE_WAV), "--alignment", "missing.TextGrid"]) == 1
    assert capsys.readouterr().err.startswith("schwazzle analyze:")
