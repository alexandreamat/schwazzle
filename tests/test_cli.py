import pytest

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
