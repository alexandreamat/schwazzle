"""Command line: one subcommand per pipeline step (see README, Plan)."""

import argparse
import sys
from collections.abc import Sequence

STEPS = {
    "analyze": "measure formants, pitch, intensity and duration per phone",
    "compare": "deviations per phone against a reference recording",
    "score": "accent classifier score",
    "resynth": "your recording, corrected toward the reference",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="schwazzle", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in STEPS.items():
        step = sub.add_parser(name, help=help_text)
        step.add_argument("audio", help="WAV file")
        if name != "score":
            step.add_argument("text", help="transcript of the recording")
        if name in ("compare", "resynth"):
            step.add_argument("--ref", required=True, help="reference WAV file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"schwazzle {args.command}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
