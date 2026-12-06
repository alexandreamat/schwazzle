"""Command line: one subcommand per pipeline step (see README, Plan).

A thin front end: it parses arguments, calls `schwazzle.api` and formats the result.
"""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import parselmouth

from schwazzle.align import AlignmentError
from schwazzle.api import analyze_recording
from schwazzle.measure import Analysis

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
        step.add_argument("audio", type=Path, help="WAV file")
        if name == "analyze":
            step.add_argument("text", nargs="?", help="transcript (not needed with --alignment)")
            step.add_argument(
                "--alignment", type=Path, help="TextGrid with words and phones; skips MFA"
            )
            step.add_argument(
                "--save-alignment", type=Path, help="keep MFA's TextGrid here (to reuse or fix)"
            )
            step.add_argument(
                "--formant-ceiling",
                type=float,
                metavar="HZ",
                help="highest formant frequency to look under (default: 5000 for a low "
                "voice, 5500 otherwise)",
            )
            step.add_argument("--format", choices=["table", "csv", "json"], default="table")
        elif name != "score":
            step.add_argument("text", help="transcript of the recording")
        if name in ("compare", "resynth"):
            step.add_argument("--ref", required=True, help="reference WAV file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "analyze":
        print(f"schwazzle {args.command}: not implemented yet", file=sys.stderr)
        return 2
    if args.text is None and args.alignment is None:
        parser.error("analyze needs the transcript or --alignment")
    try:
        result = analyze_recording(
            args.audio,
            args.text,
            alignment=args.alignment,
            save_alignment=args.save_alignment,
            formant_ceiling=args.formant_ceiling,
        )
    except (AlignmentError, parselmouth.PraatError, OSError, ValueError) as e:
        print(f"schwazzle analyze: {e}", file=sys.stderr)
        return 1
    write_analysis(result, args.format, sys.stdout)
    return 0


def write_analysis(result: Analysis, fmt: str, out: TextIO) -> None:
    rows = result.rows()
    if fmt == "json":
        json.dump(result.to_dict(), out, indent=1)
        out.write("\n")
    elif fmt == "csv":
        writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    else:
        s = result.settings
        out.write(
            f"# pitch range {s.pitch_floor:.0f}-{s.pitch_ceiling:.0f} Hz, "
            f"formant ceiling {s.formant_ceiling:.0f} Hz\n"
        )
        out.write(_table(rows))


def _table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    cells = [list(rows[0])] + [["-" if v is None else str(v) for v in r.values()] for r in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(cells[0]))]

    # Text columns left-aligned, numbers right-aligned.
    def line(row: list[str]) -> str:
        pairs = enumerate(zip(row, widths, strict=True))
        return "  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in pairs)

    return "\n".join(line(row) for row in cells) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
