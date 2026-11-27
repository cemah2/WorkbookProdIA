"""Command-line interface: textstats FILE [--top N] [--min-length N] [--json]."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from textstats.core import word_frequencies


def _positive_int(text: str) -> int:
    """argparse type: an integer >= 1 (argparse turns the error into a usage message)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of ``textstats FILE [--top N] [--min-length N] [--json]`` (P02.8)."""
    parser = argparse.ArgumentParser(
        prog="textstats", description="Most frequent words of a UTF-8 text file."
    )
    parser.add_argument("file", type=Path, help="path of a UTF-8 text file")
    parser.add_argument(
        "--top", type=_positive_int, default=10, help="number of words (default: 10)"
    )
    parser.add_argument(
        "--min-length", type=_positive_int, default=1, help="ignore shorter words (default: 1)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code (P02.8).

    See the stub (katas/textstats.py) for the full contract.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits on --help (code 0) and on errors (code 2)
        return exc.code if isinstance(exc.code, int) else 2
    if not args.file.is_file():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 1
    text = args.file.read_text(encoding="utf-8")
    frequencies = word_frequencies(text, top=args.top, min_length=args.min_length)
    if args.json:
        print(json.dumps([{"word": w, "count": c} for w, c in frequencies], ensure_ascii=False))
    else:
        for word, count in frequencies:
            print(f"{word}\t{count}")
    return 0
