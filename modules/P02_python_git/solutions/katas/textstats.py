"""P02 · textstats: reference implementation of the word frequencies and of the CLI."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

WORD = re.compile(r"[^\W_]+")  # Provided: a run of letters or digits (accents included)


def tokenize(text: str) -> list[str]:
    """Provided: the words of ``text``, lower-cased, in order."""
    return WORD.findall(text.lower())


def word_frequencies(
    text: str, top: int | None = None, min_length: int = 1
) -> list[tuple[str, int]]:
    """Count the words of ``text`` and return the most frequent ones (P02.7).

    See the stub (katas/textstats.py) for the full contract.
    """
    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    if min_length < 1:
        raise ValueError(f"min_length must be at least 1, got {min_length}")
    counts = Counter(word for word in tokenize(text) if len(word) >= min_length)
    # Sort key: decreasing count (hence the minus sign), then the word itself.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked if top is None else ranked[:top]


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


if __name__ == "__main__":  # run as a script: python textstats.py FILE ...
    raise SystemExit(main())
