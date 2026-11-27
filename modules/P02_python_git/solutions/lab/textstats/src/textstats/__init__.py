"""textstats: the most frequent words of a text file."""

from textstats.cli import main
from textstats.core import tokenize, word_frequencies

__all__ = ["main", "tokenize", "word_frequencies"]
