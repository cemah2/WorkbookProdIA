# textstats

The most frequent words of a UTF-8 text file, from the command line.

```console
$ textstats book.txt --top 3
le	4
et	2
rat	2
$ textstats book.txt --top 2 --json
[{"word": "le", "count": 4}, {"word": "et", "count": 2}]
```

Options: `--top N` (number of words, default 10), `--min-length N` (ignore shorter words),
`--json` (JSON output). Exit codes: 0 success, 1 file not found, 2 invalid arguments.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv/ with the locked dependencies
uv run pre-commit install    # run the checks before every commit
uv run ruff check . && uv run ruff format --check . && uv run mypy src
uv run pytest                # tests, with the coverage report
```

The continuous integration (`.github/workflows/ci.yml`) runs the same checks with Python 3.13
and 3.14 on every push to `main` and on every pull request.
