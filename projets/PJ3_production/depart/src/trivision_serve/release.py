"""The release gate: does a candidate model meet the budget? Its manifest, and its checks (J2).

    uv run python -m trivision_serve.release check artifacts/int8 --version v2 \\
        --reference artifacts/fp32
    uv run python -m trivision_serve.release verify releases/v2.json model

``check`` measures the reference model once and the candidate three times (bench.py: a
fresh process each time, the threads of the budget; the MEDIAN of the three runs counts,
because the p99 of one run on a shared machine is noisy), compares their predictions on the
validation images, applies YOUR ``check_budget``, and writes ``manifest.json`` in the
candidate's folder with YOUR ``build_manifest``. Its exit code is 0 if the candidate passes,
1 otherwise: a script, or a CI job, stops on it.

``verify`` checks a model folder against a manifest with YOUR ``verify_artifacts``, exit
code 1 on any problem: the release workflow runs it before building an image, and the API
runs the same function at start-up, before it says it is ready.

A MANIFEST is the identity card of one version of the model: what it is (the SHA-256 and
size of each shipped file), where it comes from (lineage), what it was measured to do, on
which machine, against which budget, and the verdict. It is versioned in git
(``releases/vN.json``); the heavy files go to a GitHub Release (cahier des charges, J4).
"""

import argparse
import dataclasses  # noqa: F401 (for the code you write)
import datetime
import json
import re  # noqa: F401 (for the code you write)
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from trivision_serve.bench import measure_in_child
from trivision_serve.config import BUDGET_FILE, ModelBudget, load_budget

SHIPPED_FILES = ("model.onnx", "reference.npz")  # what the API needs, what the image holds
TOLERANCE = 1e-9  # floats: 0.892 - 0.01 is 0.8820000000000001, and 0.882 must pass


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file's bytes, in hexadecimal (64 characters), read by chunks of 1 MiB
    (a model can be larger than the memory you want to spend on it).

    Example: the SHA-256 of an empty file is ``e3b0c442…b855``.
    """
    raise NotImplementedError("PJ3 J2")


def check_budget(
    measures: Mapping[str, Any], budget: ModelBudget, reference_accuracy: float
) -> list[str]:
    """The lines of the budget that the candidate breaks; an empty list means it passes.

    Args:
        measures: the candidate's measures (bench.py, plus ``agreement``): at least
            ``threads``, ``p99_ms``, ``accuracy``, ``agreement`` and ``peak_rss_mb``.
        budget: the ``model`` section of conf/budget.yaml.
        reference_accuracy: the validation accuracy of the reference model (fp32), measured
            the same way, at the same time.

    Returns:
        One line per broken rule, in THIS order, with exactly these formats (``p99`` and the
        others are the measures; two decimals for milliseconds, three for shares, none for
        megabytes):
        1. ``"p99 latency {p99:.2f} ms > {budget.p99_ms:.2f} ms"``
        2. ``"accuracy {acc:.3f} < {budget.min_accuracy:.3f} (floor)"``
        3. ``"accuracy {acc:.3f} < {limit:.3f} (reference {ref:.3f} - {drop:.3f})"``, where
           ``limit = reference_accuracy - budget.max_accuracy_drop``
        4. ``"agreement {agreement:.3f} < {budget.min_agreement:.3f}"``
        5. ``"peak memory {rss:.0f} MB > {budget.max_rss_mb:.0f} MB"``
        A value EQUAL to its limit passes: compare with ``TOLERANCE`` (break the rule only
        if ``value > limit + TOLERANCE`` for a maximum, ``value < limit - TOLERANCE`` for a
        minimum).

    Raises:
        ValueError: ``"missing measure: <key>"`` for the first key missing, in the order
            above (threads, p99_ms, accuracy, agreement, peak_rss_mb); and
            ``"measured with <t> threads, the budget is for <n>"`` if
            ``measures["threads"] != budget.threads`` (a measure with other threads says
            nothing about the budget).
    """
    raise NotImplementedError("PJ3 J2")


def build_manifest(
    version: str,
    folder: Path,
    measures: Mapping[str, Any],
    budget: ModelBudget,
    violations: Sequence[str],
    lineage: Mapping[str, Any],
) -> dict[str, Any]:
    """The manifest of a candidate model folder, as a dict ready for ``json.dumps``.

    Returns, with the keys in this order:
        - ``"version"``: ``version``;
        - ``"verdict"``: ``"pass"`` if ``violations`` is empty, else ``"fail"``;
        - ``"violations"``: the list of violations (a new list);
        - ``"files"``: for each name of ``SHIPPED_FILES``, in that order,
          ``{"sha256": sha256_of(file), "bytes": its size in bytes}``;
        - ``"measures"``: a copy of ``measures`` (a plain dict);
        - ``"budget"``: the budget as a dict (``dataclasses.asdict``);
        - ``"lineage"``: a copy of ``lineage`` (a plain dict).

    Raises:
        ValueError: if ``version`` is not ``v`` followed by a number without leading zero
            (``v1``, ``v12``; not ``1``, ``v0``, ``v01``, ``v2-int8``): it becomes a git
            tag and the tag of the image, and the canary check sorts versions by number;
            or if a file of ``SHIPPED_FILES`` is missing from ``folder``
            (``"<folder>: <name> is missing"``).
    """
    raise NotImplementedError("PJ3 J2")


def verify_artifacts(manifest: Mapping[str, Any], folder: Path) -> list[str]:
    """What is wrong with a model folder, compared with its manifest; empty if nothing.

    Checks, and the problem lines, in this order:
    1. the verdict: ``"verdict is '<verdict>': this model did not pass the release gate"``
       if ``manifest.get("verdict")`` is not ``"pass"`` (``'…'``: the value's ``repr``);
    2. the list of files: ``"the manifest lists no files"`` if ``"files"`` is missing or
       empty (an empty list would let ANY folder through);
    3. then, for each file of ``manifest["files"]``, in alphabetical order of names, AT MOST
       one line, the first that applies:
       - ``"<name>: missing"`` if ``folder / name`` is not a file;
       - ``"<name>: <n> bytes, expected <m>"`` if its size differs;
       - ``"<name>: SHA-256 <first 12 hex digits>..., expected <first 12>..."`` if its
         SHA-256 differs (three dots, ASCII).
    Files of the folder that the manifest does not list are ignored (manifest.json itself).
    """
    raise NotImplementedError("PJ3 J2")


# --- Provided: the command line -------------------------------------------------------------


def git_state() -> dict[str, Any]:
    """The commit of THIS repository (trivision-serve) and whether it has uncommitted changes."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("rev-parse", "HEAD")
    return {"serve_commit": commit or None, "serve_dirty": bool(git("status", "--porcelain"))}


def compare(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    """Agreement of the predicted classes, and the largest difference of the logits."""
    return {
        "agreement": round(float((reference.argmax(1) == candidate.argmax(1)).mean()), 4),
        "max_abs_logit_diff": round(float(np.abs(reference - candidate).max()), 4),
    }


def combine(runs: list[dict]) -> dict:
    """The measures of several runs of the same model: the MEDIAN of each duration and
    throughput (one slow run, a neighbour on the machine, should not decide alone), the
    LARGEST memory peak, and the p99 of every run, to see the noise."""
    combined = dict(runs[0])
    for key in ("load_s", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "batch32_img_s"):
        combined[key] = round(float(np.median([run[key] for run in runs])), 3)
    combined["peak_rss_mb"] = max(run["peak_rss_mb"] for run in runs)
    combined["p99_ms_runs"] = [run["p99_ms"] for run in runs]
    return combined


def print_table(rows: dict[str, dict]) -> None:
    columns = [("p50_ms", "p50 ms"), ("p99_ms", "p99 ms"), ("batch32_img_s", "b32 img/s"),
               ("accuracy", "accuracy"), ("agreement", "agreement"),
               ("peak_rss_mb", "RSS MB"), ("size_mb", "MB"), ("load_s", "load s")]  # fmt: skip
    print("model".ljust(16) + "".join(f"{title:>11}" for _, title in columns))
    for name, m in rows.items():
        print(name[:16].ljust(16) + "".join(f"{m.get(key, '-')!s:>11}" for key, _ in columns))


def check(args: argparse.Namespace) -> int:
    budget = load_budget(args.budget)
    with tempfile.TemporaryDirectory() as tmp:
        ref_logits, cand_logits = Path(tmp) / "reference.npy", Path(tmp) / "candidate.npy"
        print(f"measuring the reference {args.reference} ({budget.threads} threads)...")
        reference = measure_in_child(args.reference, budget.threads, args.data, ref_logits,
                                     args.iters)  # fmt: skip
        runs = []
        for run in range(args.repeats):
            print(f"measuring the candidate {args.candidate} ({budget.threads} threads, "
                  f"run {run + 1}/{args.repeats})...")  # fmt: skip
            runs.append(measure_in_child(args.candidate, budget.threads, args.data,
                                         cand_logits, args.iters))  # fmt: skip
        candidate = combine(runs)
        candidate.update(compare(np.load(ref_logits), np.load(cand_logits)))
    reference["agreement"] = 1.0
    print(f"machine: {candidate['machine']}")
    spread = ", ".join(f"{v:.2f}" for v in candidate["p99_ms_runs"])
    print(f"p99 of the candidate's {args.repeats} runs: {spread} ms (median "
          f"{candidate['p99_ms']:.2f})")  # fmt: skip
    print_table({f"{args.reference.name} (ref)": reference, args.candidate.name: candidate})

    violations = check_budget(candidate, budget, reference["accuracy"])
    export_file = args.candidate / "export.json"
    lineage = json.loads(export_file.read_text(encoding="utf-8")) if export_file.exists() else {}
    lineage.update(git_state())
    lineage.update({
        "training_run": args.training_run,
        "reference": {"folder": str(args.reference), "accuracy": reference["accuracy"],
                      "p99_ms": reference["p99_ms"]},
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    })  # fmt: skip
    manifest = build_manifest(args.version, args.candidate, candidate, budget, violations, lineage)
    path = args.candidate / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if lineage["serve_dirty"]:
        print("warning: uncommitted changes in this repository: commit, then measure again "
              "before you publish this version")  # fmt: skip
    print(f"budget ({args.budget}): p99 <= {budget.p99_ms} ms, accuracy >= "
          f"{budget.min_accuracy} and >= reference - {budget.max_accuracy_drop}, agreement >= "
          f"{budget.min_agreement}, peak memory <= {budget.max_rss_mb} MB")  # fmt: skip
    for line in violations:
        print(f"  FAIL {line}")
    print(f"verdict {args.version}: {manifest['verdict'].upper()} -> {path}")
    return 0 if manifest["verdict"] == "pass" else 1


def verify(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    problems = verify_artifacts(manifest, args.folder)
    for line in problems:
        print(f"PROBLEM {line}")
    if problems:
        return 1
    names = ", ".join(manifest["files"])
    print(f"OK {manifest['version']}: {names} match {args.manifest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The release gate of TriVision")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("check", help="measure a candidate against the budget")
    one.add_argument("candidate", type=Path, help="the candidate's model folder")
    one.add_argument("--version", required=True, help="v1, v2, ... (the future git tag)")
    one.add_argument("--reference", type=Path, required=True, help="the fp32 model folder")
    one.add_argument("--budget", type=Path, default=BUDGET_FILE)
    one.add_argument("--data", type=Path, default=Path("data"))
    one.add_argument("--iters", type=int, default=1000, help="timed calls of one image")
    one.add_argument("--repeats", type=int, default=3, help="runs of the candidate (median)")
    one.add_argument("--training-run", default=None, help="the MLflow run id of your PJ2 run")
    two = commands.add_parser("verify", help="check a model folder against a manifest")
    two.add_argument("manifest", type=Path)
    two.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    return check(args) if args.command == "check" else verify(args)


if __name__ == "__main__":
    sys.exit(main())
