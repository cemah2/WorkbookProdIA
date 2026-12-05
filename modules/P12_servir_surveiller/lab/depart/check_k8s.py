"""Check Kubernetes manifests with YOUR kata P12.10 before applying them (steps G and I).

    python check_k8s.py k8s/trivision.yaml k8s/canary.yaml

Prints the problems found, one per line, and exits with the status 1 if there is any
(a script that calls it, like deploy.sh, stops there), 0 otherwise.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas
from manifest import check_manifests, load_manifests  # noqa: E402  (YOUR kata P12.10)


def main() -> int:
    docs = []
    for name in sys.argv[1:]:
        docs += load_manifests(Path(name).read_text(encoding="utf-8"))
    problems = check_manifests(docs)
    for problem in problems:
        print(f"PROBLEM {problem}")
    kinds = ", ".join(sorted({d.get("kind", "?") for d in docs}))
    print(f"{len(docs)} documents ({kinds}): {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
