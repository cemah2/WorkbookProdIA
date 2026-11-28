"""P05 lab: what the scripts of the lab share (data, fingerprint, git, versions, katas).

Your katas are imported from ../katas (mon_travail/P05_experiences/katas): the lab uses
YOUR seed_everything, TrainConfig, log_training_run and make_objective.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

KATAS = Path(__file__).resolve().parents[1] / "katas"
sys.path.insert(0, str(KATAS))

# skops (the format MLflow uses for scikit-learn models) must be told which types to trust:
# the trees of a forest are stored as sklearn.tree._tree.Tree (P05 §5).
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def load_data() -> tuple[np.ndarray, np.ndarray]:
    """The 1,797 handwritten digits (8 x 8 pixels) shipped with scikit-learn: X (1797, 64), y."""
    return load_digits(return_X_y=True)


def split(X, y, *, test_size: float, seed: int, stratify: bool = True):
    """The test set is put aside once, and used only at the very end (P05 §6)."""
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y if stratify else None
    )


def data_fingerprint(X: np.ndarray, y: np.ndarray) -> str:
    """SHA-256 of the arrays (values, shape and type): the same data, the same fingerprint."""
    h = hashlib.sha256()
    for array in (X, y):
        h.update(str((array.shape, array.dtype.str)).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def git_info(path: Path = KATAS) -> dict[str, str]:
    """The commit of the repository that contains path, and whether it has uncommitted changes.

    "Dirty" means: `git status --porcelain` lists something, i.e. a tracked file was modified
    OR a new untracked (and not ignored) file appeared, anywhere in the repository.
    """

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, text=True, check=False
        )
        return done.stdout.strip()

    commit = git("rev-parse", "HEAD") or "unknown"
    dirty = "true" if git("status", "--porcelain") else "false"
    return {"git_commit": commit, "git_dirty": dirty}


def environment() -> dict[str, str]:
    """The versions that can change a result."""
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
    }
