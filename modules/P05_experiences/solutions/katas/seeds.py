"""P05 · Fix every source of randomness of an experiment (P05.7, reference)."""

from __future__ import annotations

import os
import random

import numpy as np

MAX_SEED = 2**32 - 1  # np.random.seed accepts 0 .. 2**32 - 1


def seed_everything(seed: int) -> np.random.Generator:
    """Seed the random number generators used in an experiment (see the stub)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}, got {seed}")
    random.seed(seed)
    np.random.seed(seed)  # the legacy global generator, still used by some libraries
    os.environ["PYTHONHASHSEED"] = str(seed)  # inherited by the child processes only
    try:
        import torch  # noqa: PLC0415 (optional dependency, imported only if present)
    except ImportError:  # PyTorch arrives with module P07
        pass
    else:
        torch.manual_seed(seed)  # seeds the CPU and every GPU
    return np.random.default_rng(seed)
