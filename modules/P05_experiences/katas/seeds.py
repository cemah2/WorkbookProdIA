"""P05 · Fix every source of randomness of an experiment (P05.7).

Complete seed_everything in YOUR copy (mon_travail/P05_experiences/katas/seeds.py), then run:

    python -m pytest modules/P05_experiences/tests/test_seeds.py -q
"""

from __future__ import annotations

import numpy as np


def seed_everything(seed: int) -> np.random.Generator:
    """Seed the random number generators used in an experiment, and return a NumPy generator.

    Parameters
    ----------
    seed : int
        The seed, between 0 and 2**32 - 1 (the range accepted by NumPy's global generator).

    Returns
    -------
    np.random.Generator
        A new generator, np.random.default_rng(seed): the one your own code should use.

    What must be seeded (in this order)
    -----------------------------------
    1. Python's module random (random.seed);
    2. NumPy's global generator (np.random.seed): old code and some libraries still draw
       from it with np.random.rand, np.random.shuffle...;
    3. the environment variable PYTHONHASHSEED, set to str(seed). It does NOT change the
       current process (Python reads it at start-up), but every Python process launched
       from this one (a worker, a subprocess) inherits it: their hash() of strings, and so
       the order of their sets, become reproducible;
    4. PyTorch, if it is installed (module P07): torch.manual_seed(seed). Import it inside
       the function, in a try/except ImportError: the function must work without PyTorch.

    Raises
    ------
    TypeError
        If seed is not an int (a bool is refused too, although bool is a subclass of int).
    ValueError
        If seed is outside [0, 2**32 - 1].

    Examples
    --------
    >>> rng = seed_everything(42)
    >>> int(rng.integers(0, 100))
    8
    """
    raise NotImplementedError("P05.7")
