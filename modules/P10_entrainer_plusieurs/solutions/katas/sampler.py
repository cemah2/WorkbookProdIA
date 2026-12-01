"""P10 · Who reads what: the partition of a DistributedSampler (P10.8).

In data-parallel training, every rank must see a DIFFERENT part of the data at each
epoch. ``torch.utils.data.DistributedSampler`` does it: it draws one permutation of the
dataset (the same on every rank, thanks to a common seed), pads it so that it can be cut
evenly, and gives rank ``r`` one index out of ``world_size``, starting at ``r``. This kata
rewrites that rule, then checks a partition.

Run the tests:
    python -m pytest modules/P10_entrainer_plusieurs/tests/test_sampler.py -q
"""

import math
from collections import Counter

import torch


def shard_indices(
    n: int,
    world_size: int,
    rank: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
    epoch: int = 0,
    drop_last: bool = False,
) -> list[int]:
    """The indices that ``DistributedSampler`` gives to ``rank`` (exactly the same list).

    1. The order: if ``shuffle``, ``torch.randperm(n, generator=g)`` with a
       ``torch.Generator`` seeded with ``seed + epoch`` (``g.manual_seed(seed + epoch)``);
       otherwise ``0, 1, …, n - 1``.
    2. The length per rank: without ``drop_last``, ``ceil(n / world_size)``, and the order
       is PADDED by repeating its own first indices (as many times as needed) up to
       ``world_size`` times that length; with ``drop_last`` (and ``n`` not divisible),
       ``ceil((n - world_size) / world_size)``, and the order is CUT to ``world_size``
       times that length (the last indices are dropped).
    3. Rank ``r`` takes the indices at positions ``r, r + world_size, r + 2 * world_size…``

    Raises:
        ValueError: if ``world_size < 1`` or ``rank`` is not in ``0 … world_size - 1``.
    """
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"need 0 <= rank < world_size, got rank={rank}, world_size={world_size}")
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)  # same seed on every rank: same permutation
        order = torch.randperm(n, generator=generator).tolist()
    else:
        order = list(range(n))
    if drop_last and n % world_size != 0:
        per_rank = math.ceil((n - world_size) / world_size)
    else:
        per_rank = math.ceil(n / world_size)
    total = per_rank * world_size
    if total > len(order):  # pad with the order's own first indices, repeated if needed
        padding = total - len(order)
        order += (order * math.ceil(padding / len(order)))[:padding] if order else []
    order = order[:total]
    return order[rank:total:world_size]


def check_partition(shards: list[list[int]], n: int) -> dict[str, object]:
    """Describe how the shards of all the ranks cover the indices ``0 … n - 1``.

    Returns a dict:
    - ``"sizes"``: the length of each shard (list of ints);
    - ``"covered"``: True if every index of ``0 … n - 1`` appears in at least one shard;
    - ``"missing"``: how many indices of ``0 … n - 1`` appear in no shard;
    - ``"duplicates"``: how many extra copies there are in total (a value seen 3 times
      counts 2), whether in one shard or across shards, out-of-range values included;
    - ``"disjoint"``: True if no value appears twice (``duplicates == 0``);
    - ``"out_of_range"``: how many OCCURRENCES are not in ``0 … n - 1`` (``[9, 9]`` counts 2).
    Examples: ``check_partition([[0, 2, 4], [1, 3, 0]], 5)`` → sizes ``[3, 3]``, covered,
    0 missing, 1 duplicate (the padding: index 0 twice), not disjoint, 0 out of range;
    ``check_partition([[0, 1], [1, 7], [9, 9]], 5)`` → sizes ``[2, 2, 2]``, not covered,
    3 missing (2, 3, 4), 2 duplicates (1 and 9), not disjoint, 3 out of range (7, 9, 9).
    """
    counts = Counter(i for shard in shards for i in shard)
    valid = {i: c for i, c in counts.items() if 0 <= i < n}
    duplicates = sum(c - 1 for c in counts.values())
    return {
        "sizes": [len(shard) for shard in shards],
        "covered": len(valid) == n,
        "missing": n - len(valid),
        "duplicates": duplicates,
        "disjoint": duplicates == 0,
        "out_of_range": sum(c for i, c in counts.items() if not 0 <= i < n),
    }
