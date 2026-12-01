"""P08 · A Dataset, a collate_fn and a batch sampler for variable-length sequences (P08.7).

Each object on a TriVision conveyor goes under a weighing bar that takes one reading every
10 ms: a short object gives few readings, a long one many. The readings, turned into integer
codes, form a sequence of variable length; the label is the class of the object. The default
collate of the DataLoader stacks tensors of equal shapes only, so these sequences need:

* a map-style Dataset (``SequenceDataset``);
* a collate function that pads them into one tensor (``pad_collate``) and a padding mask;
* a batch sampler that groups sequences of similar lengths, to pad less
  (``BucketBatchSampler``).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_sequences.py -q
"""

import math
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Dataset, Sampler


class SequenceDataset(Dataset):
    """Map-style dataset of variable-length integer sequences, each with a class label.

    Args:
        sequences: a list of sequences; each sequence is a non-empty list of ints.
        labels: one int label per sequence.

    Raises:
        ValueError: if ``sequences`` and ``labels`` have different lengths, or if a
            sequence is empty.

    ``len(dataset)`` is the number of sequences; ``dataset[i]`` returns
    ``(torch.tensor(sequences[i], dtype=torch.int64), labels[i])``: a 1-D int64 tensor of
    shape ``(L_i,)`` and the label as a Python int.

    Example:
        >>> ds = SequenceDataset([[5, 2, 9], [7]], [1, 0])
        >>> len(ds), ds[1]
        (2, (tensor([7]), 0))
    """

    def __init__(self, sequences: Sequence[Sequence[int]], labels: Sequence[int]) -> None:
        if len(sequences) != len(labels):
            raise ValueError(
                f"{len(sequences)} sequences but {len(labels)} labels: one label per sequence"
            )
        for i, sequence in enumerate(sequences):
            if len(sequence) == 0:
                raise ValueError(f"sequence {i} is empty")
        # converted once here, not at every __getitem__
        self.sequences = [torch.tensor(s, dtype=torch.int64) for s in sequences]
        self.labels = [int(label) for label in labels]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.sequences[index], self.labels[index]


def pad_collate(
    batch: Sequence[tuple[torch.Tensor, int]], pad_value: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn a list of ``(sequence, label)`` pairs into three batch tensors.

    Args:
        batch: the examples chosen by the DataLoader, in its order; each sequence is a
            1-D int64 tensor of shape ``(L_i,)``.
        pad_value: the value written after the end of the shorter sequences.

    Returns:
        ``(padded, lengths, labels)``:
        * ``padded``: int64, shape ``(N, L_max)``; row ``i`` holds sequence ``i`` followed by
          ``pad_value`` up to ``L_max`` (padding on the right; the order is kept, no sorting);
        * ``lengths``: int64, shape ``(N,)``, the true length of each sequence;
        * ``labels``: int64, shape ``(N,)``.

    Raises:
        ValueError: if the batch is empty.

    Example:
        >>> padded, lengths, labels = pad_collate([(torch.tensor([5, 2, 9]), 1),
        ...                                        (torch.tensor([7]), 0)])
        >>> padded
        tensor([[5, 2, 9],
                [7, 0, 0]])
        >>> lengths, labels
        (tensor([3, 1]), tensor([1, 0]))
    """
    if len(batch) == 0:
        raise ValueError("cannot collate an empty batch")
    sequences = [sequence for sequence, _ in batch]
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.int64)
    padded = torch.full((len(batch), int(lengths.max())), pad_value, dtype=torch.int64)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = sequence
    labels = torch.tensor([label for _, label in batch], dtype=torch.int64)
    return padded, lengths, labels


def padding_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Boolean mask of the real positions: ``mask[i, t]`` is True iff ``t < lengths[i]``.

    Args:
        lengths: int64 tensor of shape ``(N,)``.
        max_len: number of columns; defaults to ``lengths.max()``. Must be at least
            ``lengths.max()``.

    Returns:
        A bool tensor of shape ``(N, max_len)``.

    Raises:
        ValueError: if ``max_len`` is smaller than the longest length.

    Example:
        >>> padding_mask(torch.tensor([3, 1]))
        tensor([[ True,  True,  True],
                [ True, False, False]])
    """
    longest = int(lengths.max()) if len(lengths) else 0
    if max_len is None:
        max_len = longest
    if max_len < longest:
        raise ValueError(f"max_len={max_len} is shorter than the longest sequence ({longest})")
    positions = torch.arange(max_len)  # (max_len,)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)  # broadcast to (N, max_len)


class BucketBatchSampler(Sampler[list[int]]):
    """Batch sampler that puts sequences of similar lengths in the same batch.

    Give it to a DataLoader as ``batch_sampler=`` (and then no ``batch_size``, ``shuffle``
    nor ``sampler``). Algorithm:

    1. sort the indices by length (ties: by index, so the result is deterministic);
    2. cut this sorted list into consecutive batches of ``batch_size`` indices (the last
       batch may be smaller; with ``drop_last=True`` it is dropped if incomplete);
    3. if ``shuffle``: shuffle the **order of the batches** (not their content) with a
       ``torch.Generator`` seeded with ``seed + epoch``; otherwise keep the batches in
       increasing length order.

    Args:
        lengths: the length of each example of the dataset, in index order.
        batch_size: number of indices per batch (at least 1).
        shuffle: shuffle the order of the batches at every epoch.
        seed: base seed of the shuffle.
        drop_last: drop the last batch if it is incomplete.

    ``set_epoch(epoch)`` chooses the epoch (0 by default): the same ``(seed, epoch)`` always
    gives the same batches in the same order; another epoch gives another order.
    ``len(sampler)`` is the number of batches: ``ceil(n / batch_size)``, or
    ``n // batch_size`` with ``drop_last``.

    Raises:
        ValueError: if ``batch_size`` is smaller than 1.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        order = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i], i))
        batches = [order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        batches = self._batches()
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            permutation = torch.randperm(len(batches), generator=generator).tolist()
            batches = [batches[k] for k in permutation]
        yield from batches

    def __len__(self) -> int:
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)
