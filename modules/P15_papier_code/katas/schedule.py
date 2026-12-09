"""P15 · The learning-rate schedule of Bag of Tricks: linear warmup, then cosine (P15.9).

He et al. 2019, "Bag of Tricks for Image Classification with
Convolutional Neural Networks" (arXiv 1812.01187):

- §3.1, warmup (after Goyal et al. 2017): "assume we will use the first m batches (e.g. 5
  data epochs) to warm up, and the initial learning rate is η, then at batch i, 1 ≤ i ≤ m,
  we will set the learning rate to be iη/m";
- §5.1, equation (1): "Assume the total number of batches is T (the warmup stage is
  ignored), then at batch t, the learning rate ηt is computed as ηt = ½(1 + cos(tπ/T))η".

Run the tests (a few seconds):
    python -m pytest modules/P15_papier_code/tests/test_schedule.py -q
"""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def warmup_cosine_lr(
    step: int, base_lr: float, warmup_steps: int, total_steps: int, eta_min: float = 0.0
) -> float:
    """Learning rate of the batch number ``step`` (0, 1, 2, …: the paper's i = step + 1).

    With ``m = warmup_steps`` and ``T = total_steps - warmup_steps`` (the cosine batches):

    - warmup, ``step < m``: ``base_lr · (step + 1) / m`` (the first batch already learns,
      batch ``m - 1`` reaches ``base_lr``);
    - cosine, ``m <= step < total_steps``: with ``t = step - m`` (0 at the first cosine
      batch), ``eta_min + (base_lr - eta_min) · (1 + cos(π t / T)) / 2``;
    - after the end, ``step >= total_steps``: ``eta_min``.

    ``eta_min = 0`` gives the paper's equation; ``warmup_steps = 0`` gives a cosine alone,
    equal to PyTorch's ``CosineAnnealingLR(T_max=total_steps, eta_min=eta_min)``.

    Raises:
        ValueError: if ``step`` < 0, ``warmup_steps`` < 0, ``total_steps <= warmup_steps``,
            ``base_lr`` < 0 or ``eta_min`` < 0.

    Example:
        >>> [round(warmup_cosine_lr(s, 1.0, 2, 6), 3) for s in range(7)]
        [0.5, 1.0, 1.0, 0.854, 0.5, 0.146, 0.0]
    """
    raise NotImplementedError("P15.9")


class WarmupCosineLR(LRScheduler):
    """A PyTorch scheduler that applies ``warmup_cosine_lr`` to every parameter group.

    Use it like any scheduler, with ONE ``scheduler.step()`` after each ``optimizer.step()``
    (one step per batch, not per epoch)::

        scheduler = WarmupCosineLR(optimizer, warmup_steps=390, total_steps=15 * 390)
        for x, y in batches:
            loss = ...; loss.backward(); optimizer.step(); optimizer.zero_grad()
            scheduler.step()

    Right after construction, each group's ``"lr"`` is the learning rate of batch 0; after k
    calls to ``step()``, that of batch k. The peak of each group is its learning rate when the
    scheduler was created (``self.base_lrs``, from ``group["initial_lr"]``). Being a subclass
    of ``LRScheduler``, it inherits ``get_last_lr()``, ``state_dict()`` and
    ``load_state_dict()``: a training resumed from a checkpoint continues the same curve.

    Raises:
        ValueError: as ``warmup_cosine_lr`` (checked in the constructor).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        # set your attributes BEFORE super().__init__(optimizer, last_epoch)
        raise NotImplementedError("P15.9")

    def get_lr(self) -> list[float]:
        """The learning rate of each group for the batch number ``self.last_epoch``."""
        raise NotImplementedError("P15.9")
