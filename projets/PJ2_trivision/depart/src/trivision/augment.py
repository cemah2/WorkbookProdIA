"""Data augmentation on whole uint8 batches, on the CPU, before the transfer to the device."""

import torch
import torch.nn.functional as F  # noqa: F401 (for the code you write)


def augment_batch(
    images: torch.Tensor,
    generator: torch.Generator,
    *,
    flip: bool = True,
    max_shift: int = 8,
) -> torch.Tensor:
    """Randomly mirror and shift each image of a batch.

    Args:
        images: uint8 tensor (N, 3, H, W), on the CPU.
        generator: the only source of randomness (same generator state -> same output).
        flip: mirror each image left-right with probability 1/2.
        max_shift: shift each image by dx, dy pixels, each drawn uniformly in
            [-max_shift, max_shift]; the border pixels are repeated to fill the gap
            ("replicate" padding: the white background of TriVision's photos).

    Returns:
        A new uint8 tensor of the same shape; ``images`` is left unchanged.

    Raises:
        ValueError: if ``images`` is not a uint8 tensor (N, 3, H, W), or ``max_shift`` < 0
            or >= min(H, W).

    Example:
        >>> g = torch.Generator().manual_seed(0)
        >>> augment_batch(torch.zeros(4, 3, 96, 128, dtype=torch.uint8), g).shape
        torch.Size([4, 3, 96, 128])
    """
    raise NotImplementedError("PJ2 J1")
