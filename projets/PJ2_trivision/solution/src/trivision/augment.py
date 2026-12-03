"""Data augmentation on whole uint8 batches, on the CPU, before the transfer to the device."""

import torch
import torch.nn.functional as F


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
    if images.dtype != torch.uint8 or images.dim() != 4 or images.shape[1] != 3:
        raise ValueError(f"expected uint8 images (N, 3, H, W), got {images.dtype} "
                         f"{tuple(images.shape)}")  # fmt: skip
    n, _, height, width = images.shape
    if not 0 <= max_shift < min(height, width):
        raise ValueError(f"max_shift must be in [0, {min(height, width)}), got {max_shift}")
    out = images.clone()
    if flip:
        mirrored = torch.rand(n, generator=generator) < 0.5
        out[mirrored] = out[mirrored].flip(-1)
    if max_shift:
        shifts = torch.randint(-max_shift, max_shift + 1, (n, 2), generator=generator)
        pad = (max_shift, max_shift, max_shift, max_shift)
        padded = F.pad(out, pad, mode="replicate")  # the border pixels, repeated
        for i, (dy, dx) in enumerate(shifts.tolist()):
            top, left = max_shift - dy, max_shift - dx
            out[i] = padded[i, :, top : top + height, left : left + width]
    return out
