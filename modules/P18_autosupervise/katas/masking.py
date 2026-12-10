"""P18.8 · The masking of MAE: cut images into patches, hide most of them, put the visible
ones back in place, and compute the loss on the hidden ones only.

Kata: replace each ``raise NotImplementedError`` with your code.

Conventions: those of the MAE code (K. He et al., 2022) and of ``ViTMAEForPreTraining`` in
Hugging Face transformers.
"""

from __future__ import annotations

import torch


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Cut images into square patches, each flattened into one vector.

    Args:
        images: shape (B, C, H, W), with H and W multiples of patch_size.
        patch_size: the side p of a patch, in pixels.

    Returns:
        Shape (B, L, p * p * C) with ``L = (H // p) * (W // p)``. Patches are listed row by row
        (left to right, then top to bottom); inside a patch, values are ordered by pixel row,
        then pixel column, then channel (the order of ViTMAE).

    Raises:
        ValueError: if images is not 4D, if patch_size < 1, or if H or W is not a multiple of
            patch_size.
    """
    raise NotImplementedError("P18.8")


def unpatchify(patches: torch.Tensor, patch_size: int, height: int, width: int) -> torch.Tensor:
    """The inverse of ``patchify``: rebuild images of size height × width.

    Args:
        patches: shape (B, L, p * p * C) with ``L = (height // p) * (width // p)``.
        patch_size: p.
        height, width: the size of the images, multiples of p.

    Returns:
        Shape (B, C, height, width); ``unpatchify(patchify(x, p), p, H, W)`` equals x.

    Raises:
        ValueError: if the shapes are not consistent.
    """
    raise NotImplementedError("P18.8")


def random_masking(
    tokens: torch.Tensor,
    mask_ratio: float,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MAE's random masking: keep a random subset of the tokens of each image.

    Args:
        tokens: shape (B, L, D), one row per patch.
        mask_ratio: the fraction of tokens to hide, in [0, 1).
        noise: optional, shape (B, L): one random number per token; the tokens with the
            smallest noise are kept. If None, ``torch.rand(B, L, generator=generator)``.
        generator: the random generator used when noise is None.

    Returns:
        ``(kept, mask, ids_restore)``:
        - kept: shape (B, L_keep, D) with ``L_keep = int(L * (1 - mask_ratio))`` (truncated),
          the kept tokens in increasing order of their noise;
        - mask: shape (B, L), float, 0 for a kept token and 1 for a hidden one, in the
          original order of the tokens;
        - ids_restore: shape (B, L), long, the permutation that puts the shuffled sequence
          back in the original order (``argsort`` of the shuffle).

    Raises:
        ValueError: if tokens is not 3D, if mask_ratio is outside [0, 1), or if noise does not
            have shape (B, L).
    """
    raise NotImplementedError("P18.8")


def restore_sequence(
    kept: torch.Tensor, mask_token: torch.Tensor, ids_restore: torch.Tensor
) -> torch.Tensor:
    """What MAE's decoder does first: put the kept tokens back in place, a mask token elsewhere.

    Args:
        kept: shape (B, L_keep, D), as returned by ``random_masking`` (after the encoder).
        mask_token: shape (D,), the learned vector that stands for a hidden patch.
        ids_restore: shape (B, L), as returned by ``random_masking``.

    Returns:
        Shape (B, L, D): position j holds the kept token of patch j if patch j was kept,
        ``mask_token`` otherwise.

    Raises:
        ValueError: if the shapes are not consistent.
    """
    raise NotImplementedError("P18.8")


def mae_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    norm_pix: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """MAE's reconstruction loss: mean squared error on the hidden patches only.

    Args:
        pred: the decoder's prediction, shape (B, L, P) with P = p * p * C.
        target: the true patches, ``patchify(images, p)``, shape (B, L, P).
        mask: shape (B, L), 1 for a hidden patch, 0 for a visible one.
        norm_pix: if True, each target patch is first normalized with its own mean and
            variance (``torch.var`` by default: Bessel's correction, a division by P - 1 rather
            than P, the "ddof" of workbookMaths M02c): ``(target - mean) / sqrt(var + eps)``.
        eps: added to the variance.

    Returns:
        A scalar tensor: the squared error averaged over the P values of each patch, then
        averaged over the hidden patches only (``sum(loss * mask) / sum(mask)``).

    Raises:
        ValueError: if the shapes are not consistent, or if no patch is hidden.
    """
    raise NotImplementedError("P18.8")
