"""P18.6 · Contrastive losses: SimCLR's InfoNCE, CLIP's and SigLIP's image-text losses,
and the prompt ensemble of zero-shot classification.

Kata: replace each ``raise NotImplementedError`` with your code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401 (you will need it)


def info_nce(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.5) -> torch.Tensor:
    """SimCLR's InfoNCE loss (also called NT-Xent) for a batch of N pairs of views.

    Args:
        z1: the projections of the first view of each image, shape (N, D).
        z2: the projections of the second view of the same images, shape (N, D):
            ``z1[i]`` and ``z2[i]`` come from the same image (a *positive pair*).
        temperature: the temperature tau > 0 that divides the cosine similarities.

    Returns:
        A scalar tensor: the mean, over the 2N views, of the cross-entropy that asks each view
        to pick its partner among the 2N - 1 other views of the batch.

    The 2N vectors ``torch.cat([z1, z2])`` are normalized to length 1; the similarity of views
    a and b is ``cos(a, b) / temperature``. For view a, the loss is
    ``-log(exp(s(a, p)) / sum over b != a of exp(s(a, b)))``, where p is its partner (row i of
    z1 goes with row i of z2, and the other way round). A view is never compared with itself.
    Differentiable with respect to z1 and z2.

    Raises:
        ValueError: if z1 and z2 are not 2D tensors of the same shape, if N < 2 (no negative
            at all), or if the temperature is not positive.
    """
    raise NotImplementedError("P18.6")


def clip_loss(
    image_embeds: torch.Tensor, text_embeds: torch.Tensor, logit_scale: float | torch.Tensor
) -> torch.Tensor:
    """CLIP's symmetric contrastive loss for N (image, caption) pairs.

    Args:
        image_embeds: the image embeddings, shape (N, D); row i goes with caption i.
        text_embeds: the caption embeddings, shape (N, D).
        logit_scale: the multiplier s > 0 of the cosines (CLIP stores log s and learns it;
            pass s itself here, a float or a scalar tensor).

    Returns:
        A scalar tensor: the mean of two cross-entropies on the (N, N) matrix of
        ``s * cos(image i, caption j)``: each image must pick its caption among the N captions
        (rows), and each caption its image among the N images (columns).

    Raises:
        ValueError: if the two tensors are not 2D tensors of the same shape.
    """
    raise NotImplementedError("P18.6")


def siglip_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: float | torch.Tensor,
    logit_bias: float | torch.Tensor,
) -> torch.Tensor:
    """SigLIP's sigmoid loss: every (image, caption) pair is its own yes-or-no question.

    Args:
        image_embeds: the image embeddings, shape (N, D); row i goes with caption i.
        text_embeds: the caption embeddings, shape (N, D).
        logit_scale: the multiplier t > 0 of the cosines (pass t itself, not its logarithm).
        logit_bias: the bias b added to every logit (SigLIP starts it at -10).

    Returns:
        A scalar tensor: with ``z_ij = t * cos(image i, caption j) + b`` and the label
        ``y_ij = +1`` if i == j else ``-1``, the loss is
        ``-(1/N) * sum over all i, j of log(sigmoid(y_ij * z_ij))``: a sum over the N * N pairs,
        divided by N (not by N * N), as in the paper and in transformers.

    Raises:
        ValueError: if the two tensors are not 2D tensors of the same shape.
    """
    raise NotImplementedError("P18.6")


def prompt_ensemble(text_embeds: torch.Tensor) -> torch.Tensor:
    """The zero-shot head built from several prompt templates per class.

    Args:
        text_embeds: the text embeddings of C classes written with T templates each
            ("a photo of {}.", "a blurry photo of {}."…), shape (C, T, D).

    Returns:
        The head, shape (C, D): each text embedding normalized to length 1, averaged over the
        T templates of its class, and the mean normalized to length 1 again. Row c is the
        direction of class c; the zero-shot logits of normalized images u are ``s * u @ head.T``.

    Raises:
        ValueError: if text_embeds is not a 3D tensor.
    """
    raise NotImplementedError("P18.6")
