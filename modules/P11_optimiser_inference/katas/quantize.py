"""P11 · Quantize and dequantize, per tensor and per channel (P11.7).

int8 stores each value in one byte: a real x becomes an integer q = round(x / scale) + zero_point,
clamped to [qmin, qmax], and is read back as (q - zero_point) * scale (P07 §2, P11 §3). The
scale and the zero point come from the range [x_min, x_max] that must be represented: per
tensor (one pair for the whole tensor) or per channel (one pair per output channel of a weight).

Run the tests:
    python -m pytest modules/P11_optimiser_inference/tests/test_quantize.py -q
"""

import torch

Number = float | int


def affine_params(
    x_min: float, x_max: float, *, qmin: int = -128, qmax: int = 127, symmetric: bool = False
) -> tuple[float, int]:
    """The ``(scale, zero_point)`` that map the real range ``[x_min, x_max]`` onto ``[qmin, qmax]``.

    1. The range is first widened to contain 0: ``x_min = min(x_min, 0)``, ``x_max = max(x_max,
       0)``, so that the real 0 (zero padding, the output of a ReLU) is exactly representable.
    2. Asymmetric (default): ``scale = (x_max - x_min) / (qmax - qmin)`` and ``zero_point =
       qmin - round(x_min / scale)``, clamped to ``[qmin, qmax]``.
    3. Symmetric (``symmetric=True``, for signed integers): ``zero_point = 0`` and ``scale =
       max(|x_min|, |x_max|) / qmax``, so that -a and +a map to -qmax and +qmax.
    4. If the scale is 0 (the range is [0, 0]), use ``scale = 1.0``; check it right after
       computing the scale, BEFORE the zero point (which divides by the scale).

    ``round`` is Python's ``round`` (halves to the even integer, like ``torch.round``). The
    scale is returned as a Python float, the zero point as a Python int.

    Raises:
        ValueError: if ``x_min > x_max``, if ``qmin >= qmax``, or if ``symmetric`` is True
            and ``qmin >= 0`` (an unsigned range has no symmetric form here).

    Example:
        >>> affine_params(-1.0, 3.0, qmin=0, qmax=255)   # 4 / 255 per step, 0 -> 64
        (0.01568627450980392, 64)
        >>> affine_params(-1.0, 0.5, symmetric=True)      # 1 / 127 per step
        (0.007874015748031496, 0)
    """
    raise NotImplementedError("P11.7")


def quantize(
    x: torch.Tensor,
    scale: Number | torch.Tensor,
    zero_point: int | torch.Tensor,
    *,
    qmin: int = -128,
    qmax: int = 127,
    axis: int | None = None,
) -> torch.Tensor:
    """The integers ``q = clamp(round(x / scale) + zero_point, qmin, qmax)``, as ``torch.int32``.

    Per tensor (``axis=None``): ``scale`` and ``zero_point`` are numbers. Per channel: they
    are 1-D tensors with one value per index of dimension ``axis`` of ``x`` (for a convolution
    weight of shape ``(C_out, C_in, kH, kW)``, ``axis=0`` and ``C_out`` values).

    ``round`` sends halves to the even integer (``torch.round``), like
    ``torch.quantize_per_tensor``. Compute in float64 to avoid rounding errors of ``x / scale``
    on the halves.
    """
    raise NotImplementedError("P11.7")


def dequantize(
    q: torch.Tensor,
    scale: Number | torch.Tensor,
    zero_point: int | torch.Tensor,
    *,
    axis: int | None = None,
) -> torch.Tensor:
    """The reals ``(q - zero_point) * scale``, as float32 (``axis`` as in ``quantize``)."""
    raise NotImplementedError("P11.7")


def per_channel_params(
    w: torch.Tensor, *, axis: int = 0, qmin: int = -128, qmax: int = 127, symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """One ``(scale, zero_point)`` per index of dimension ``axis`` of ``w``, with ``affine_params``.

    The range of channel c is the min and max of ``w`` over every dimension except ``axis``.
    Returns two 1-D tensors of length ``w.shape[axis]``: the scales (``torch.float64``) and
    the zero points (``torch.int64``). Symmetric by default: weights are centered on 0, and
    int8 inference engines expect a zero point of 0 for weights.
    """
    raise NotImplementedError("P11.7")


def round_trip_error(
    w: torch.Tensor, *, per_channel: bool, axis: int = 0, symmetric: bool = True
) -> float:
    """The MEAN of ``|dequantize(quantize(w)) - w|``, int8 parameters taken from ``w`` itself.

    Per channel: ``per_channel_params(w, axis=axis, symmetric=symmetric)``. Per tensor:
    ``affine_params(w.min(), w.max(), symmetric=symmetric)``. Integers in [-128, 127].
    Returns a Python float: the average error of one weight (the largest error, set by the
    widest channel, would hide what the narrow channels lose).
    """
    raise NotImplementedError("P11.7")
