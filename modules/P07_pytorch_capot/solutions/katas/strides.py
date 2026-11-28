"""P07 · Predict and check strides (P07.7).

Complete the functions in YOUR copy (mon_travail/P07_pytorch_capot/katas/strides.py), in
plain Python (no torch: the tests use PyTorch itself as the reference), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_strides.py -q

Vocabulary (P07 §1): a tensor is a STORAGE (a flat block of elements), a SHAPE, STRIDES
(how many storage elements to skip to move by one along each dimension) and a STORAGE
OFFSET (where element [0, 0, ...] is). Every stride and offset counts ELEMENTS, not bytes.
"""

from collections.abc import Sequence

Shape = tuple[int, ...]
Strides = tuple[int, ...]


def contiguous_strides(shape: Sequence[int]) -> Strides:
    """Return the strides of a contiguous (row-major, "C order") tensor of this shape.

    The last dimension has stride 1; each other dimension skips the product of the sizes of
    the dimensions after it. A size 0 counts as 1 in that product (PyTorch's convention).

    Examples
    --------
    >>> contiguous_strides((3, 4))
    (4, 1)
    >>> contiguous_strides((2, 3, 4))
    (12, 4, 1)
    >>> contiguous_strides(())
    ()
    """
    strides = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= max(size, 1)
    return tuple(reversed(strides))


def element_offset(
    index: Sequence[int], shape: Sequence[int], strides: Sequence[int], storage_offset: int = 0
) -> int:
    """Return the position in the storage of the element at `index`.

    position = storage_offset + sum(index[k] * strides[k]).

    Raises
    ------
    ValueError
        If index, shape and strides do not have the same length.
    IndexError
        If an index is negative or not smaller than the size of its dimension.

    Example
    -------
    >>> element_offset((1, 2), shape=(3, 4), strides=(4, 1))   # x[1, 2] of a 3 x 4 tensor
    6
    """
    if not len(index) == len(shape) == len(strides):
        raise ValueError(
            f"index, shape and strides must have the same length: "
            f"{len(index)}, {len(shape)}, {len(strides)}"
        )
    position = storage_offset
    for i, size, stride in zip(index, shape, strides, strict=True):
        if not 0 <= i < size:
            raise IndexError(f"index {i} is out of range for a dimension of size {size}")
        position += i * stride
    return position


def transpose_view(
    shape: Sequence[int], strides: Sequence[int], dim0: int, dim1: int
) -> tuple[Shape, Strides]:
    """Shape and strides of x.transpose(dim0, dim1): a view, the storage is not touched.

    Negative dims count from the end, as in PyTorch (-1 is the last dimension).

    Example
    -------
    >>> transpose_view((3, 4), (4, 1), 0, 1)
    ((4, 3), (1, 4))
    """
    ndim = len(shape)
    d0, d1 = dim0 % ndim, dim1 % ndim
    new_shape, new_strides = list(shape), list(strides)
    new_shape[d0], new_shape[d1] = new_shape[d1], new_shape[d0]
    new_strides[d0], new_strides[d1] = new_strides[d1], new_strides[d0]
    return tuple(new_shape), tuple(new_strides)


def slice_view(
    shape: Sequence[int],
    strides: Sequence[int],
    storage_offset: int,
    dim: int,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> tuple[Shape, Strides, int]:
    """Shape, strides and storage offset of x[..., start:stop:step, ...] along `dim`.

    start, stop and step follow Python's slice rules (None, values beyond the size, negative
    start or stop); step must be positive (PyTorch refuses negative steps).

    Raises
    ------
    ValueError
        If step is zero or negative.

    Example
    -------
    >>> slice_view((3, 4), (4, 1), 0, dim=1, start=1, stop=None, step=2)   # x[:, 1::2]
    ((3, 2), (4, 2), 1)
    """
    if step is not None and step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    first, last, by = slice(start, stop, step).indices(shape[dim])
    count = len(range(first, last, by))
    new_shape, new_strides = list(shape), list(strides)
    new_shape[dim] = count
    new_strides[dim] = strides[dim] * by
    new_offset = storage_offset + (first * strides[dim] if count > 0 else 0)
    return tuple(new_shape), tuple(new_strides), new_offset


def expand_view(
    shape: Sequence[int], strides: Sequence[int], new_shape: Sequence[int]
) -> tuple[Shape, Strides]:
    """Shape and strides of x.expand(*new_shape): broadcasting WITHOUT copying.

    Rules (those of PyTorch):
    - new_shape may have more dimensions than shape: the new ones are added at the FRONT;
    - -1 keeps the size of the existing dimension (not allowed for a new dimension);
    - an existing dimension that keeps its size (or gets -1) keeps its stride;
    - an existing dimension of size 1 can grow to any size: its stride then becomes 0 (every
      index reads the same element);
    - a new dimension gets the stride 0 (for a new dimension of size 1, PyTorch may put
      another value: the stride of a size-1 dimension is never used, and the tests do not
      check it);
    - any other change of size is impossible.

    Raises
    ------
    ValueError
        If new_shape has fewer dimensions than shape, or a size cannot be expanded.

    Example
    -------
    >>> expand_view((3, 1), (1, 1), (2, 3, 4))
    ((2, 3, 4), (0, 1, 0))
    """
    if len(new_shape) < len(shape):
        raise ValueError(f"cannot expand {tuple(shape)} to fewer dimensions {tuple(new_shape)}")
    extra = len(new_shape) - len(shape)
    out_shape, out_strides = [], []
    for k, target in enumerate(new_shape):
        if k < extra:  # a new leading dimension
            if target < 0:
                raise ValueError("-1 is not allowed for a new leading dimension")
            out_shape.append(target)
            out_strides.append(0)
            continue
        size, stride = shape[k - extra], strides[k - extra]
        if target in (-1, size):
            out_shape.append(size)
            out_strides.append(stride)
        elif size == 1:
            out_shape.append(target)
            out_strides.append(0)
        else:
            raise ValueError(
                f"the size {size} of dimension {k - extra} cannot be expanded to {target}"
            )
    return tuple(out_shape), tuple(out_strides)


def is_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Return True if a tensor with this shape and these strides is contiguous.

    PyTorch's definition: walking the dimensions from the last one, each dimension of size
    other than 1 must have exactly the stride of a contiguous tensor (1 for the last such
    dimension, then the product of the sizes after it). Dimensions of size 1 are ignored
    (their stride does not matter), and a tensor with no element is contiguous.

    Examples
    --------
    >>> is_contiguous((3, 4), (4, 1))
    True
    >>> is_contiguous((4, 3), (1, 4))      # a transposed 3 x 4 tensor
    False
    """
    if any(size == 0 for size in shape):
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides), strict=True):
        if size == 1:
            continue
        if stride != expected:
            return False
        expected *= size
    return True
