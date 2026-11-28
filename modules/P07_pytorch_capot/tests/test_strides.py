"""Tests of P07.7 (modules/P07_pytorch_capot/katas/strides.py): shapes, strides, offsets.

Oracle: PyTorch itself (tensor.stride(), storage_offset(), is_contiguous())."""

import itertools
import random

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def random_shapes(n: int, seed: int = 0) -> list[tuple[int, ...]]:
    rng = random.Random(seed)
    shapes = [(), (5,), (3, 4), (2, 3, 4), (2, 0, 3), (1, 1), (4, 1, 3), (0,)]
    for _ in range(n):
        shapes.append(tuple(rng.randint(1, 5) for _ in range(rng.randint(1, 4))))
    return shapes


def test_contiguous_strides_match_pytorch(kata):
    contiguous_strides = kata("strides").contiguous_strides
    for shape in random_shapes(30):
        expected = torch.empty(shape).stride()
        got = contiguous_strides(shape)
        if tuple(got) != expected:
            fail(f"contiguous_strides({shape}) : attendu {expected}, obtenu {got}")


def test_element_offset_matches_storage(kata):
    element_offset = kata("strides").element_offset
    base = torch.arange(60.0)
    views = {
        "x (3, 4)": base[:12].view(3, 4),
        "x.t()": base[:12].view(3, 4).t(),
        "x[1:, ::2]": base[:20].view(4, 5)[1:, ::2],
        "x.permute(2, 0, 1)": base[:24].view(2, 3, 4).permute(2, 0, 1),
    }
    for name, view in views.items():
        for index in itertools.product(*(range(s) for s in view.shape)):
            got = element_offset(index, view.shape, view.stride(), view.storage_offset())
            expected = int(view[index].item())  # base[i] == i: the value is its position
            if got != expected:
                fail(f"element_offset({index}) pour {name} : attendu {expected}, obtenu {got}")
                return


def test_element_offset_rejects_bad_input(kata, expect_error):
    element_offset = kata("strides").element_offset
    expect_error(
        IndexError, lambda: element_offset((3, 0), (3, 4), (4, 1)), "index 3 sur une taille 3"
    )
    expect_error(IndexError, lambda: element_offset((-1, 0), (3, 4), (4, 1)), "index négatif")
    expect_error(ValueError, lambda: element_offset((1,), (3, 4), (4, 1)), "index trop court")


def test_transpose_view_matches_pytorch(kata):
    transpose_view = kata("strides").transpose_view
    x = torch.empty(2, 3, 4, 5)
    for d0, d1 in [(0, 1), (1, 3), (0, -1), (-2, -1), (2, 2)]:
        expected = x.transpose(d0, d1)
        got = transpose_view(x.shape, x.stride(), d0, d1)
        want = (tuple(expected.shape), expected.stride())
        if (tuple(got[0]), tuple(got[1])) != want:
            fail(
                f"transpose_view(..., {d0}, {d1}) d'un (2, 3, 4, 5) : attendu {want}, obtenu {got}"
            )


def test_slice_view_matches_pytorch(kata):
    slice_view = kata("strides").slice_view
    x = torch.empty(6, 7)[1:, 2:]  # start from a view that already has an offset
    cases = [
        (0, 1, None, None),
        (1, None, None, 2),
        (1, 1, 5, 3),
        (0, -3, None, None),
        (1, 2, 100, None),
        (0, 4, 2, None),
        (1, None, -1, 2),
    ]
    for dim, start, stop, step in cases:
        index = [slice(None)] * 2
        index[dim] = slice(start, stop, step)
        expected = x[tuple(index)]
        want = (tuple(expected.shape), expected.stride(), expected.storage_offset())
        got = slice_view(x.shape, x.stride(), x.storage_offset(), dim, start, stop, step)
        if expected.numel() == 0:  # the offset of an empty view does not matter
            want, got = want[:2], tuple(got)[:2]
        if (tuple(got[0]), tuple(got[1]), *got[2:]) != want:
            fail(f"slice_view dim={dim} [{start}:{stop}:{step}] : attendu {want}, obtenu {got}")


def test_slice_view_rejects_negative_step(kata, expect_error):
    slice_view = kata("strides").slice_view
    expect_error(ValueError, lambda: slice_view((5,), (1,), 0, 0, None, None, -1), "pas négatif")


def test_expand_view_matches_pytorch(kata):
    expand_view = kata("strides").expand_view
    x = torch.empty(3, 1, 2)
    for target in [(3, 4, 2), (5, 3, 6, 2), (-1, 7, -1), (2, 3, 1, 2), (3, 1, 2)]:
        expected = x.expand(*target)
        want = (tuple(expected.shape), expected.stride())
        got = expand_view(x.shape, x.stride(), target)
        if (tuple(got[0]), tuple(got[1])) != want:
            fail(f"expand_view((3, 1, 2), {target}) : attendu {want}, obtenu {got}")


def test_expand_view_rejects_impossible_shapes(kata, expect_error):
    expand_view = kata("strides").expand_view
    expect_error(
        ValueError, lambda: expand_view((3, 1, 2), (2, 2, 1), (3, 2, 3)), "taille 2 vers 3"
    )
    expect_error(ValueError, lambda: expand_view((3, 4), (4, 1), (4,)), "moins de dimensions")


def test_is_contiguous_matches_pytorch(kata):
    is_contiguous = kata("strides").is_contiguous
    base = torch.empty(2, 3, 4)
    views = {
        "x": base,
        "x.transpose(0, 1)": base.transpose(0, 1),
        "x[:, :1]": base[:, :1],
        "x[:1]": base[:1],
        "x[:, :, ::2]": base[:, :, ::2],
        "x[1]": base[1],
        "x.permute(2, 0, 1)": base.permute(2, 0, 1),
        "x[0, :, :1]": base[0, :, :1],
        "x[0, :1].t()": base[0, :1].t(),
        "x.expand(5, 2, 3, 4)": base.expand(5, 2, 3, 4),
        "x[:, :0]": base[:, :0],
        "x.unsqueeze(1)": base.unsqueeze(1),
    }
    for name, view in views.items():
        got = is_contiguous(view.shape, view.stride())
        if got != view.is_contiguous():
            fail(
                f"is_contiguous pour {name} (forme {tuple(view.shape)}, pas {view.stride()}) : "
                f"attendu {view.is_contiguous()}, obtenu {got}"
            )
