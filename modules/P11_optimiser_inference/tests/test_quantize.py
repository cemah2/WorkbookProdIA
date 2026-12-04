"""Tests of P11.7 (katas/quantize.py): affine quantization, per tensor and per channel.

Oracles: torch.quantize_per_tensor, torch.quantize_per_channel (their int_repr), and
torch.fake_quantize_per_tensor_affine (the round trip); the parameters are checked against
values computed by hand."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


@pytest.mark.parametrize(
    ("args", "kwargs", "want"),
    [
        ((-1.0, 3.0), {"qmin": 0, "qmax": 255}, (4 / 255, 64)),
        ((-1.0, 0.5), {"symmetric": True}, (1 / 127, 0)),
        ((2.0, 6.0), {"qmin": 0, "qmax": 255}, (6 / 255, 0)),
        ((-4.0, -1.0), {"qmin": 0, "qmax": 255}, (4 / 255, 255)),
        ((-0.3, 1.0), {}, (1.3 / 255, -69)),
        ((0.0, 0.0), {}, (1.0, -128)),
        ((0.0, 0.0), {"symmetric": True}, (1.0, 0)),
    ],
)
def test_affine_params(kata, args, kwargs, want):
    scale, zero_point = kata("quantize").affine_params(*args, **kwargs)
    if not isinstance(zero_point, int):
        fail(f"affine_params{args} : attendu un point zéro de type int, obtenu "
             f"{type(zero_point).__name__}")  # fmt: skip
    if scale != pytest.approx(want[0], rel=1e-9) or zero_point != want[1]:
        fail(f"affine_params{args}, {kwargs} : attendu (échelle {want[0]:.6g}, point zéro "
             f"{want[1]}), obtenu ({scale:.6g}, {zero_point})")  # fmt: skip


def test_affine_params_refuses_bad_ranges(kata, expect_error):
    m = kata("quantize")
    expect_error(ValueError, lambda: m.affine_params(1.0, -1.0), "affine_params(1.0, -1.0)")
    expect_error(ValueError, lambda: m.affine_params(-1.0, 1.0, qmin=5, qmax=5),
                 "affine_params avec qmin = qmax = 5")  # fmt: skip
    expect_error(ValueError, lambda: m.affine_params(-1.0, 1.0, qmin=0, qmax=255, symmetric=True),
                 "affine_params symétrique avec qmin = 0")  # fmt: skip


def test_quantize_per_tensor_like_pytorch(kata):
    m = kata("quantize")
    torch.manual_seed(0)
    x = torch.randn(1000) * 3
    for dtype, qmin, qmax, scale, zp in [(torch.qint8, -128, 127, 0.03, 4),
                                         (torch.quint8, 0, 255, 0.05, 128)]:  # fmt: skip
        want = torch.quantize_per_tensor(x, scale, zp, dtype).int_repr().to(torch.int32)
        got = m.quantize(x, scale, zp, qmin=qmin, qmax=qmax)
        if got.dtype != torch.int32:
            fail(f"quantize : attendu des entiers torch.int32, obtenu {got.dtype}")
        bad = (got != want).nonzero().flatten()
        if len(bad):
            i = int(bad[0])
            fail(f"quantize({float(x[i]):.4f}, échelle {scale}, point zéro {zp}, "
                 f"[{qmin}, {qmax}]) : attendu {int(want[i])}, obtenu {int(got[i])} "
                 f"({len(bad)} valeurs différentes sur 1000)")  # fmt: skip


def test_quantize_rounds_halves_to_even_and_clamps(kata):
    q = kata("quantize").quantize(torch.tensor([0.5, 1.5, 2.5, -0.5, 300.0, -300.0]), 1.0, 0)
    want = [0, 2, 2, 0, 127, -128]
    if q.tolist() != want:
        fail(f"quantize([0.5, 1.5, 2.5, -0.5, 300, -300], 1, 0) : attendu {want}, "
             f"obtenu {q.tolist()}")  # fmt: skip


def test_round_trip_like_fake_quantize(kata):
    m = kata("quantize")
    torch.manual_seed(1)
    x = torch.randn(500)
    scale, zp = 0.02, -3
    want = torch.fake_quantize_per_tensor_affine(x, scale, zp, -128, 127)
    got = m.dequantize(m.quantize(x, scale, zp), scale, zp)
    if got.dtype != torch.float32:
        fail(f"dequantize : attendu des réels torch.float32, obtenu {got.dtype}")
    if not torch.allclose(got, want, atol=1e-6):
        i = int((got - want).abs().argmax())
        fail(f"dequantize(quantize(x)) pour x = {float(x[i]):.5f} : attendu {float(want[i]):.5f}, "
             f"obtenu {float(got[i]):.5f}")  # fmt: skip


def test_quantize_per_channel_like_pytorch(kata):
    m = kata("quantize")
    torch.manual_seed(2)
    w = torch.randn(4, 3, 3, 3) * torch.tensor([0.1, 1.0, 5.0, 0.01]).view(4, 1, 1, 1)
    for axis in (0, 1):
        n = w.shape[axis]
        scales = torch.linspace(0.01, 0.05, n, dtype=torch.float64)
        zps = torch.arange(n) - 1
        want = torch.quantize_per_channel(w, scales, zps, axis, torch.qint8).int_repr()
        got = m.quantize(w, scales, zps, axis=axis)
        if got.shape != w.shape or not torch.equal(got, want.to(torch.int32)):
            fail(f"quantize par canal (axis={axis}) : attendu les entiers de "
                 f"torch.quantize_per_channel, obtenu {int((got != want).sum())} valeurs "
                 f"différentes sur {w.numel()}")  # fmt: skip
        back = m.dequantize(got, scales, zps, axis=axis)
        want_back = torch.quantize_per_channel(w, scales, zps, axis, torch.qint8).dequantize()
        if not torch.allclose(back, want_back, atol=1e-6):
            fail(f"dequantize par canal (axis={axis}) : attendu les réels de "
                 f"torch.quantize_per_channel(…).dequantize(), obtenu un écart de "
                 f"{float((back - want_back).abs().max()):.3g}")  # fmt: skip


def test_per_channel_params(kata):
    m = kata("quantize")
    w = torch.tensor([[[-0.5, 0.25]], [[1.0, 2.0]], [[-3.0, -1.0]]])
    scales, zps = m.per_channel_params(w)
    want = [0.5 / 127, 2.0 / 127, 3.0 / 127]
    if scales.shape != (3,) or zps.shape != (3,):
        fail(f"per_channel_params sur un poids (3, 1, 2) : attendu deux tenseurs de forme (3,), "
             f"obtenu {tuple(scales.shape)} et {tuple(zps.shape)}")  # fmt: skip
    want_scales = torch.tensor(want, dtype=torch.float64)
    if not torch.allclose(scales.double(), want_scales) or zps.tolist() != [0, 0, 0]:
        fail(f"per_channel_params symétrique : attendu échelles {[round(v, 6) for v in want]} et "
             f"points zéro [0, 0, 0], obtenu {[round(float(v), 6) for v in scales]} et "
             f"{zps.tolist()}")  # fmt: skip
    scales, zps = m.per_channel_params(w, axis=2, symmetric=False, qmin=0, qmax=255)
    if scales.shape != (2,) or scales[0].item() != pytest.approx(4 / 255) or zps[0].item() != 191:
        fail(f"per_channel_params(axis=2, asymétrique, [0, 255]) : attendu pour le canal 0 "
             f"l'échelle {4 / 255:.6g} et le point zéro 191, obtenu "
             f"{scales.tolist()} et {zps.tolist()}")  # fmt: skip


def test_per_channel_beats_per_tensor_on_uneven_channels(kata):
    m = kata("quantize")
    torch.manual_seed(3)
    w = torch.randn(8, 16, 3, 3) * torch.logspace(-2, 0, 8).view(8, 1, 1, 1)
    tensor_err = m.round_trip_error(w, per_channel=False)
    channel_err = m.round_trip_error(w, per_channel=True)
    if not isinstance(tensor_err, float) or not isinstance(channel_err, float):
        fail("round_trip_error : attendu un float Python")
    scale = float(w.abs().max()) / 127
    want = float((torch.round(w / scale).clamp(-128, 127) * scale - w).abs().mean())
    if tensor_err != pytest.approx(want, rel=1e-4):
        fail(f"round_trip_error par tenseur : attendu l'erreur MOYENNE {want:.4g}, "
             f"obtenu {tensor_err:.4g}")  # fmt: skip
    if not channel_err < tensor_err / 2:
        fail(f"round_trip_error : attendu une erreur par canal plus petite que par tenseur, "
             f"obtenu {channel_err:.4g} contre {tensor_err:.4g}")  # fmt: skip
