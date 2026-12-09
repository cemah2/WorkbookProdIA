"""Tests of P15.4 and P15.5 (katas/resnet.py): ResNet-18 and ResNet-34 rebuilt from the paper.

Oracle: torchvision 0.26 (``torchvision.models.resnet``), with random weights (no download):
same state_dict keys and shapes, same parameter count, and the same outputs once torchvision's
weights are loaded into your model with ``strict=True``."""

import math

import pytest
import torch
from torch import nn
from torchvision.models import resnet as tv


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def shapes(module: nn.Module) -> dict[str, tuple]:
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def compare_keys(mine: nn.Module, oracle: nn.Module, what: str) -> None:
    got, want = shapes(mine), shapes(oracle)
    missing = [k for k in want if k not in got]
    extra = [k for k in got if k not in want]
    if missing or extra:
        fail(
            f"{what} : attendu les clés de torchvision, obtenu {len(missing)} clés manquantes "
            f"{missing[:4]} et {len(extra)} en trop {extra[:4]} (les noms des attributs "
            "doivent être ceux de torchvision)"
        )
    for k, shape in want.items():
        if got[k] != shape:
            fail(f"{what}, {k} : attendu la forme {shape}, obtenu {got[k]}")


def randomize_bn(module: nn.Module, seed: int = 0) -> None:
    """Give every batch norm non-trivial running statistics and affine parameters."""
    g = torch.Generator().manual_seed(seed)
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            c = m.num_features
            m.running_mean.copy_(torch.randn(c, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(c, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(c, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(c, generator=g) * 0.1)


def tv_block(in_channels: int, out_channels: int, stride: int) -> nn.Module:
    downsample = None
    if stride != 1 or in_channels != out_channels:
        downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
    return tv.BasicBlock(in_channels, out_channels, stride, downsample)


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize(
    "cin,cout,stride", [(64, 64, 1), (64, 128, 2), (64, 128, 1), (256, 512, 2)]
)
def test_block_keys_shapes_and_count(kata, cin, cout, stride):
    torch.manual_seed(0)
    block = kata("resnet").BasicBlock(cin, cout, stride)
    oracle = tv_block(cin, cout, stride)
    compare_keys(block, oracle, f"BasicBlock({cin}, {cout}, stride={stride})")
    if count(block) != count(oracle):
        fail(
            f"BasicBlock({cin}, {cout}, stride={stride}) : attendu {count(oracle):,} "
            f"paramètres, obtenu {count(block):,}"
        )
    y = block(torch.randn(2, cin, 16, 16))
    want = (2, cout, 16 // stride, 16 // stride)
    if tuple(y.shape) != want:
        fail(
            f"BasicBlock({cin}, {cout}, stride={stride}) sur (2, {cin}, 16, 16) : attendu "
            f"une sortie {want}, obtenu {tuple(y.shape)}"
        )


def test_block_without_projection_has_no_downsample(kata):
    block = kata("resnet").BasicBlock(64, 64)
    if getattr(block, "downsample", "absent") is not None:
        fail(
            "BasicBlock(64, 64) : attendu downsample = None (raccourci identité, aucun "
            f"paramètre), obtenu {getattr(block, 'downsample', 'aucun attribut downsample')}"
        )


@pytest.mark.parametrize("cin,cout,stride", [(64, 64, 1), (64, 128, 2)])
@pytest.mark.parametrize("mode", ["train", "eval"])
def test_block_same_outputs_as_torchvision(kata, cin, cout, stride, mode):
    torch.manual_seed(1)
    oracle = tv_block(cin, cout, stride)
    randomize_bn(oracle)
    block = kata("resnet").BasicBlock(cin, cout, stride)
    block.load_state_dict(oracle.state_dict())
    oracle.train(mode == "train")
    block.train(mode == "train")
    x = torch.randn(3, cin, 12, 12)
    with torch.no_grad():
        want, got = oracle(x.clone()), block(x.clone())
    err = (got - want).abs().max().item()
    if err > 1e-5:
        fail(
            f"BasicBlock({cin}, {cout}, stride={stride}) en mode {mode}, mêmes poids que "
            f"torchvision : attendu les mêmes sorties, obtenu un écart max de {err:.3g} "
            "(ordre des opérations : conv, BN, ReLU, conv, BN, addition, ReLU)"
        )


def test_block_rejects_bad_stride(kata, expect_error):
    expect_error(
        ValueError,
        lambda: kata("resnet").BasicBlock(64, 64, stride=3),
        "BasicBlock(64, 64, stride=3)",
    )


@pytest.mark.parametrize("name", ["resnet18", "resnet34"])
def test_resnet_keys_and_parameter_count(kata, name):
    mine = getattr(kata("resnet"), name)()
    oracle = getattr(tv, name)()
    compare_keys(mine, oracle, f"{name}()")
    if count(mine) != count(oracle):
        fail(f"{name}() : attendu {count(oracle):,} paramètres, obtenu {count(mine):,}")


def test_resnet18_custom_number_of_classes(kata):
    mine = kata("resnet").resnet18(num_classes=10)
    want = count(tv.resnet18(num_classes=10))
    if count(mine) != want:
        fail(f"resnet18(num_classes=10) : attendu {want:,} paramètres, obtenu {count(mine):,}")
    y = mine(torch.randn(2, 3, 64, 64))
    if tuple(y.shape) != (2, 10):
        fail(
            "resnet18(num_classes=10) sur (2, 3, 64, 64) : attendu (2, 10), "
            f"obtenu {tuple(y.shape)}"
        )


@pytest.mark.parametrize("name,size", [("resnet18", 224), ("resnet18", 96), ("resnet34", 128)])
def test_same_outputs_with_torchvision_weights(kata, name, size):
    torch.manual_seed(2)
    oracle = getattr(tv, name)()
    randomize_bn(oracle)
    oracle.eval()
    mine = getattr(kata("resnet"), name)()
    try:
        mine.load_state_dict(oracle.state_dict(), strict=True)
    except RuntimeError as error:
        fail(
            f"{name} : attendu un chargement strict des poids de torchvision, obtenu "
            f"{str(error).splitlines()[0]}"
        )
    mine.eval()
    x = torch.randn(2, 3, size, size)
    with torch.no_grad():
        want, got = oracle(x), mine(x)
    if tuple(got.shape) != tuple(want.shape):
        fail(
            f"{name} sur une image {size}×{size} : attendu {tuple(want.shape)}, obtenu "
            f"{tuple(got.shape)}"
        )
    err = (got - want).abs().max().item()
    if err > 1e-4:
        fail(
            f"{name}, poids de torchvision, image {size}×{size} : attendu les mêmes logits, "
            f"obtenu un écart max de {err:.3g} (si les tests du bloc passent, relis la tige : "
            "conv 7×7 stride 2, BN, ReLU, max pooling 3×3 stride 2 padding 1 ; sinon, corrige "
            "d'abord le bloc)"
        )


def test_initialization_follows_torchvision(kata):
    torch.manual_seed(3)
    mine = kata("resnet").resnet18()
    w = mine.layer2[0].conv1.weight  # 64 → 128 channels, 3×3: fan_in 576, fan_out 1152
    fan_out, fan_in = 128 * 9, 64 * 9
    want = math.sqrt(2 / fan_out)
    got = w.std().item()
    if abs(got - want) > 0.08 * want:
        fail(
            f"écart-type des poids de layer2[0].conv1 : attendu ≈ {want:.4f} (Kaiming normal, "
            f"mode fan_out), obtenu {got:.4f} (fan_in donnerait {math.sqrt(2 / fan_in):.4f})"
        )
    for k, m in mine.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            if not (torch.all(m.weight == 1) and torch.all(m.bias == 0)):
                fail(
                    f"{k} : attendu une batch norm initialisée à poids 1 et biais 0, obtenu "
                    f"poids moyen {m.weight.mean().item():.3f}, "
                    f"biais moyen {m.bias.mean().item():.3f}"
                )


def test_zero_init_residual(kata):
    mod = kata("resnet")
    model = mod.ResNet([2, 2, 2, 2], num_classes=10, zero_init_residual=True)
    blocks = [m for m in model.modules() if isinstance(m, mod.BasicBlock)]
    if len(blocks) != 8:
        fail(f"ResNet([2, 2, 2, 2]) : attendu 8 BasicBlock, obtenu {len(blocks)}")
    for i, b in enumerate(blocks):
        if not torch.all(b.bn2.weight == 0):
            fail(
                f"zero_init_residual=True, bloc {i} : attendu bn2.weight nul, obtenu une "
                f"moyenne de {b.bn2.weight.mean().item():.3f}"
            )
        if not torch.all(b.bn1.weight == 1):
            fail(
                f"zero_init_residual=True, bloc {i} : attendu bn1.weight à 1 (seul le DERNIER "
                "BN du bloc est mis à zéro), obtenu une moyenne de "
                f"{b.bn1.weight.mean().item():.3f}"
            )


def test_resnet_rejects_bad_layers(kata, expect_error):
    expect_error(ValueError, lambda: kata("resnet").ResNet([2, 2, 2]), "ResNet([2, 2, 2])")
