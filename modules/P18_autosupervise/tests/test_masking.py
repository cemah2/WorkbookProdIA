"""Tests of P18.8 (MAE's masking), katas/masking.py.

Oracles: ``ViTMAEForPreTraining`` of Hugging Face transformers (``patchify``,
``unpatchify``, ``random_masking`` of its embeddings, and the loss of a tiny random model
run with a given noise), when transformers is installed; hand-computed values."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def tiny_mae(norm_pix: bool, mask_ratio: float = 0.75):
    transformers = pytest.importorskip("transformers")
    config = transformers.ViTMAEConfig(
        image_size=16, patch_size=4, num_channels=3, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=37, decoder_hidden_size=16,
        decoder_num_hidden_layers=1, decoder_num_attention_heads=4, decoder_intermediate_size=20,
        mask_ratio=mask_ratio, norm_pix_loss=norm_pix,
    )  # fmt: skip
    torch.manual_seed(0)
    return transformers.ViTMAEForPreTraining(config).eval()


# ---------------------------------------------------------------- patchify, unpatchify


def test_patchify_hand_example(kata):
    image = torch.arange(16.0).reshape(1, 2, 2, 4)  # C = 2, H = 2, W = 4
    got = kata("masking").patchify(image, 2)
    want = torch.tensor([[[0.0, 8, 1, 9, 4, 12, 5, 13], [2, 10, 3, 11, 6, 14, 7, 15]]])
    if got.shape != want.shape or not torch.equal(got, want):
        fail(
            f"image (1, 2, 2, 4), p = 2 : attendu {want.tolist()} (ligne de pixels, colonne, "
            f"puis canal), obtenu {got.tolist()}"
        )


def test_patchify_matches_vitmae(kata):
    model = tiny_mae(norm_pix=False)
    torch.manual_seed(1)
    images = torch.randn(2, 3, 16, 16)
    got = kata("masking").patchify(images, 4)
    want = model.patchify(images)
    if got.shape != want.shape:
        fail(f"attendu le patchify de ViTMAE, forme {tuple(want.shape)}, obtenu {tuple(got.shape)}")
    if not torch.equal(got, want):
        fail(
            f"attendu les valeurs du patchify de ViTMAE, obtenu un écart maximal de "
            f"{gap(got, want):.2e} (la forme est juste : vérifie l'ordre des valeurs d'un patch)"
        )


@pytest.mark.parametrize(("h", "w", "p"), [(48, 64, 16), (48, 64, 8), (16, 16, 4)])
def test_unpatchify_inverts_patchify(kata, h, w, p):
    mod = kata("masking")
    torch.manual_seed(2)
    images = torch.randn(2, 3, h, w)
    patches = mod.patchify(images, p)
    if patches.shape != (2, (h // p) * (w // p), p * p * 3):
        fail(
            f"image {h} × {w}, p = {p} : attendu {(2, (h // p) * (w // p), p * p * 3)}, obtenu "
            f"{tuple(patches.shape)}"
        )
    back = mod.unpatchify(patches, p, h, w)
    if back.shape != images.shape or not torch.equal(back, images):
        fail(
            f"image {h} × {w}, p = {p} : attendu unpatchify(patchify(x)) == x, obtenu une autre "
            "image"
        )


def test_unpatchify_matches_vitmae_on_rectangles(kata):
    model = tiny_mae(norm_pix=False)
    torch.manual_seed(3)
    patches = torch.randn(2, 12, 48)  # 3 × 4 patches of 4 × 4 × 3
    got = kata("masking").unpatchify(patches, 4, 12, 16)
    want = model.unpatchify(patches, original_image_size=(12, 16))
    if got.shape != want.shape:
        fail(
            f"attendu l'unpatchify de ViTMAE, forme {tuple(want.shape)}, obtenu {tuple(got.shape)}"
        )
    if not torch.equal(got, want):
        fail(
            f"attendu les valeurs de l'unpatchify de ViTMAE, obtenu un écart maximal de "
            f"{gap(got, want):.2e} (la forme est juste : vérifie l'ordre des axes)"
        )


# ---------------------------------------------------------------- random_masking


@pytest.mark.parametrize(
    ("length", "ratio"), [(16, 0.75), (12, 0.75), (10, 0.6), (49, 0.5), (14, 0.75)]
)
def test_random_masking_matches_vitmae(kata, length, ratio):
    model = tiny_mae(norm_pix=False, mask_ratio=ratio)
    torch.manual_seed(length)
    tokens, noise = torch.randn(3, length, 5), torch.rand(3, length)
    kept, mask, ids_restore = kata("masking").random_masking(tokens, ratio, noise=noise)
    want_kept, want_mask, want_restore = model.vit.embeddings.random_masking(tokens, noise=noise)
    if kept.shape != want_kept.shape:
        fail(
            f"L = {length}, ratio {ratio} : attendu {want_kept.shape[1]} tokens gardés "
            f"(int(L × (1 - ratio))), obtenu {kept.shape[1]}"
        )
    for name, got, want in (
        ("kept", kept, want_kept),
        ("mask", mask, want_mask),
        ("ids_restore", ids_restore, want_restore),
    ):
        if got.shape != want.shape:
            fail(
                f"L = {length}, ratio {ratio} : attendu {name} de forme {tuple(want.shape)} "
                f"(comme ViTMAE), obtenu {tuple(got.shape)}"
            )
        if not torch.equal(got.float(), want.float()):
            wrong = int((got.float() != want.float()).sum())
            fail(
                f"L = {length}, ratio {ratio} : attendu {name} identique à celui de ViTMAE, "
                f"obtenu {wrong} valeurs différentes sur {want.numel()}"
            )


def test_random_masking_keeps_smallest_noise(kata):
    tokens = torch.arange(4.0).reshape(1, 4, 1)
    noise = torch.tensor([[0.9, 0.1, 0.5, 0.3]])
    kept, mask, ids_restore = kata("masking").random_masking(tokens, 0.5, noise=noise)
    if kept.flatten().tolist() != [1.0, 3.0]:
        fail(
            "bruits [0,9 ; 0,1 ; 0,5 ; 0,3], ratio 0,5 : attendu les tokens [1, 3] (plus petits "
            "bruits "
            f"d'abord), obtenu {kept.flatten().tolist()}"
        )
    if mask.tolist() != [[1.0, 0.0, 1.0, 0.0]]:
        fail(
            "attendu le masque [1, 0, 1, 0] dans l'ordre d'origine (1 = caché), obtenu "
            f"{mask.tolist()}"
        )
    if ids_restore.tolist() != [[3, 0, 2, 1]]:
        fail(
            f"attendu ids_restore [3, 0, 2, 1] (argsort du mélange), obtenu {ids_restore.tolist()}"
        )


def test_random_masking_generator_is_reproducible(kata):
    masking = kata("masking").random_masking
    tokens = torch.randn(2, 20, 3)
    a = masking(tokens, 0.75, generator=torch.Generator().manual_seed(7))[1]
    b = masking(tokens, 0.75, generator=torch.Generator().manual_seed(7))[1]
    c = masking(tokens, 0.75, generator=torch.Generator().manual_seed(8))[1]
    if not torch.equal(a, b):
        fail(
            "deux appels avec un générateur de même graine (7) : attendu le même masque, obtenu "
            "deux masques différents (le bruit utilise-t-il le générateur ?)"
        )
    if torch.equal(a, c):
        fail(
            "graines 7 et 8 : attendu deux masques différents, obtenu le même (le générateur "
            "est-il ignoré ?)"
        )


def test_random_masking_errors(kata, expect_error):
    masking = kata("masking").random_masking
    expect_error(
        ValueError, lambda: masking(torch.randn(2, 10, 3), 1.0), "random_masking avec un ratio de 1"
    )
    expect_error(
        ValueError, lambda: masking(torch.randn(10, 3), 0.5), "random_masking avec un tenseur 2D"
    )
    expect_error(
        ValueError,
        lambda: masking(torch.randn(2, 10, 3), 0.5, noise=torch.rand(2, 9)),
        "random_masking avec un bruit (2, 9)",
    )


# ---------------------------------------------------------------- restore_sequence


def test_restore_sequence_puts_tokens_back(kata):
    torch.manual_seed(9)
    tokens = torch.randn(3, 12, 4)
    ids_shuffle = torch.argsort(torch.rand(3, 12), dim=1)  # built here, without the kata
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    kept = torch.gather(tokens, 1, ids_shuffle[:, :3, None].expand(-1, -1, 4))
    mask = torch.ones(3, 12).scatter_(1, ids_shuffle[:, :3], 0.0)
    mask_token = torch.full((4,), -7.0)
    full = kata("masking").restore_sequence(kept, mask_token, ids_restore)
    if full.shape != tokens.shape:
        fail(f"attendu la forme {tuple(tokens.shape)}, obtenu {tuple(full.shape)}")
    visible = mask == 0
    if not torch.equal(full[visible], tokens[visible]):
        fail(
            "attendu les tokens gardés à leur place d'origine, obtenu d'autres valeurs aux "
            "positions "
            "visibles"
        )
    if not torch.equal(full[~visible], mask_token.expand(int((~visible).sum()), 4)):
        fail("attendu le mask token à chaque position cachée, obtenu d'autres valeurs")


# ---------------------------------------------------------------- mae_loss


@pytest.mark.parametrize("norm_pix", [False, True])
def test_mae_loss_matches_vitmae(kata, norm_pix):
    model = tiny_mae(norm_pix=norm_pix)
    torch.manual_seed(10)
    images, noise = torch.randn(2, 3, 16, 16), torch.rand(2, 16)
    with torch.no_grad():
        out = model(pixel_values=images, noise=noise)
    mod = kata("masking")
    got = float(mod.mae_loss(out.logits, mod.patchify(images, 4), out.mask, norm_pix=norm_pix))
    if abs(got - float(out.loss)) > 1e-5 * max(1.0, float(out.loss)):
        fail(
            f"norm_pix = {norm_pix} : attendu la loss de ViTMAEForPreTraining "
            f"{float(out.loss):.5f}, "
            f"obtenu {got:.5f}"
        )


def test_mae_loss_ignores_visible_patches(kata):
    torch.manual_seed(11)
    pred, target = torch.randn(1, 4, 6), torch.randn(1, 4, 6)
    mask = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    mae_loss = kata("masking").mae_loss
    base = float(mae_loss(pred, target, mask, norm_pix=False))
    pred2 = pred.clone()
    pred2[0, 1] += 100.0  # a visible patch
    changed = float(mae_loss(pred2, target, mask, norm_pix=False))
    want = float(((pred - target) ** 2).mean(-1)[0, [0, 2]].mean())
    if abs(base - want) > 1e-5:
        fail(f"attendu la moyenne sur les patchs cachés seulement, {want:.4f}, obtenu {base:.4f}")
    if abs(changed - base) > 1e-6:
        fail(f"modifier un patch visible : attendu la même loss {base:.4f}, obtenu {changed:.4f}")


def test_mae_loss_errors(kata, expect_error):
    mae_loss = kata("masking").mae_loss
    a = torch.randn(1, 4, 6)
    expect_error(ValueError, lambda: mae_loss(a, a, torch.zeros(1, 4)), "mae_loss sans patch caché")
    expect_error(
        ValueError,
        lambda: mae_loss(a, torch.randn(1, 4, 5), torch.ones(1, 4)),
        "mae_loss avec des formes différentes",
    )
