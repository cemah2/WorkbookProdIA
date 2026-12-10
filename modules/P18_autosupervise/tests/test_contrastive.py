"""Tests of P18.6 (contrastive losses), katas/contrastive.py.

Oracles: a loop over the 2N views written in float64 for InfoNCE; the losses of
``CLIPModel`` and ``SiglipModel`` of Hugging Face transformers (tiny random models, when
transformers is installed); hand-computed values."""

import math

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


TEXT_CONFIG = {
    "vocab_size": 50,
    "hidden_size": 32,
    "intermediate_size": 37,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "max_position_embeddings": 16,
}
VISION_CONFIG = {
    "hidden_size": 32,
    "intermediate_size": 37,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "image_size": 8,
    "patch_size": 4,
}


def info_nce_loop(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> float:
    """The definition, view by view, in float64 (written differently from the kata)."""
    views = [v / v.norm() for v in torch.cat([z1, z2]).double()]
    n = len(z1)
    total = 0.0
    for a, va in enumerate(views):
        partner = a + n if a < n else a - n
        others = [float(va @ vb) / tau for b, vb in enumerate(views) if b != a]
        total += -(float(va @ views[partner]) / tau - math.log(sum(math.exp(s) for s in others)))
    return total / (2 * n)


# ---------------------------------------------------------------- InfoNCE


@pytest.mark.parametrize(
    ("tau", "want"), [(1.0, math.log(1 + 2 / math.e)), (0.5, math.log(1 + 2 / math.e**2))]
)
def test_info_nce_hand_example(kata, tau, want):
    eye = torch.eye(2)
    got = float(kata("contrastive").info_nce(eye, eye.clone(), temperature=tau))
    if abs(got - want) > 1e-5:
        fail(
            f"info_nce(I2, I2, tau = {tau}) : attendu {want:.4f} (log(1 + 2 exp(-1/tau)) : le "
            f"partenaire contre deux vues orthogonales, sans la vue elle-même), obtenu {got:.4f}"
        )


@pytest.mark.parametrize("tau", [0.1, 0.5])
@pytest.mark.parametrize("n", [2, 5])
def test_info_nce_matches_loop(kata, tau, n):
    torch.manual_seed(n)
    z1, z2 = torch.randn(n, 8), torch.randn(n, 8)
    got = float(kata("contrastive").info_nce(z1, z2, temperature=tau))
    want = info_nce_loop(z1, z2, tau)
    if abs(got - want) > 1e-4 * max(1.0, abs(want)):
        fail(
            f"N = {n}, tau = {tau} : attendu {want:.5f} (moyenne sur les 2N vues, z1 et z2 "
            f"compris), obtenu {got:.5f}"
        )


def test_info_nce_uses_cosines(kata):
    torch.manual_seed(1)
    z1, z2 = torch.randn(4, 6), torch.randn(4, 6)
    info_nce = kata("contrastive").info_nce
    base = float(info_nce(z1, z2, temperature=0.5))
    scaled = float(info_nce(3 * z1, 0.5 * z2, temperature=0.5))
    if abs(base - scaled) > 1e-5:
        fail(
            f"multiplier z1 par 3 et z2 par 0,5 : attendu la même loss {base:.4f} (des cosinus, "
            f"donc des vecteurs normalisés), obtenu {scaled:.4f}"
        )


def test_info_nce_gradients_reach_both_views(kata):
    torch.manual_seed(2)
    z1 = torch.randn(3, 5, requires_grad=True)
    z2 = torch.randn(3, 5, requires_grad=True)
    kata("contrastive").info_nce(z1, z2, temperature=0.2).backward()
    for name, z in (("z1", z1), ("z2", z2)):
        if z.grad is None or float(z.grad.abs().sum()) == 0:
            fail(f"attendu un gradient non nul pour {name}, obtenu {z.grad}")


def test_info_nce_errors(kata, expect_error):
    info_nce = kata("contrastive").info_nce
    a = torch.randn(4, 3)
    expect_error(
        ValueError, lambda: info_nce(a, torch.randn(4, 2)), "info_nce avec (4, 3) et (4, 2)"
    )
    expect_error(ValueError, lambda: info_nce(a[:1], a[:1]), "info_nce avec une seule paire")
    expect_error(ValueError, lambda: info_nce(a, a, temperature=0.0), "info_nce avec tau = 0")


# ---------------------------------------------------------------- CLIP and SigLIP


def test_clip_loss_hand_example(kata):
    eye = torch.eye(2)
    got = float(kata("contrastive").clip_loss(eye, eye.clone(), logit_scale=2.0))
    want = math.log(1 + math.exp(-2))
    if abs(got - want) > 1e-5:
        fail(
            f"clip_loss(I2, I2, s = 2) : attendu {want:.4f} (log(1 + exp(-s)), la même valeur "
            f"pour les lignes et les colonnes), obtenu {got:.4f}"
        )


def test_clip_loss_is_symmetric_on_rows_and_columns(kata):
    torch.manual_seed(3)
    u, v = torch.randn(5, 4), torch.randn(5, 4)
    clip_loss = kata("contrastive").clip_loss
    a, b = float(clip_loss(u, v, 10.0)), float(clip_loss(v, u, 10.0))
    if abs(a - b) > 1e-5:
        fail(
            f"échanger images et légendes : attendu la même loss {a:.4f} (moyenne des lignes et "
            f"des colonnes), obtenu {b:.4f}"
        )


def test_clip_loss_matches_transformers(kata):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(4)
    config = transformers.CLIPConfig(
        text_config=TEXT_CONFIG,
        vision_config=VISION_CONFIG,
        projection_dim=16,
    )
    model = transformers.CLIPModel(config).eval()
    with torch.no_grad():
        out = model(
            input_ids=torch.randint(0, 50, (6, 5)),
            pixel_values=torch.randn(6, 3, 8, 8),
            return_loss=True,
        )
        scale = model.logit_scale.exp()
    got = float(kata("contrastive").clip_loss(out.image_embeds, out.text_embeds, scale))
    if abs(got - float(out.loss)) > 1e-5:
        fail(f"attendu la loss de CLIPModel {float(out.loss):.5f}, obtenu {got:.5f}")


def test_siglip_loss_hand_example(kata):
    one = torch.tensor([[1.0, 0.0]])
    got = float(
        kata("contrastive").siglip_loss(one, one.clone(), logit_scale=10.0, logit_bias=-10.0)
    )
    if abs(got - math.log(2)) > 1e-5:
        fail(
            f"une paire de cosinus 1 avec t = 10 et b = -10 : attendu log 2 = {math.log(2):.4f} "
            f"(logit 0, sigmoïde 0,5), obtenu {got:.4f}"
        )


def test_siglip_loss_divides_by_n(kata):
    eye = torch.eye(3)
    got = float(kata("contrastive").siglip_loss(eye, eye.clone(), logit_scale=1.0, logit_bias=0.0))
    want = (3 * math.log(1 + math.exp(-1)) + 6 * math.log(2)) / 3
    if abs(got - want) > 1e-5:
        fail(
            f"siglip_loss(I3, I3, t = 1, b = 0) : attendu {want:.4f} (somme sur les 9 paires, "
            f"divisée par N = 3), obtenu {got:.4f}"
        )


def test_siglip_loss_matches_transformers(kata):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(5)
    config = transformers.SiglipConfig(
        text_config=TEXT_CONFIG,
        vision_config=VISION_CONFIG,
    )
    model = transformers.SiglipModel(config).eval()
    with torch.no_grad():
        out = model(
            input_ids=torch.randint(0, 50, (6, 5)),
            pixel_values=torch.randn(6, 3, 8, 8),
            return_loss=True,
        )
        scale, bias = model.logit_scale.exp(), model.logit_bias.detach()
    got = float(kata("contrastive").siglip_loss(out.image_embeds, out.text_embeds, scale, bias))
    if abs(got - float(out.loss)) > 1e-4 * max(1.0, float(out.loss)):
        fail(f"attendu la loss de SiglipModel {float(out.loss):.5f}, obtenu {got:.5f}")


def test_clip_loss_trains_the_scale(kata):
    torch.manual_seed(6)
    log_scale = torch.tensor(math.log(10.0), requires_grad=True)
    loss = kata("contrastive").clip_loss(torch.randn(4, 3), torch.randn(4, 3), log_scale.exp())
    loss.backward()
    if log_scale.grad is None or float(log_scale.grad) == 0:
        fail(f"attendu un gradient pour l'échelle passée en tenseur, obtenu {log_scale.grad}")


def test_contrastive_shape_errors(kata, expect_error):
    mod = kata("contrastive")
    a, b = torch.randn(4, 3), torch.randn(5, 3)
    expect_error(
        ValueError, lambda: mod.clip_loss(a, b, 1.0), "clip_loss avec 4 images et 5 légendes"
    )
    expect_error(ValueError, lambda: mod.siglip_loss(a, b, 1.0, 0.0), "siglip_loss avec 4 et 5")
    expect_error(ValueError, lambda: mod.prompt_ensemble(a), "prompt_ensemble avec un tenseur 2D")


# ---------------------------------------------------------------- prompt ensemble


def test_prompt_ensemble_hand_example(kata):
    text = torch.tensor([[[2.0, 0.0], [0.0, 3.0]]])  # one class, two templates
    got = kata("contrastive").prompt_ensemble(text)
    want = torch.tensor([[1.0, 1.0]]) / math.sqrt(2)
    if got.shape != want.shape or not torch.allclose(got, want, atol=1e-6):
        fail(
            f"gabarits (2, 0) et (0, 3) : attendu {want.tolist()} (normaliser chaque gabarit, "
            f"moyenner, renormaliser), obtenu {got.tolist()}"
        )


def test_prompt_ensemble_shape_and_norm(kata):
    torch.manual_seed(7)
    got = kata("contrastive").prompt_ensemble(torch.randn(6, 4, 10))
    if got.shape != (6, 10):
        fail(f"6 classes, 4 gabarits, D = 10 : attendu la forme (6, 10), obtenu {tuple(got.shape)}")
    norms = got.norm(dim=-1)
    if not torch.allclose(norms, torch.ones(6), atol=1e-5):
        fail(
            "attendu des lignes de norme 1, obtenu les normes "
            f"{[round(x, 3) for x in norms.tolist()]}"
        )
