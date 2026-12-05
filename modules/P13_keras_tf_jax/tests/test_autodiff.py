"""Tests of the kata P13.7: a loss in JAX, its gradient by hand, and jax.grad (autodiff.py).

Oracles: the loss computed in float64 with NumPy and SciPy (``logsumexp``), and
``jax.grad`` of an independent loss written here with ``jax.nn.log_softmax``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def problem(n=16, d=5, c=4, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    params = {
        "w": jnp.asarray(rng.normal(size=(d, c)), jnp.float32),
        "b": jnp.asarray(rng.normal(size=c), jnp.float32),
    }
    x = jnp.asarray(scale * rng.normal(size=(n, d)), jnp.float32)
    y = jnp.asarray(rng.integers(0, c, size=n), jnp.int32)
    return params, x, y


def numpy_loss(params, x, y) -> float:
    """Float64 oracle: mean of logsumexp(z) - z[y]."""
    z = np.asarray(x, np.float64) @ np.asarray(params["w"], np.float64) + np.asarray(params["b"])
    return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(z)), np.asarray(y)]))


def oracle_grads(params, x, y) -> dict:
    """jax.grad of an independent loss (log_softmax), the reference gradient."""

    def loss(p):
        logp = jax.nn.log_softmax(x @ p["w"] + p["b"], axis=1)
        return -jnp.mean(logp[jnp.arange(x.shape[0]), y])

    return jax.grad(loss)(params)


def max_error(got: dict, want: dict) -> float:
    return max(float(jnp.max(jnp.abs(jnp.asarray(got[k]) - want[k]))) for k in want)


def check_structure(name: str, got) -> None:
    if not isinstance(got, dict) or set(got) != {"w", "b"}:
        keys = sorted(got) if isinstance(got, dict) else type(got).__name__
        fail(f"{name} : attendu un dictionnaire de clés ['b', 'w'], obtenu {keys}")


def test_cross_entropy_value(kata):
    autodiff = kata("autodiff")
    params, x, y = problem()
    got = autodiff.cross_entropy(params, x, y)
    want = numpy_loss(params, x, y)
    if jnp.shape(got) != ():
        fail(f"cross_entropy : attendu un scalaire (forme ()), obtenu la forme {jnp.shape(got)}")
    if not np.isclose(float(got), want, rtol=1e-5, atol=1e-6):
        fail(
            f"cross_entropy : attendu {want:.6f} (moyenne de logsumexp(z) - z[y]), obtenu "
            f"{float(got):.6f}"
        )


def test_cross_entropy_is_stable_for_large_logits(kata):
    autodiff = kata("autodiff")
    params, x, y = problem(scale=400.0)  # logits of several hundreds
    got = float(autodiff.cross_entropy(params, x, y))
    want = numpy_loss(params, x, y)
    if not np.isfinite(got) or not np.isclose(got, want, rtol=1e-4):
        fail(
            f"cross_entropy avec des logits de plusieurs centaines : attendu {want:.3f}, obtenu "
            f"{got} ; exp(800) dépasse le plus grand float32 : soustrais le maximum"
        )


def test_cross_entropy_has_the_gradient_of_the_oracle(kata):
    autodiff = kata("autodiff")
    params, x, y = problem(seed=3)
    got = jax.grad(autodiff.cross_entropy)(params, x, y)
    check_structure("jax.grad(cross_entropy)", got)
    error = max_error(got, oracle_grads(params, x, y))
    if error > 1e-5:
        fail(
            f"jax.grad(cross_entropy) : attendu le gradient de référence à 1e-5 près, obtenu un "
            f"écart de {error:.3g}"
        )


def test_manual_grads_match_jax_grad(kata):
    autodiff = kata("autodiff")
    for seed, (n, d, c) in enumerate([(16, 5, 4), (3, 7, 2), (32, 10, 6)]):
        params, x, y = problem(n, d, c, seed=seed)
        got = autodiff.manual_grads(params, x, y)
        check_structure("manual_grads", got)
        for key in ("w", "b"):
            if jnp.shape(got[key]) != params[key].shape:
                fail(
                    f"manual_grads[{key!r}] : attendu la forme {params[key].shape} (celle du "
                    f"paramètre), obtenu {jnp.shape(got[key])}"
                )
        error = max_error(got, oracle_grads(params, x, y))
        if error > 1e-5:
            fail(
                f"manual_grads (n={n}, d={d}, c={c}) : attendu le gradient de jax.grad à 1e-5 "
                f"près, obtenu un écart de {error:.3g} ; as-tu divisé par n ? (p - onehot) "
                f"est l'erreur sur les logits"
            )


def test_manual_grads_derives_by_hand(kata, monkeypatch):
    autodiff = kata("autodiff")
    params, x, y = problem(seed=4)

    def forbidden(*args, **kwargs):
        raise AssertionError("automatic differentiation")

    for name in ("grad", "value_and_grad", "vjp", "jvp", "jacrev", "jacfwd"):
        monkeypatch.setattr(jax, name, forbidden)
    try:
        autodiff.manual_grads(params, x, y)
    except AssertionError:
        fail(
            "manual_grads : attendu un gradient écrit à la main, obtenu un appel à la "
            "différentiation automatique de JAX (jax.grad ou une de ses cousines)"
        )


def test_manual_grads_works_under_jit(kata):
    autodiff = kata("autodiff")
    params, x, y = problem(seed=5)
    try:
        got = jax.jit(autodiff.manual_grads)(params, x, y)
    except NotImplementedError:
        raise
    except Exception as error:  # a Python operation on traced values
        fail(
            f"jax.jit(manual_grads) : attendu un résultat, obtenu {type(error).__name__} : {error}"
        )
    if max_error(got, oracle_grads(params, x, y)) > 1e-5:
        fail("jax.jit(manual_grads) : attendu le même gradient que sans jit, obtenu un autre")


def test_sgd_step(kata):
    autodiff = kata("autodiff")
    params, x, y = problem(seed=7)
    before = {k: np.asarray(v).copy() for k, v in params.items()}
    new_params, loss = jax.jit(autodiff.sgd_step)(params, x, y, 0.1)
    check_structure("sgd_step : new_params", new_params)
    want_loss = numpy_loss(params, x, y)
    if not np.isclose(float(loss), want_loss, rtol=1e-5):
        fail(f"sgd_step : attendu la loss AVANT le pas, {want_loss:.6f}, obtenu {float(loss):.6f}")
    grads = oracle_grads(params, x, y)
    want = {k: params[k] - 0.1 * grads[k] for k in params}
    error = max_error(new_params, want)
    if error > 1e-5:
        fail(f"sgd_step (lr=0.1) : attendu param - lr * grad, obtenu un écart de {error:.3g}")
    if any(not np.array_equal(np.asarray(params[k]), before[k]) for k in params):
        fail("sgd_step : attendu les anciens paramètres intacts, obtenu des paramètres modifiés")


def test_sgd_step_without_jit_returns_a_new_dictionary(kata):
    autodiff = kata("autodiff")
    params, x, y = problem(seed=9)
    originals = dict(params)
    new_params, _ = autodiff.sgd_step(params, x, y, 0.1)
    if new_params is params or any(params[k] is not originals[k] for k in originals):
        fail(
            "sgd_step sans jit : attendu un nouveau dictionnaire, obtenu le dictionnaire reçu, "
            "modifié : l'appelant perd ses anciens paramètres"
        )


def test_sgd_learns(kata):
    autodiff = kata("autodiff")
    params, x, _ = problem(n=64, seed=11)
    y = jnp.argmax(x @ params["w"], axis=1)  # labels a linear model can fit
    params = {"w": jnp.zeros_like(params["w"]), "b": jnp.zeros_like(params["b"])}
    step = jax.jit(autodiff.sgd_step)
    losses = []
    for _ in range(100):
        params, loss = step(params, x, y, 0.5)
        losses.append(float(loss))
    if not losses[-1] < 0.5 * losses[0]:
        fail(
            f"100 pas de sgd_step (lr=0.5) : attendu une loss divisée par plus de 2, obtenu "
            f"{losses[0]:.3f} -> {losses[-1]:.3f}"
        )
