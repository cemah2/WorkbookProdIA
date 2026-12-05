"""Tests of the kata P13.8: jax.vmap (vectorize.py).

Oracles: Python loops over the provided one-example functions, ``jax.grad`` example by
example, and ``scipy.spatial.distance.cdist``. A vectorized function is recognized by its
jaxpr (the list of operations JAX records): its length does not depend on the batch size.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.distance import cdist


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def make_params(d=5, h=7, c=3, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    shapes = {"w1": (h, d), "b1": (h,), "w2": (c, h), "b2": (c,)}
    return {k: jnp.asarray(rng.normal(size=s), jnp.float32) for k, s in shapes.items()}


def batch(n=6, d=5, c=3, seed=1):
    rng = np.random.default_rng(seed)
    xs = jnp.asarray(rng.normal(size=(n, d)), jnp.float32)
    ys = jnp.asarray(rng.integers(0, c, size=n), jnp.int32)
    return xs, ys


def n_operations(function, *args) -> int:
    return len(jax.make_jaxpr(function)(*args).jaxpr.eqns)


def check_no_loop(name: str, make_call, sizes=(4, 32)) -> None:
    """make_call(n) -> (function, *args) for n examples (or n models)."""
    small, large = (n_operations(*make_call(n)) for n in sizes)
    if large != small:
        fail(
            f"{name} : attendu un calcul qui ne grandit pas avec le lot, obtenu {small} "
            f"opérations pour {sizes[0]} et {large} pour {sizes[1]} : une boucle Python ?"
        )


def test_batched_mlp(kata):
    vectorize = kata("vectorize")
    params = make_params()
    xs, _ = batch(n=6)
    got = np.asarray(vectorize.batched_mlp(params, xs))
    want = np.stack([np.asarray(vectorize.mlp(params, x)) for x in xs])
    if got.shape != want.shape or not np.allclose(got, want, atol=1e-5):
        fail(
            f"batched_mlp sur 6 exemples : attendu les logits (6, 3) de mlp exemple par exemple, "
            f"obtenu la forme {got.shape}"
            + ("" if got.shape != want.shape else f", écart {np.abs(got - want).max():.3g}")
        )
    check_no_loop("batched_mlp", lambda n: (vectorize.batched_mlp, params, batch(n=n)[0]))


def test_per_example_grads(kata):
    vectorize = kata("vectorize")
    params = make_params(seed=2)
    xs, ys = batch(n=5, seed=3)
    got = vectorize.per_example_grads(params, xs, ys)
    if not isinstance(got, dict) or set(got) != set(params):
        keys = sorted(got) if isinstance(got, dict) else type(got).__name__
        fail(f"per_example_grads : attendu un dictionnaire de clés {sorted(params)}, obtenu {keys}")
    for i in range(len(xs)):
        want = jax.grad(vectorize.example_loss)(params, xs[i], ys[i])
        for key in params:
            if jnp.shape(got[key]) != (len(xs), *params[key].shape):
                fail(
                    f"per_example_grads[{key!r}] : attendu la forme "
                    f"{(len(xs), *params[key].shape)} (un gradient par exemple), obtenu "
                    f"{jnp.shape(got[key])}"
                )
            error = float(jnp.max(jnp.abs(got[key][i] - want[key])))
            if error > 1e-5:
                fail(
                    f"per_example_grads[{key!r}][{i}] : attendu le gradient de l'exemple {i} "
                    f"seul, obtenu un écart de {error:.3g}"
                )
    check_no_loop(
        "per_example_grads",
        lambda n: (vectorize.per_example_grads, params, *batch(n=n)),
    )


def test_mean_of_per_example_grads_is_the_batch_gradient(kata):
    vectorize = kata("vectorize")
    params = make_params(seed=4)
    xs, ys = batch(n=8, seed=5)
    got = vectorize.per_example_grads(params, xs, ys)

    def mean_loss(p):
        return jnp.mean(jax.vmap(vectorize.example_loss, in_axes=(None, 0, 0))(p, xs, ys))

    want = jax.grad(mean_loss)(params)
    error = max(float(jnp.max(jnp.abs(jnp.mean(got[k], axis=0) - want[k]))) for k in params)
    if error > 1e-5:
        fail(
            f"moyenne des gradients par exemple : attendu le gradient de la loss moyenne, obtenu "
            f"un écart de {error:.3g}"
        )


def test_ensemble_logits(kata):
    vectorize = kata("vectorize")
    models = [make_params(seed=s) for s in (10, 11, 12)]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *models)
    xs, _ = batch(n=4)
    got = np.asarray(vectorize.ensemble_logits(stacked, xs))
    want = np.stack([[np.asarray(vectorize.mlp(m, x)) for x in xs] for m in models])
    if got.shape != (3, 4, 3):
        fail(
            f"ensemble_logits (3 modèles, 4 exemples) : attendu la forme (3, 4, 3), "
            f"obtenu {got.shape}"
        )
    if not np.allclose(got, want, atol=1e-5):
        fail(
            f"ensemble_logits : attendu got[k] = les logits du modèle k, obtenu un écart de "
            f"{np.abs(got - want).max():.3g}"
        )

    def models(m):
        stack = jax.tree.map(
            lambda *leaves: jnp.stack(leaves), *[make_params(seed=s) for s in range(m)]
        )
        return vectorize.ensemble_logits, stack, xs

    check_no_loop("ensemble_logits (nombre de modèles)", models, sizes=(2, 6))


def test_pairwise_sq_dists(kata):
    vectorize = kata("vectorize")
    rng = np.random.default_rng(7)
    a, b = rng.normal(size=(5, 4)).astype(np.float32), rng.normal(size=(3, 4)).astype(np.float32)
    got = np.asarray(vectorize.pairwise_sq_dists(jnp.asarray(a), jnp.asarray(b)))
    want = cdist(a, b, "sqeuclidean")
    if got.shape != (5, 3) or not np.allclose(got, want, rtol=1e-5, atol=1e-5):
        fail(
            f"pairwise_sq_dists (5 et 3 vecteurs) : attendu le tableau (5, 3) de scipy cdist, "
            f"obtenu la forme {got.shape}"
            + ("" if got.shape != (5, 3) else f", écart {np.abs(got - want).max():.3g}")
        )
    small = jnp.asarray(b)
    check_no_loop(
        "pairwise_sq_dists",
        lambda n: (
            vectorize.pairwise_sq_dists,
            jnp.asarray(rng.normal(size=(n, 4)), jnp.float32),
            small,
        ),
    )


def test_everything_works_under_jit(kata):
    vectorize = kata("vectorize")
    params = make_params()
    xs, ys = batch()
    for name, call in [
        ("batched_mlp", lambda: jax.jit(vectorize.batched_mlp)(params, xs)),
        ("per_example_grads", lambda: jax.jit(vectorize.per_example_grads)(params, xs, ys)),
        ("pairwise_sq_dists", lambda: jax.jit(vectorize.pairwise_sq_dists)(xs, xs)),
    ]:
        try:
            call()
        except NotImplementedError:
            raise
        except Exception as error:
            fail(f"jax.jit({name}) : attendu un résultat, obtenu {type(error).__name__} : {error}")
