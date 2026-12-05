"""P13 · jax.vmap: write the function for ONE example, let JAX run it on a batch (P13.8).

``jax.vmap(f, in_axes=...)`` turns a function written for one example into a function
that takes a whole batch along one axis, without a Python loop: JAX rewrites the
computation once, for the batch. The provided network below is written for a single
image vector ``x`` (d,), with PyTorch's convention for its weights (``w1`` is (h, d)): it
does NOT accept a batch as it is. Use vmap to run it on batches, to get one gradient per
example, to run several models at once, and to compute a table of distances.

Run the tests:
    python -m pytest modules/P13_keras_tf_jax/tests/test_vectorize.py -q
"""

import jax
import jax.numpy as jnp


def mlp(params: dict, x: jax.Array) -> jax.Array:
    """Provided: the logits (c,) of a one-hidden-layer network for ONE example x (d,).

    ``params``: ``{"w1": (h, d), "b1": (h,), "w2": (c, h), "b2": (c,)}``.
    """
    hidden = jnp.tanh(params["w1"] @ x + params["b1"])
    return params["w2"] @ hidden + params["b2"]


def example_loss(params: dict, x: jax.Array, y: jax.Array) -> jax.Array:
    """Provided: the cross-entropy of ONE example (x (d,), integer label y), a scalar."""
    logits = mlp(params, x)
    return jax.nn.logsumexp(logits) - logits[y]


def batched_mlp(params: dict, xs: jax.Array) -> jax.Array:
    """The logits (n, c) of ``mlp`` for every row of ``xs`` (n, d), the SAME params for all.

    Use ``jax.vmap`` on the provided ``mlp``, without a Python loop: the tests check that
    the computation does not grow with the number of examples.
    """
    return jax.vmap(mlp, in_axes=(None, 0))(params, xs)


def per_example_grads(params: dict, xs: jax.Array, ys: jax.Array) -> dict:
    """The gradient of ``example_loss`` with respect to ``params``, for EACH example.

    Returns a dictionary with the keys of ``params``, where each leaf has one more axis in
    front: ``result["w1"][i]`` is the gradient of the loss of example i alone (n, h, d).
    The mean over that axis is the gradient of the mean loss of the batch. Used to find
    the examples that pull the model the hardest, or to clip each example's gradient
    (differential privacy). No Python loop.
    """
    return jax.vmap(jax.grad(example_loss), in_axes=(None, 0, 0))(params, xs, ys)


def ensemble_logits(stacked_params: dict, xs: jax.Array) -> jax.Array:
    """The logits (m, n, c) of m models on the same batch ``xs`` (n, d).

    ``stacked_params`` has the keys of ``params``, each leaf with one more axis in front:
    ``stacked_params["w1"][k]`` is ``w1`` of model k (the tests stack m models with
    ``jax.tree.map``). This time, the parameters are split and the data shared.
    No Python loop.
    """
    return jax.vmap(batched_mlp, in_axes=(0, None))(stacked_params, xs)


def pairwise_sq_dists(a: jax.Array, b: jax.Array) -> jax.Array:
    """The squared Euclidean distances between every row of ``a`` (n, d) and of ``b`` (m, d).

    Returns (n, m): ``out[i, j] = sum_k (a[i, k] - b[j, k]) ** 2``. Write the distance of
    TWO vectors, then let ``jax.vmap`` build the table. No Python loop.
    """

    def sq_dist(u: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.sum((u - v) ** 2)

    one_row = jax.vmap(sq_dist, in_axes=(None, 0))  # u fixed, every v: (m,)
    return jax.vmap(one_row, in_axes=(0, None))(a, b)  # every u: (n, m)
