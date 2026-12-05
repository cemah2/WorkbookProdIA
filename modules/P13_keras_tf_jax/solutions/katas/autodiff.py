"""P13 · A loss in JAX, its gradient by hand, and jax.grad to check it (P13.7).

JAX differentiates PURE functions: the parameters go in as arguments, the loss comes out,
nothing else changes. Here, a linear classifier (a softmax regression): its parameters are
a dictionary ``{"w": (d, c), "b": (c,)}``, its logits ``x @ w + b`` for images flattened
into vectors ``x`` (n, d). You write its cross-entropy loss, the gradient of that loss
worked out by hand, and one step of gradient descent that lets JAX compute the gradient.

Run the tests:
    python -m pytest modules/P13_keras_tf_jax/tests/test_autodiff.py -q
"""

import jax
import jax.numpy as jnp


def linear_logits(params: dict, x: jax.Array) -> jax.Array:
    """Provided: the logits (n, c) of the linear classifier, ``x @ w + b``."""
    return x @ params["w"] + params["b"]


def cross_entropy(params: dict, x: jax.Array, y: jax.Array) -> jax.Array:
    """Mean cross-entropy of the linear classifier on the batch (x, y).

    ``x``: (n, d) floats; ``y``: (n,) integer labels in [0, c). For each example i, with
    ``z = linear_logits(params, x)[i]``: ``loss_i = logsumexp(z) - z[y_i]``; return the mean
    over i, a JAX scalar (shape ``()``).

    Pure and stable: no side effect, no Python ``if`` on the values, and no overflow:
    logits of several hundreds must give a finite, exact loss (``exp(800)`` is inf in
    float32). It must also work under ``jax.jit`` and ``jax.grad``.

    >>> params = {"w": jnp.zeros((4, 3)), "b": jnp.zeros(3)}
    >>> float(cross_entropy(params, jnp.ones((2, 4)), jnp.array([0, 2])))  # ln 3
    1.0986...
    """
    logits = linear_logits(params, x)
    picked = jnp.take_along_axis(logits, y[:, None], axis=1)[:, 0]
    return jnp.mean(jax.nn.logsumexp(logits, axis=1) - picked)


def manual_grads(params: dict, x: jax.Array, y: jax.Array) -> dict:
    """The gradient of ``cross_entropy`` with respect to ``params``, derived BY HAND.

    Work out dL/dw and dL/db on paper (the derivative of the cross-entropy with respect to
    the logits, then the chain rule through ``z = x @ w + b``; P13 §4, workbookIA ch. 18),
    then write them with jax.numpy operations. Returns ``{"w": ..., "b": ...}``, the same
    structure and shapes as ``params``. Do not call ``jax.grad`` (nor any other automatic
    differentiation) here: the tests compare your formula with ``jax.grad``, and forbid it
    inside your function. Must also work under ``jax.jit``.
    """
    logits = linear_logits(params, x)
    probabilities = jax.nn.softmax(logits, axis=1)
    error = (probabilities - jax.nn.one_hot(y, logits.shape[1])) / x.shape[0]
    return {"w": x.T @ error, "b": error.sum(axis=0)}


def sgd_step(params: dict, x: jax.Array, y: jax.Array, lr: float) -> tuple[dict, jax.Array]:
    """One step of plain gradient descent, with the gradient computed by JAX.

    Returns ``(new_params, loss)``: ``loss`` is ``cross_entropy`` BEFORE the step, and each
    array of ``new_params`` is ``param - lr * grad``, the gradient of ``cross_entropy``
    computed by JAX. ``params`` itself is not changed, not even the dictionary: you return
    a new one. The function must work with and without ``jax.jit(sgd_step)``.
    """
    loss, grads = jax.value_and_grad(cross_entropy)(params, x, y)
    new_params = jax.tree.map(lambda param, grad: param - lr * grad, params, grads)
    return new_params, loss
