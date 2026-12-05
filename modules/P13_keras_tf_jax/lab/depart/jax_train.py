"""Pure JAX: train TriVision with YOUR katas P13.7 and P13.8, and measure jit (P13 lab, step G).

    python jax_train.py

No Keras here: parameters are dictionaries of arrays, the training step is a pure function,
the randomness comes from explicit keys. The images are reduced to 12 x 16 pixels (the mean
of each 4 x 4 block), 576 numbers per image, so that small models train in seconds.
1. A linear classifier, trained with your sgd_step (P13.7): without jit, then with jit.
2. A small network (P13.8's mlp), then your per_example_grads: the training images that
   pull the model the hardest.
"""

import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np
import trivision_data as data

try:
    from autodiff import cross_entropy, linear_logits, sgd_step  # YOUR kata P13.7
    from vectorize import batched_mlp, example_loss, per_example_grads  # YOUR kata P13.8
except ImportError:
    raise SystemExit("katas/autodiff.py or vectorize.py missing: run start_module.py P13") from None


def features(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 3, 48, 64) -> float32 (N, 576): the mean of each 4 x 4 block of pixels."""
    n = len(images)
    blocks = images.astype(np.float32).reshape(n, 3, 12, 4, 16, 4).mean(axis=(3, 5)) / 255
    return blocks.reshape(n, -1)


def ms_per_step(step, params, x, y, lr, steps: int) -> tuple[float, dict]:
    """Median duration of one step, in milliseconds; also the parameters after the steps."""
    durations = []
    for _ in range(steps):
        started = time.perf_counter()
        params, loss = step(params, x, y, lr)
        loss.block_until_ready()  # JAX computes asynchronously: wait for the result
        durations.append((time.perf_counter() - started) * 1000)
    return statistics.median(durations), params


def main() -> None:
    x_train, y_train = data.load_split("train")
    x_val, y_val = data.load_split("val")
    f_train, f_val = features(x_train), features(x_val)
    mean, std = f_train.mean(axis=0), f_train.std(axis=0) + 1e-6
    x = jnp.asarray((f_train - mean) / std)
    xv = jnp.asarray((f_val - mean) / std)
    y, yv = jnp.asarray(y_train), jnp.asarray(y_val)
    print(f"JAX {jax.__version__} on {jax.devices()[0].platform}; features {x.shape}")

    # 1. The linear classifier, your sgd_step without and with jit.
    params = {"w": jnp.zeros((x.shape[1], 6)), "b": jnp.zeros(6)}
    eager_ms, _ = ms_per_step(sgd_step, params, x, y, 0.1, steps=20)
    jitted = jax.jit(sgd_step)
    started = time.perf_counter()
    params, loss = jitted(params, x, y, 0.1)
    loss.block_until_ready()
    compile_ms = (time.perf_counter() - started) * 1000
    jit_ms, params = ms_per_step(jitted, params, x, y, 0.1, steps=300)
    accuracy = float(jnp.mean(jnp.argmax(linear_logits(params, xv), axis=1) == yv))
    print(f"linear: without jit {eager_ms:.2f} ms per step; with jit: first call "
          f"{compile_ms:.0f} ms (tracing + compilation), then {jit_ms:.3f} ms per step "
          f"({eager_ms / jit_ms:.0f} times faster)")  # fmt: skip
    print(f"linear: loss {float(cross_entropy(params, x, y)):.3f} after 301 steps, "
          f"val accuracy {accuracy:.3f}")  # fmt: skip

    # 2. A small network: explicit random keys for its initial weights.
    key = jax.random.key(0)
    k1, k2 = jax.random.split(key)  # two independent keys; never reuse a key
    h, d = 128, x.shape[1]
    mlp_params = {
        "w1": jax.random.normal(k1, (h, d)) / jnp.sqrt(d),
        "b1": jnp.zeros(h),
        "w2": jax.random.normal(k2, (6, h)) / jnp.sqrt(h),
        "b2": jnp.zeros(6),
    }
    same = bool(jnp.array_equal(jax.random.normal(k1, (3,)), jax.random.normal(k1, (3,))))
    print(f"same key, same numbers: {same}")

    def mean_loss(p, xs, ys):
        return jnp.mean(jax.vmap(example_loss, in_axes=(None, 0, 0))(p, xs, ys))

    @jax.jit
    def train_step(p, xs, ys, lr):
        loss, grads = jax.value_and_grad(mean_loss)(p, xs, ys)
        return jax.tree.map(lambda w, g: w - lr * g, p, grads), loss

    for _ in range(500):
        mlp_params, loss = train_step(mlp_params, x, y, 0.2)
    predicted = jnp.argmax(batched_mlp(mlp_params, xv), axis=1)
    print(f"mlp: loss {float(loss):.3f} after 500 steps, "
          f"val accuracy {float(jnp.mean(predicted == yv)):.3f}")  # fmt: skip

    # Your per_example_grads: one gradient per training image, its size (the L2 norm).
    grads = per_example_grads(mlp_params, x, y)
    squares = sum(jnp.sum(g.reshape(len(x), -1) ** 2, axis=1) for g in jax.tree.leaves(grads))
    norms = np.asarray(jnp.sqrt(squares))
    train_predicted = np.asarray(jnp.argmax(batched_mlp(mlp_params, x), axis=1))
    print(f"per-example gradient norms: median {np.median(norms):.3f}, max {norms.max():.3f}")
    print("the 5 training images with the largest gradient:")
    for i in np.argsort(norms)[::-1][:5]:
        print(f"  image {i:4d}: norm {norms[i]:.2f}, label {data.CLASSES[y_train[i]]:<9} "
              f"predicted {data.CLASSES[train_predicted[i]]}")  # fmt: skip


if __name__ == "__main__":
    main()
