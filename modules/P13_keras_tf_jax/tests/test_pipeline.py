"""Tests of the kata P13.9: a tf.data pipeline (pipeline.py).

Oracle: the same conversion written with NumPy (transpose, divide by 255).
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def data(n=10, height=4, width=6, seed=0):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, 3, height, width), dtype=np.uint8)
    labels = np.arange(n, dtype=np.int64) % 6
    return images, labels


def epoch(dataset) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(x.numpy(), y.numpy()) for x, y in dataset]


def order_of(batches, images) -> list[int]:
    """The index of each image seen, in order, recognized by its pixels (-1: not found)."""
    lookup = {np.transpose(image, (1, 2, 0)).tobytes(): i for i, image in enumerate(images)}
    return [
        lookup.get(np.round(x * 255).astype(np.uint8).tobytes(), -1)
        for x_batch, _ in batches
        for x in x_batch
    ]


def test_types_shapes_and_values(kata):
    pipeline = kata("pipeline")
    images, labels = data()
    dataset = pipeline.make_dataset(images, labels, batch_size=4, training=False)
    x_spec, y_spec = dataset.element_spec
    if (x_spec.dtype.name, y_spec.dtype.name) != ("float32", "int32"):
        fail(f"types : attendu (float32, int32), obtenu ({x_spec.dtype.name}, {y_spec.dtype.name})")
    if tuple(x_spec.shape)[1:] != (4, 6, 3):
        fail(
            f"forme d'une image : attendu (4, 6, 3) (canaux en dernier), obtenu "
            f"{tuple(x_spec.shape)[1:]}"
        )
    batches = epoch(dataset)
    x = np.concatenate([b[0] for b in batches])
    want = np.transpose(images, (0, 2, 3, 1)).astype(np.float32) / 255
    if x.shape != want.shape or not np.allclose(x, want, atol=1e-6):
        fail(
            "valeurs (training=False) : attendu les pixels / 255, canaux en dernier, dans "
            "l'ordre des images, obtenu autre chose"
        )
    y = np.concatenate([b[1] for b in batches])
    if not np.array_equal(y, labels):
        fail(f"étiquettes (training=False) : attendu {labels.tolist()}, obtenu {y.tolist()}")


def test_evaluation_keeps_the_last_small_batch(kata):
    pipeline = kata("pipeline")
    images, labels = data(n=10)
    sizes = [
        len(y)
        for _, y in epoch(pipeline.make_dataset(images, labels, batch_size=4, training=False))
    ]
    if sizes != [4, 4, 2]:
        fail(
            f"10 images, batch_size=4, training=False : attendu des batches [4, 4, 2], "
            f"obtenu {sizes}"
        )


def test_training_batches_are_full_and_cover_the_set(kata):
    pipeline = kata("pipeline")
    images, labels = data(n=22)
    batches = epoch(pipeline.make_dataset(images, labels, batch_size=5, training=True, seed=1))
    sizes = [len(y) for _, y in batches]
    if sizes != [5, 5, 5, 5]:
        fail(f"22 images, batch_size=5, training=True : attendu 4 batches de 5, obtenu {sizes}")
    seen = order_of(batches, images)
    if len(set(seen)) != 20:
        fail(f"une epoch d'entraînement : attendu 20 images différentes, obtenu {len(set(seen))}")
    seen_labels = np.concatenate([y for _, y in batches])
    if not np.array_equal(seen_labels, labels[seen]):
        fail("entraînement : attendu chaque image avec SON étiquette, obtenu des paires mélangées")


def test_training_shuffles_reproducibly(kata):
    pipeline = kata("pipeline")
    images, labels = data(n=40)
    first = pipeline.make_dataset(images, labels, batch_size=8, training=True, seed=3)
    epoch1, epoch2 = order_of(epoch(first), images), order_of(epoch(first), images)
    if epoch1 == sorted(epoch1):
        fail("training=True : attendu un ordre mélangé, obtenu l'ordre d'origine")
    if epoch1 == epoch2:
        fail("training=True : attendu un ordre différent à chaque epoch, obtenu deux fois le même")
    again = order_of(
        epoch(pipeline.make_dataset(images, labels, batch_size=8, training=True, seed=3)), images
    )
    if again != epoch1:
        fail("même seed : attendu le même ordre pour deux datasets, obtenu deux ordres différents")
    other = order_of(
        epoch(pipeline.make_dataset(images, labels, batch_size=8, training=True, seed=4)), images
    )
    if other == epoch1:
        fail("seeds 3 et 4 : attendu deux ordres différents, obtenu le même")


def test_training_shuffles_examples_not_batches(kata):
    pipeline = kata("pipeline")
    images, labels = data(n=64)
    seen = order_of(
        epoch(pipeline.make_dataset(images, labels, batch_size=8, training=True)), images
    )
    blocks = [sorted(seen[i : i + 8]) for i in range(0, len(seen), 8)]
    if all(block == list(range(block[0], block[0] + 8)) for block in blocks):
        fail(
            "training=True, 64 images rangées : attendu des batches d'images mélangées, obtenu "
            "des batches de 8 images consécutives, seulement dans le désordre : shuffle après "
            "batch ?"
        )


def test_training_shuffles_over_the_whole_set(kata):
    pipeline = kata("pipeline")
    images, labels = data(n=64)
    dataset = pipeline.make_dataset(images, labels, batch_size=8, training=True, seed=5)
    highest = [max(order_of([next(iter(dataset))], images)) for _ in range(3)]
    if max(highest) < 48:
        fail(
            f"training=True, 64 images rangées, 3 epochs : attendu au moins une fois une image "
            f"de la fin du jeu dans le premier batch, obtenu au plus l'image {max(highest)} : "
            f"un réservoir de mélange plus petit que le jeu ?"
        )


def test_inputs_are_not_modified(kata):
    pipeline = kata("pipeline")
    images, labels = data()
    before = images.copy(), labels.copy()
    epoch(pipeline.make_dataset(images, labels, batch_size=3, training=True))
    if not (np.array_equal(images, before[0]) and np.array_equal(labels, before[1])):
        fail("make_dataset : attendu les tableaux d'entrée intacts, obtenu des tableaux modifiés")


@pytest.mark.parametrize(
    "case, args",
    [
        ("des images (N, H, W, 3)", (np.zeros((4, 5, 6, 3), np.uint8), np.zeros(4), 2)),
        ("9 étiquettes pour 10 images", (np.zeros((10, 3, 4, 4), np.uint8), np.zeros(9), 2)),
        ("batch_size=0", (np.zeros((10, 3, 4, 4), np.uint8), np.zeros(10), 0)),
    ],
)
def test_invalid_inputs(kata, expect_error, case, args):
    pipeline = kata("pipeline")
    images, labels, batch_size = args
    expect_error(
        ValueError,
        lambda: pipeline.make_dataset(images, labels, batch_size=batch_size, training=False),
        f"make_dataset avec {case}",
    )
