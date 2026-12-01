"""Tests of P09.11 (modules/P09_entrainer_vite/katas/slow_loader.py): a slow Dataset.

Oracle: the normalization formula applied to the arrays; a spy counts how many times the
file is opened."""

import io

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

MEAN, STD = (0.6, 0.5, 0.4), (0.2, 0.25, 0.3)


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


@pytest.fixture
def npz(tmp_path):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(120, 3, 8, 10), dtype=np.uint8)
    labels = rng.integers(0, 6, size=120).astype(np.int64)
    path = tmp_path / "images.npz"
    np.savez(path, images=images, labels=labels)
    return path, images, labels


@pytest.fixture
def count_array_reads(monkeypatch):
    """Counts the arrays taken out of an .npz archive (data["images"] reads the whole array)."""
    calls = []
    npz_file = type(np.load(io.BytesIO(_tiny_npz())))
    real_getitem = npz_file.__getitem__

    def spy(self, key):
        calls.append(key)
        return real_getitem(self, key)

    monkeypatch.setattr(npz_file, "__getitem__", spy)
    return calls


def _tiny_npz() -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, a=np.zeros(1))
    return buffer.getvalue()


@pytest.fixture
def count_loads(monkeypatch):
    calls = []
    real_load = np.load

    def spy(*args, **kwargs):
        calls.append(args[0] if args else kwargs.get("file"))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(np, "load", spy)
    return calls


def expected_item(images, labels, i):
    image = (
        torch.from_numpy(images[i]).float() / 255 - torch.tensor(MEAN).view(3, 1, 1)
    ) / torch.tensor(STD).view(3, 1, 1)
    return image, int(labels[i])


def test_items_are_right_and_the_file_is_read_once(kata, npz, count_loads):
    path, images, labels = npz
    dataset = kata("slow_loader").ArrayImages(path, MEAN, STD)
    for i in (0, 57, 119):
        image, label = dataset[i]
        want_image, want_label = expected_item(images, labels, i)
        if image.dtype != torch.float32 or not torch.allclose(image, want_image, atol=1e-6):
            fail(
                f"dataset[{i}] : attendu l'image normalisée en float32, obtenu {image.dtype} "
                f"différente de la formule"
            )
        if int(label) != want_label:
            fail(f"dataset[{i}] : label attendu {want_label}, obtenu {label}")
    if len(dataset) != 120:
        fail(f"len(dataset) : attendu 120, obtenu {len(dataset)}")
    if len(count_loads) > 1:
        fail(
            f"lectures du fichier pour 3 exemples : attendu au plus 1 (dans __init__), obtenu "
            f"{len(count_loads)}"
        )


def test_a_whole_epoch_reads_the_file_once(kata, npz, count_loads):
    path, images, labels = npz
    dataset = kata("slow_loader").ArrayImages(path, MEAN, STD)
    seen = 0
    for x, y in DataLoader(
        dataset, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(0)
    ):
        seen += len(y)
        if x.shape[1:] != (3, 8, 10) or x.dtype != torch.float32 or y.dtype != torch.int64:
            fail(
                f"batch : attendu (…, 3, 8, 10) float32 et des labels int64, obtenu "
                f"{tuple(x.shape)} "
                f"{x.dtype} et {y.dtype}"
            )
    if seen != 120:
        fail(f"exemples vus en une epoch : attendu 120, obtenu {seen}")
    if len(count_loads) > 1:
        fail(
            f"lectures du fichier pour une epoch de 120 exemples : attendu au plus 1, obtenu "
            f"{len(count_loads)}"
        )


def test_items_do_not_read_the_arrays_again(kata, npz, count_array_reads):
    path, images, labels = npz
    dataset = kata("slow_loader").ArrayImages(path, MEAN, STD)
    count_array_reads.clear()  # what __init__ read does not count
    for i in (3, 64, 100):
        dataset[i]
    if count_array_reads:
        names = ", ".join(map(str, count_array_reads))
        fail(
            f"tableaux lus dans l'archive pendant 3 accès dataset[i] : attendu 0 (tout est lu une "
            f"fois, avant), obtenu {len(count_array_reads)} ({names})"
        )
