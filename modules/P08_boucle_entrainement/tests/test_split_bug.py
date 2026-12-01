"""Tests of P08.12 (modules/P08_boucle_entrainement/katas/split_bug.py): a train/val split.

Oracle: a dictionary image -> label built from the original data."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def data(n: int = 200):
    g = torch.Generator().manual_seed(0)
    images = torch.randn(n, 1, 4, 4, generator=g)
    labels = torch.randint(0, 10, (n,), generator=g)
    return images, labels


def test_every_image_keeps_its_label(kata):
    split = kata("split_bug").train_val_split
    images, labels = data()
    truth = {
        tuple(img.flatten().tolist()): int(lab) for img, lab in zip(images, labels, strict=True)
    }
    train, val = split(images, labels, val_fraction=0.2, seed=0)
    for name, part in (("validation", val), ("entraînement", train)):
        wrong = sum(truth[tuple(img.flatten().tolist())] != int(lab) for img, lab in part)
        if wrong:
            fail(
                f"{name} : attendu 0 image avec le label d'une autre, obtenu {wrong} sur "
                f"{len(part)} "
                f"(regarde quelques paires (image, label) avant et après)"
            )


def test_sizes_partition_and_shuffle(kata):
    split = kata("split_bug").train_val_split
    images, labels = data()
    train, val = split(images, labels, val_fraction=0.25, seed=1)
    if (len(train), len(val)) != (150, 50):
        fail(
            f"tailles avec val_fraction=0.25 : attendu (150, 50), obtenu ({len(train)}, {len(val)})"
        )
    seen = sorted(tuple(img.flatten().tolist()) for part in (train, val) for img, _ in part)
    if seen != sorted(tuple(img.flatten().tolist()) for img in images):
        fail(
            "chaque image doit être dans une seule partie : attendu une partition, obtenu des "
            "images en double ou perdues"
        )
    first_val = val[0][0]
    if torch.equal(first_val, images[0]) and torch.equal(val[1][0], images[1]):
        fail("ordre de la validation : attendu un ordre mélangé, obtenu l'ordre d'origine")
    again_train, again_val = split(images, labels, val_fraction=0.25, seed=1)
    pairs = [
        (a[1] == b[1]).item() and torch.equal(a[0], b[0])
        for a, b in zip(val, again_val, strict=True)
    ]
    if not all(pairs):
        fail("même graine : attendu le même découpage, obtenu un autre")
    # and labels must match too (the bug breaks this even when the partition looks right)
    truth = {
        tuple(img.flatten().tolist()): int(lab) for img, lab in zip(images, labels, strict=True)
    }
    if any(truth[tuple(img.flatten().tolist())] != int(lab) for img, lab in again_train):
        fail("entraînement : attendu chaque image avec son label, obtenu des paires mélangées")
