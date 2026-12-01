"""Tests of P08.7 (modules/P08_boucle_entrainement/katas/sequences.py).

Oracle: torch.nn.utils.rnn.pad_sequence for the padding."""

import random

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def random_sequences(n: int, seed: int, max_len: int = 40) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    sequences = [[rng.randint(1, 99) for _ in range(rng.randint(1, max_len))] for _ in range(n)]
    labels = [rng.randint(0, 4) for _ in range(n)]
    return sequences, labels


def test_dataset_returns_int64_tensors_and_labels(kata, expect_error):
    m = kata("sequences")
    ds = m.SequenceDataset([[5, 2, 9], [7], [1, 1]], [1, 0, 2])
    if len(ds) != 3:
        fail(f"len(dataset) : attendu 3, obtenu {len(ds)}")
    x, y = ds[0]
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int64 or x.tolist() != [5, 2, 9]:
        fail(f"dataset[0][0] : attendu tensor([5, 2, 9]) en int64, obtenu {x!r}")
    if y != 1 or not isinstance(y, int):
        fail(f"dataset[0][1] : attendu l'entier 1, obtenu {y!r}")
    expect_error(ValueError, lambda: m.SequenceDataset([[1], [2]], [0]), "2 séquences, 1 label")
    expect_error(ValueError, lambda: m.SequenceDataset([[1], []], [0, 1]), "une séquence vide")


def test_pad_collate_matches_pad_sequence(kata):
    m = kata("sequences")
    sequences, labels = random_sequences(7, seed=1)
    batch = [(torch.tensor(s), y) for s, y in zip(sequences, labels, strict=True)]
    for pad_value in (0, -1):
        padded, lengths, got_labels = m.pad_collate(batch, pad_value=pad_value)
        expected = pad_sequence([x for x, _ in batch], batch_first=True, padding_value=pad_value)
        if padded.shape != expected.shape or padded.dtype != torch.int64:
            fail(
                f"forme et type de padded (pad_value={pad_value}) : attendu "
                f"{tuple(expected.shape)} en int64, obtenu {tuple(padded.shape)} en {padded.dtype}"
            )
        if not torch.equal(padded, expected):
            row = int((padded != expected).any(dim=1).nonzero()[0])
            fail(
                f"padded, ligne {row} (pad_value={pad_value}) : attendu "
                f"{expected[row].tolist()}, obtenu {padded[row].tolist()}"
            )
    expected_lengths = [len(s) for s in sequences]
    if lengths.dtype != torch.int64 or lengths.tolist() != expected_lengths:
        fail(f"lengths : attendu {expected_lengths} en int64, obtenu {lengths!r}")
    if got_labels.dtype != torch.int64 or got_labels.tolist() != labels:
        fail(f"labels : attendu {labels} en int64, obtenu {got_labels!r}")


def test_pad_collate_rejects_an_empty_batch(kata, expect_error):
    m = kata("sequences")
    expect_error(ValueError, lambda: m.pad_collate([]), "pad_collate([])")


def test_dataloader_with_pad_collate(kata):
    m = kata("sequences")
    sequences, labels = random_sequences(10, seed=2)
    loader = DataLoader(
        m.SequenceDataset(sequences, labels), batch_size=4, collate_fn=m.pad_collate
    )
    batches = list(loader)
    if [len(b[0]) for b in batches] != [4, 4, 2]:
        fail(f"tailles des batches : attendu [4, 4, 2], obtenu {[len(b[0]) for b in batches]}")
    padded, lengths, got_labels = batches[1]
    expected = pad_sequence([torch.tensor(s) for s in sequences[4:8]], batch_first=True)
    if not torch.equal(padded, expected):
        fail(
            "deuxième batch du DataLoader : attendu les séquences 4 à 7 complétées par des 0, "
            f"obtenu {padded.tolist()}"
        )
    if lengths.tolist() != [len(s) for s in sequences[4:8]] or got_labels.tolist() != labels[4:8]:
        fail(
            f"deuxième batch : lengths ou labels faux, obtenu {lengths.tolist()}, "
            f"{got_labels.tolist()}"
        )


def test_padding_mask(kata, expect_error):
    m = kata("sequences")
    lengths = torch.tensor([3, 1, 4])
    expected = torch.tensor(
        [[True, True, True, False], [True, False, False, False], [True, True, True, True]]
    )
    got = m.padding_mask(lengths)
    if got.dtype != torch.bool or got.shape != (3, 4) or not torch.equal(got, expected):
        fail(f"padding_mask([3, 1, 4]) : attendu {expected.tolist()}, obtenu {got.tolist()}")
    wide = m.padding_mask(lengths, max_len=6)
    if wide.shape != (3, 6) or wide[:, 4:].any() or not torch.equal(wide[:, :4], expected):
        fail(
            f"padding_mask avec max_len=6 : attendu 2 colonnes de False en plus, obtenu "
            f"{wide.tolist()}"
        )
    expect_error(ValueError, lambda: m.padding_mask(lengths, max_len=2), "max_len=2 < 4")


def test_bucket_sampler_is_a_partition_in_increasing_lengths(kata):
    m = kata("sequences")
    sequences, _ = random_sequences(50, seed=3)
    lengths = [len(s) for s in sequences]
    sampler = m.BucketBatchSampler(lengths, batch_size=8, shuffle=False)
    batches = list(sampler)
    if len(sampler) != 7 or len(batches) != 7:
        fail(
            f"nombre de batches pour 50 exemples par 8 : attendu 7, obtenu len={len(sampler)}, "
            f"{len(batches)} produits"
        )
    flat = sorted(i for b in batches for i in b)
    if flat != list(range(50)):
        fail(
            "chaque indice doit apparaître une fois exactement : attendu 0 à 49, obtenu "
            f"{len(flat)} indices dont {len(set(flat))} distincts"
        )
    maxima = [max(lengths[i] for i in b) for b in batches]
    if maxima != sorted(maxima):
        fail(
            f"sans shuffle, longueur maximale de chaque batch : attendu croissante, obtenu {maxima}"
        )

    def padding(batches: list[list[int]]) -> int:
        return sum(len(b) * max(lengths[i] for i in b) for b in batches) - sum(lengths)

    in_index_order = [list(range(k, min(k + 8, 50))) for k in range(0, 50, 8)]
    if padding(batches) > padding(in_index_order) / 2:
        fail(
            f"cases de padding : attendu au plus la moitié de celles d'un découpage dans l'ordre "
            f"des indices ({padding(in_index_order)}), obtenu {padding(batches)}"
        )


def test_bucket_sampler_shuffles_batches_per_epoch_reproducibly(kata):
    m = kata("sequences")
    lengths = [len(s) for s in random_sequences(64, seed=4)[0]]
    reference = list(m.BucketBatchSampler(lengths, batch_size=4, shuffle=False))
    sampler = m.BucketBatchSampler(lengths, batch_size=4, shuffle=True, seed=7)
    sampler.set_epoch(0)
    epoch0 = list(sampler)
    again = m.BucketBatchSampler(lengths, batch_size=4, shuffle=True, seed=7)
    again.set_epoch(0)
    if list(again) != epoch0:
        fail(
            "même graine, même epoch : attendu les mêmes batches dans le même ordre, obtenu "
            "un autre ordre"
        )
    sampler.set_epoch(1)
    epoch1 = list(sampler)
    if epoch1 == epoch0:
        fail("epoch 1 après epoch 0 : attendu un autre ordre des batches, obtenu le même")
    if sorted(map(sorted, epoch0)) != sorted(map(sorted, reference)):
        fail(
            "avec shuffle : attendu les mêmes batches que sans shuffle (seul leur ordre change), "
            "obtenu des batches différents"
        )


def test_bucket_sampler_drop_last_and_dataloader(kata, expect_error):
    m = kata("sequences")
    sequences, labels = random_sequences(30, seed=5)
    lengths = [len(s) for s in sequences]
    sampler = m.BucketBatchSampler(lengths, batch_size=8, shuffle=True, drop_last=True)
    batches = list(sampler)
    if len(sampler) != 3 or [len(b) for b in batches] != [8, 8, 8]:
        fail(
            f"drop_last avec 30 exemples par 8 : attendu 3 batches de 8, obtenu "
            f"len={len(sampler)} et {[len(b) for b in batches]}"
        )
    loader = DataLoader(
        m.SequenceDataset(sequences, labels),
        batch_sampler=m.BucketBatchSampler(lengths, batch_size=8, shuffle=False),
        collate_fn=m.pad_collate,
    )
    first_padded, first_lengths, _ = next(iter(loader))
    if first_padded.shape[1] != max(first_lengths.tolist()):
        fail(
            f"largeur du premier batch : attendu sa plus grande longueur, "
            f"{max(first_lengths.tolist())}, obtenu {first_padded.shape[1]}"
        )
    expect_error(ValueError, lambda: m.BucketBatchSampler(lengths, batch_size=0), "batch_size=0")
