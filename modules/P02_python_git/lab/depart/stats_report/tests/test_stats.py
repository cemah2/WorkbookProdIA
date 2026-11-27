import pytest
from stats_utils import mean, spread


def test_mean():
    assert mean([1, 2, 3, 4]) == 2.5


def test_spread():
    assert spread([3, 10, 5]) == 7


def test_mean_empty():
    with pytest.raises(ValueError):
        mean([])
