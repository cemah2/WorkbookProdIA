"""Contract of the SLO arithmetic: burn rates, thresholds, detection time, budget spent (J6)."""

import math

import pytest

from trivision_serve.slo import (
    budget_consumed,
    burn_rate_threshold,
    detection_minutes,
    error_ratio_threshold,
)


def test_the_burn_rates_of_the_sre_workbook():
    assert burn_rate_threshold(0.02, 1, 30) == pytest.approx(14.4)
    assert burn_rate_threshold(0.05, 6, 30) == pytest.approx(6.0)
    assert burn_rate_threshold(0.10, 72, 30) == pytest.approx(1.0)
    assert burn_rate_threshold(0.02, 1, 28) == pytest.approx(13.44)


def test_error_ratio_thresholds():
    assert error_ratio_threshold(14.4, 0.995) == pytest.approx(0.072)
    assert error_ratio_threshold(6, 0.99) == pytest.approx(0.06)
    assert error_ratio_threshold(1, 0.999) == pytest.approx(0.001)


def test_detection_time():
    assert detection_minutes(0.5, 0.995, 14.4, 1) == pytest.approx(8.64)
    assert detection_minutes(1.0, 0.995, 14.4, 1) == pytest.approx(4.32)
    assert detection_minutes(0.5, 0.995, 6, 6) == pytest.approx(21.6)
    assert detection_minutes(0.05, 0.995, 14.4, 1) == math.inf, "5 % never reaches 7.2 %"
    assert detection_minutes(0.072, 0.995, 14.4, 1) == math.inf, "exactly the threshold: never"


def test_budget_consumed():
    assert budget_consumed(3000, 51_840_000, 0.995) == pytest.approx(0.011574, rel=1e-4)
    assert budget_consumed(0, 1000, 0.99) == 0
    assert budget_consumed(30, 1000, 0.99) == pytest.approx(3.0), "overspent: more than 1"


INVALID = [
    lambda: burn_rate_threshold(0, 1, 30),
    lambda: burn_rate_threshold(1.5, 1, 30),
    lambda: burn_rate_threshold(0.02, 0, 30),
    lambda: burn_rate_threshold(0.02, 1, 0),
    lambda: burn_rate_threshold(0.5, 800, 30),
    lambda: error_ratio_threshold(0, 0.99),
    lambda: error_ratio_threshold(14.4, 1),
    lambda: error_ratio_threshold(14.4, 0),
    lambda: detection_minutes(0, 0.995, 14.4, 1),
    lambda: detection_minutes(1.5, 0.995, 14.4, 1),
    lambda: detection_minutes(0.5, 0.995, 14.4, 0),
    lambda: detection_minutes(0.5, 1.2, 14.4, 1),
    lambda: budget_consumed(-1, 1000, 0.99),
    lambda: budget_consumed(1, 0, 0.99),
    lambda: budget_consumed(1, 1000, 1),
]
INVALID_IDS = [
    "burn: no budget", "burn: budget > 1", "burn: no window", "burn: no period",
    "burn: window longer than the period", "threshold: burn 0", "threshold: objective 1",
    "threshold: objective 0", "detect: ratio 0", "detect: ratio > 1", "detect: no window",
    "detect: objective > 1", "consumed: negative", "consumed: no requests",
    "consumed: objective 1",
]  # fmt: skip


@pytest.mark.parametrize("call", INVALID, ids=INVALID_IDS)
def test_invalid_arguments(call):
    with pytest.raises(ValueError):
        call()
