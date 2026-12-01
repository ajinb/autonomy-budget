"""Misuse of the library surface fails loudly instead of skewing the budget."""

import math

import pytest

from autonomy_budget.budget import AutonomyBudget, CusumDetector


def _budget():
    return AutonomyBudget(allowance=10, window=100, fast_burn_window=10, fast_burn_multiplier=5)


@pytest.mark.parametrize("severity", [-1.0, math.nan])
def test_negative_or_nan_severity_is_rejected(severity):
    b = _budget()
    with pytest.raises(ValueError, match="severity"):
        b.record_wrong_action(0, severity)
    assert b.remaining(0) == 10


def test_out_of_order_tick_is_rejected():
    b = _budget()
    b.record_wrong_action(100, 1.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        b.record_wrong_action(50, 1.0)
    # The window still ages out exactly on schedule.
    assert b.remaining(199) == 9
    assert b.remaining(200) == 10


def test_same_tick_is_fine():
    b = _budget()
    b.record_wrong_action(5, 1.0)
    b.record_wrong_action(5, 2.0)
    assert b.remaining(5) == 7


@pytest.mark.parametrize(
    "kwargs",
    [
        {"allowance": 0},
        {"window": 0},
        {"fast_burn_window": 200},
        {"fast_burn_multiplier": 0},
    ],
)
def test_nonsensical_budget_parameters_are_rejected(kwargs):
    params = {"allowance": 10, "window": 100, "fast_burn_window": 10, "fast_burn_multiplier": 5}
    params.update(kwargs)
    with pytest.raises(ValueError):
        AutonomyBudget(**params)


def test_cusum_rejects_bad_parameters_and_severities():
    with pytest.raises(ValueError):
        CusumDetector(k=-1, h=5)
    with pytest.raises(ValueError):
        CusumDetector(k=1, h=0)
    with pytest.raises(ValueError):
        CusumDetector(k=1, h=5).record_wrong_action(0, -2)
