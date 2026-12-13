"""01/KH-HL A2 (26/11/2026): forecast input substitutes for the intent tests (masked / delayed / frozen)."""
import pytest
import torch

from intent_policy.eval.runner import ForecastSubstitute

K, V = 'observation.human_forecast', 'observation.forecast_valid'


def tick(i, valid=1.0):
    return {K: torch.full((1, 4), float(i)), V: torch.tensor([[valid]]), 'observation.state': torch.zeros(1, 2)}


def test_masked():
    out = ForecastSubstitute('masked', K, V)(tick(3))
    assert out[K].abs().sum() == 0 and out[V].sum() == 0 and 'observation.state' in out


def test_delayed_uses_forecast_k_ticks_earlier_and_masks_the_start():
    s = ForecastSubstitute('delayed', K, V, delay_ticks=2)
    got = [s(tick(i)) for i in range(6)]
    assert got[0][V].sum() == 0 and got[1][V].sum() == 0                       # no forecast older than the start
    assert [float(g[K][0, 0]) for g in got[2:]] == [0., 1., 2., 3.]           # tick i gets the forecast of i - 2
    assert all(g['observation.state'] is not None for g in got)


def test_frozen_keeps_first_valid():
    s = ForecastSubstitute('frozen', K, V)
    a = s(tick(0, valid=0.0)); b = s(tick(1)); c = s(tick(5))
    assert float(a[V]) == 0 and float(b[K][0, 0]) == 1 and float(c[K][0, 0]) == 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        ForecastSubstitute('true', K, V)
    with pytest.raises(ValueError):
        ForecastSubstitute('delayed', K, V)
