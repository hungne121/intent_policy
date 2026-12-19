"""43/QĐ-HL, 01/KH-HL A1 (26/11/2026): IA-ACT without the forecast encoder + decision loss, W windows by payload."""

from pathlib import Path

import numpy as np
import torch
import yaml
from test_m_star import CFG as MSTAR
from test_m_star import mstar
from test_step2_forecast_token import batch

from intent_policy.policies.decision_windows import decision_mask, episode_windows

ROOT = Path(__file__).resolve().parents[1]
DL = yaml.safe_load((ROOT / 'configs/policy/ia_act_dl.yaml').read_text())
DL0 = yaml.safe_load((ROOT / 'configs/policy/ia_act_dl_a0.yaml').read_text())

W_EP = dict(
    task_name='W1',
    fault_start=None,
    events=[
        dict(event='avoid_decision', t=0.0, decision='continue', forecast=False),
        dict(event='avoid_decision', t=1.0, decision='wait', forecast=True),
        dict(event='avoid_decision', t=3.0, decision='continue', forecast=True),
        dict(event='avoid_decision', t=5.0, decision='reroute', forecast=False),
        dict(event='robot_claims', t=6.0, claim='can0'),
    ],
)


def test_configs_differ_from_mstar_only_where_intended():
    keep = {'forecast_n_layers', 'decision_loss'}
    for c in (DL, DL0):
        assert {k for k in MSTAR if MSTAR[k] != c.get(k)} <= keep and set(c) == set(MSTAR)
        assert (
            c['forecast_n_layers'] == 0
            and c['forecast_arch'] == 'structured_transformer'
            and c['forecast_in_cvae'] is False
        )
        w = dict(c['decision_loss']['event_windows'])
        assert w.pop('avoid')['events'] == ['avoid_decision']
        assert w == MSTAR['decision_loss']['event_windows']  # the other windows unchanged
    assert DL['decision_loss']['alpha'] == 2.0 and DL0['decision_loss']['alpha'] == 0.0
    assert DL['decision_loss']['event_windows'] == DL0['decision_loss']['event_windows']


def test_w_avoid_window_payload_filter():
    out = episode_windows(W_EP, DL['decision_loss']['event_windows'])
    assert [(lo, hi, k) for lo, hi, k in out if k == 'avoid'] == [(1.0, 1.5, 'avoid')]  # only forecast & not continue
    t = np.arange(0, 8, 0.5)
    m, share = decision_mask(np.zeros(len(t), int), t, {0: W_EP}, DL['decision_loss']['event_windows'])
    assert m[(t >= 1) & (t <= 1.5)].all() and m.sum() == 2 and share['W1'] > 0


def test_mstar_windows_unchanged_without_filter():
    # the M* yaml has no match / exclude: every event of a listed name still counts, and W gets no window
    assert episode_windows(W_EP, MSTAR['decision_loss']['event_windows']) == []
    w = {'k': {'events': ['avoid_decision'], 't_before': 0.0, 't_after': 0.5}}
    assert len(episode_windows(W_EP, w)) == 4


def test_no_encoder_tokens_train():
    p = mstar(forecast_n_layers=0)
    fe = p.forecast_encoder
    assert len(fe.layers) == 0 and fe.n_tokens == 60 and p.model.n_extra == 60
    p.train()
    b = dict(batch(), decision_mask=torch.tensor([1, 0, 1]))
    b['observation.forecast_valid'] = torch.ones(3, 1)
    loss, _ = p.forward(b)
    assert torch.isfinite(loss)
    loss.backward()
    assert sum(float(q.grad.abs().sum()) for q in fe.parameters() if q.grad is not None) > 0
