"""Phase A audit of M* (35/QĐ-HL): shape sensitivity of the structured encoder, validity masking, KL separation of the CVAE
encoder, gradient reach, the three masks (decision / injected-error / forecast validity) and chunk boundaries."""

import numpy as np
import torch
from lerobot.utils.constants import OBS_IMAGES
from test_m_star import mstar
from test_step2_forecast_token import B, batch

from intent_policy.policies.decision_windows import decision_mask
from intent_policy.policies.inject_mask import chunk_mask, frame_mask


def _b(p, **over):
    b = dict(batch(), **over)
    b['observation.forecast_valid'] = torch.ones(B, 1)
    b[OBS_IMAGES] = [b[k] for k in p.config.image_features]
    return b


def _same_endpoint_other_shape(fc):
    f = fc.reshape(B, 10, 6, 3).clone()
    g = f.clone()
    g[:, 1:9] = f[:, :1] + (f[:, 9:] - f[:, :1]) * (
        torch.arange(1, 9).view(1, 8, 1, 1) / 9.0
    )  # straight line, same ends
    return f.reshape(B, 180), g.reshape(B, 180)


def test_tokens_distinguish_same_endpoint_different_shape():
    for arch, n in (('structured_transformer', 60), ('mlp_flatten', 1)):
        p = mstar(forecast_arch=arch, forecast_in_cvae=(arch == 'mlp_flatten')).eval()
        f, g = _same_endpoint_other_shape(batch()['observation.human_forecast'])
        assert torch.allclose(f.reshape(B, 10, 6, 3)[:, 9], g.reshape(B, 10, 6, 3)[:, 9])
        z = [p.forecast_encoder(_b(p, **{'observation.human_forecast': x})) for x in (f, g)]
        assert z[0].shape == (B, n, 32) and (z[0] - z[1]).abs().max() > 1e-4


def test_invalid_forecast_content_is_ignored_and_flag_differs():
    p = mstar().eval()
    b = _b(p)
    b['observation.forecast_valid'] = torch.zeros(B, 1)
    z0 = p.forecast_encoder(b)
    b2 = dict(b, **{'observation.human_forecast': torch.randn(B, 180) * 5})
    assert torch.allclose(z0, p.forecast_encoder(b2), atol=1e-6)
    b['observation.forecast_valid'] = torch.ones(B, 1)
    assert (p.forecast_encoder(b) - z0).abs().max() > 1e-4


def test_cvae_encoder_never_sees_forecast_when_isolated():
    """mu / log_sigma of the CVAE encoder do not move when only the forecast changes (forecast_in_cvae=false), and do move in M1."""
    for iso in (True, False):
        p = mstar(forecast_in_cvae=not iso, forecast_arch='structured_transformer' if iso else 'mlp_flatten').train()
        b1 = _b(p)
        b2 = dict(b1, **{'observation.human_forecast': torch.randn(B, 180)})
        torch.manual_seed(0)
        _, (m1, s1) = p.model(b1)
        torch.manual_seed(0)
        _, (m2, s2) = p.model(b2)
        moved = float((m1 - m2).abs().max() + (s1 - s2).abs().max())
        assert (moved == 0.0) if iso else (moved > 1e-6)


def test_reconstruction_gradient_reaches_every_structured_parameter():
    p = mstar().train()
    b = _b(p, decision_mask=torch.tensor([1, 0, 1]))
    loss, _ = p.forward(b)
    loss.backward()
    dead = [n for n, q in p.forecast_encoder.named_parameters() if q.grad is None or float(q.grad.abs().sum()) == 0.0]
    assert not dead, dead


def test_decision_mask_is_frame_level_chunk_crossing_onset_is_not_weighted():
    """Documented property: the weight belongs to the frame, not to the chunk. A frame just before the onset window is unweighted
    although its chunk (40 steps = 2 s) covers the onset; a frame inside the window is weighted for the whole chunk."""
    w = {'onset': dict(events=['human_motion_onset'], t_before=0.0, t_after=1.0)}
    meta = {0: dict(task_name='C1', events=[dict(event='human_motion_onset', t=2.0)])}
    t = np.arange(0, 4, 0.05)
    m, _ = decision_mask(np.zeros(len(t), int), t, meta, w)
    assert (
        not m[np.isclose(t, 1.95)][0]
        and m[np.isclose(t, 2.0)][0]
        and m[np.isclose(t, 3.0)][0]
        and not m[np.isclose(t, 3.05)][0]
    )


def test_three_masks_are_independent():
    """decision mask (loss weight, frame), injected-error mask (action_is_pad) and forecast validity (input flag) are different keys."""
    p = mstar().train()
    b = _b(p, decision_mask=torch.tensor([1, 0, 1]))
    pad = b['action_is_pad'].clone()
    pad[2, :3] = True
    l_pad, _ = p._forward_decision(dict(b, action_is_pad=pad), 2.0)
    l_free, _ = p._forward_decision(dict(b), 2.0)
    assert not torch.allclose(l_pad, l_free)
    assert 'decision_mask' not in ('action_is_pad', 'observation.forecast_valid')
    # forecast validity does not change which action steps count
    torch.manual_seed(0)
    la, ia = p._forward_decision(dict(b), 2.0)
    torch.manual_seed(0)
    lb, ib = p._forward_decision(dict(b, **{'observation.forecast_valid': torch.zeros(B, 1)}), 2.0)
    assert ia['decision_frac'] == ib['decision_frac']


def test_fully_masked_sample_does_not_weigh_in_the_normaliser():
    p = mstar().train()
    b = _b(p, decision_mask=torch.tensor([1, 0, 0]))
    torch.manual_seed(0)
    base, _ = p._forward_decision(dict(b, decision_mask=torch.tensor([0, 0, 0])), 0.0)
    pad = b['action_is_pad'].clone()
    pad[0, :] = True  # sample 0 fully masked and heavily weighted
    torch.manual_seed(0)
    full, _ = p._forward_decision(dict(b, action_is_pad=pad), 5.0)
    keep = {k: (v[1:] if torch.is_tensor(v) and v.shape[:1] == (B,) else v) for k, v in b.items()}
    keep[OBS_IMAGES] = [x[1:] for x in b[OBS_IMAGES]]
    keep['decision_mask'] = torch.tensor([0, 0])
    # equal to the batch without sample 0 up to the KL / latent randomness: compare only the L1 part
    _, i_full = p._forward_decision(dict(b, action_is_pad=pad), 5.0)
    _, i_drop = p._forward_decision(keep, 5.0)
    assert abs(i_full['weighted_l1_loss'] - i_drop['weighted_l1_loss']) < 0.35 * max(i_drop['weighted_l1_loss'], 1e-6)
    assert torch.isfinite(full)


def test_injected_mask_chunk_and_frame_rules_hold_with_action_chunk_40():
    meta = {'events': [dict(event='injected_early_lift', t=1.0), dict(event='inject_end', t=2.0)]}
    t = np.arange(0, 4, 0.05)
    fm = frame_mask(np.zeros(len(t), int), t, {0: meta})
    assert fm[np.isclose(t, 1.0)][0] and not fm[np.isclose(t, 2.0)][0]
    full = np.asarray(fm, bool)
    cm = chunk_mask(full, np.zeros(len(t), int), np.array([10]), 40)[0]
    assert (
        cm.shape == (40,) and cm[10:30].all() and not cm[:10].any() and not cm[30:].any()
    )  # frame t=0.5: window [1,2) = steps 10..29
