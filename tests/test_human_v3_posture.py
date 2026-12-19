"""73/QĐ-DL (25/11/2026): HumanV3 natural posture (flag `natural_posture`, off = the collected data of 72/QĐ-DL).

The V2 -> V3 port silently dropped `hang_rest_upright` (47/QĐ-DL) and the person leaned ~20 deg at every rest in all 10
tasks. These tests pin the fix and make a silently ignored human config key visible."""

import re
from pathlib import Path

import numpy as np
import pytest

from intent_policy.sim import human_v3 as hv
from intent_policy.sim.human_body_v2 import SIDE

ROOT = Path(__file__).resolve().parents[1]
# keys of the scene 'human' block HumanV3 does not read on purpose (V2 / proxy / asset-build settings). A NEW key that
# HumanV3 ignores must be added here with its reason, or read by HumanV3.
V3_IGNORED = {
    # read by the scene builder (sim/scene_builder_v2.py, shared/sim_env.py), not by the posing
    'face_markers',
    'hand_rest',
    'proxy_radius',
    'palm_support',
    'hand_mesh_mode',
    'model_version',
    'continuous_skin',
    # V2 only, with a V3 replacement
    'hang_rest_upright',  # 47/QĐ-DL -> natural_posture (73/QĐ-DL)
    'self_clearance_m',
    'idle_clearance_m',  # V3: SWIVEL_CLEAR_M 3 mm + WORLD_CLEAR_M (61/QĐ-DL); the configured 1 cm is NOT applied
    # V2 only, no V3 counterpart yet (open, report 25/11): the head does not tilt down to the table in V3
    'head_pitch_deg',
}


def _cfg(task='I1', **over):
    from tools.preview import scenario

    sc = scenario(task)
    b = sc.build(300820, 'nominal') if hasattr(sc, 'VARIANTS') else sc.build(300820)
    return {**b[0]['human'], 'floor_z': b[0]['floor_z'], **over}


@pytest.mark.parametrize('task', ['I1', 'C1', 'C3'])
def test_natural_rest_needs_no_lean(task):
    h = hv.HumanV3(_cfg(task, natural_posture=True))
    for s in 'lr':
        th, _ = h.lean_needed(h.base, h.hanging_palm(s), s)
        assert th == 0.0, f'{task} {s}: rest palm asks for {np.degrees(th):.1f} deg lean'


def test_default_rest_unchanged():
    """Flag off: the hanging palm is the straight-arm palm of the collected data (it asks for ~20 deg lean)."""
    h = hv.HumanV3(_cfg())
    assert not h.natural
    for s in 'lr':
        assert np.allclose(h.hanging_palm(s), h.palm_of(h.base, s))
    assert np.degrees(h.lean_needed(h.base, h.hanging_palm('r'), 'r')[0]) > 15.0


def test_yaw_keeps_target_near_chest_midline():
    h = hv.HumanV3(_cfg(natural_posture=True))
    k = h.base
    s = 'r'
    lat0 = h.R_yaw @ np.array([0.0, 1.0, 0.0])
    target = k[3] + h.forward * 0.40 - SIDE[s] * lat0 * 0.20 + np.array([0.0, 0.0, -0.10])  # 20 cm past the midline
    psi = h._yaw_needed(k, target, s)
    assert 0 < abs(psi) <= h.max_yaw + 1e-9
    lat = SIDE[s] * np.dot(target - k[3], hv.rotation([0.0, 0.0, 1.0], psi) @ lat0)
    assert lat >= -h.cross_allow - 1e-6 or abs(abs(psi) - h.max_yaw) < 1e-9
    assert h._yaw_needed(k, h.hanging_palm(s), s) == 0.0


def test_no_silently_ignored_human_keys():
    src = (ROOT / 'intent_policy/sim/human_v3.py').read_text()
    read = set(re.findall(r"cfg\.get\('([a-z_]+)'", src)) | set(re.findall(r"cfg\['([a-z_]+)'\]", src))
    given = set(_cfg().keys())
    unknown = given - read - V3_IGNORED - {'floor_z'}
    assert not unknown, f'scene human keys HumanV3 neither reads nor lists as ignored: {sorted(unknown)}'


def test_hip_share_follows_esola():
    """74/QĐ-DL: lumbar:hip 1.9 / 0.9 / 0.4 over 0-30 / 30-60 / 60-90 deg (Esola et al. 1996)."""
    f = hv.HumanV3._hip_deg
    assert abs(f(30.0) - 30.0 / 2.9) < 1e-9
    assert abs(f(60.0) - (30.0 / 2.9 + 30.0 / 1.9)) < 1e-9
    assert f(90.0) - f(60.0) > f(60.0) - f(30.0) > f(30.0)  # the hips take a larger share as the bend grows


def test_hinge_keeps_legs_and_bone_lengths():
    h = hv.HumanV3(_cfg(natural_posture=True))
    k = h.base
    axis = np.cross([0.0, 0.0, 1.0], np.r_[h.forward[:2], 0.0])
    k2 = h._hinge(k, axis, np.radians(40.0))
    legs = [1, 2, 4, 5, 7, 8, 10, 11]
    assert np.allclose(k2[legs], k[legs])
    for a, b in ((3, 6), (6, 9), (9, 12), (12, 15), (16, 18), (17, 19), (18, 20), (19, 21)):
        assert abs(np.linalg.norm(k2[a] - k2[b]) - np.linalg.norm(k[a] - k[b])) < 1e-9
    assert np.dot(k2[15] - k[15], h.forward) > 0.2  # the head goes forward


def test_arm_segments_do_not_flip():
    """Bench 25/11: the old roll reference spun a segment up to 161 deg in one 0.05 s tick near the hanging rest."""
    h = hv.HumanV3(_cfg(natural_posture=True))
    rest = h.hanging_palm('r')
    tgt = h.base[3] + h.forward * 0.45 + np.array([0.0, 0.0, -0.10])
    prev = None
    worst = 0.0
    for u in np.linspace(0.0, 1.0, 21):
        palm = rest + (tgt - rest) * (3 * u**2 - 2 * u**3)
        pose = h.pose(palm, idle_palm=h.hanging_palm('l'))
        h._lean_prev, h._yaw_prev = pose['lean'], pose['yaw']
        h._Rarm_prev = {
            s: {key: np.array(a[key]) for key in ('R_up', 'R_fo', 'R_hand')} for s, a in pose['arms'].items()
        }
        if prev is not None:
            for j in (hv.SHOULDER['r'], hv.ELBOW['r'], hv.WRIST['r']):
                c = np.clip((np.trace(prev['R'][j].T @ pose['R'][j]) - 1) / 2, -1, 1)
                worst = max(worst, np.degrees(np.arccos(c)))
        prev = pose
    assert worst < 18.0, f'arm segment turned {worst:.1f} deg in one tick'
