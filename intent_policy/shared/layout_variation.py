"""Anti-memorisation variation v2 (TTr-DL-11, 74/75/QĐ-DL, 25/11/2026): moderate per-episode variation so a policy cannot
memorise WHERE, WITH WHICH HAND or WHEN the person acts, while each layout keeps its intent (three coasters still in a row).

Two levels:
  * layout (once per episode): the whole cluster of points shifted, turned, its spacing scaled, and - with probability
    `mirror_p` - mirrored left <-> right about the person's midline (the robot base sits on that midline, x = 0.30);
  * placement (each time the person puts something down): a small clipped normal offset, the person never hits the exact
    same spot twice.
Timing: rest before the first action (>= 2 s, user 25/11), a reaction delay after each wait for the robot (`episode.hold`),
early starts.
Hand: the switch threshold around the person's midline (`episode.Episode.apply_human`).

Own seed stream ([seed, 74, 2]): the scenario / N1 / N5 streams are unchanged. Off (`enabled: false`) = hrc-ds-0.5.
"""
from pathlib import Path

import numpy as np
import yaml

CFG = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/hrc/collection.yaml').read_text()).get('variation_v2', {})


def enabled(cfg=None):
    return bool((cfg or CFG).get('enabled', False))


def spec(seed, cfg=None):
    """Episode-level draw (JSON-safe dict, logged in the episode sidecar)."""
    c = cfg or CFG
    L, S, H, T = c['layout'], c['stand'], c['hand'], c['timing']
    rng = np.random.default_rng([int(seed), 74, 2])
    return dict(version='v2-2026-11-25',
                shift=[float(v) for v in rng.uniform(-L['shift_m'], L['shift_m'], 2)],
                rot_deg=float(rng.uniform(-L['rot_deg'], L['rot_deg'])),
                spacing=float(rng.uniform(*L['spacing'])),
                mirror=bool(rng.uniform() < L['mirror_p']),
                stand=[float(rng.uniform(-S['x_m'], S['x_m'])), float(rng.uniform(-S['y_m'], S['y_m']))],
                hand_threshold_m=float(rng.uniform(-H['threshold_m'], H['threshold_m'])),
                early=bool(rng.uniform() < T['early_p']),
                start_rest_s=float(rng.uniform(*T['start_rest_s'])),     # user 25/11: >= 2 s rest, then varied
                place_seed=int(rng.integers(2 ** 31)), reaction_seed=int(rng.integers(2 ** 31)))


def for_task(sp, task, cfg=None):
    """QD-DL-87 (30/11, user: in W tasks the layout does not matter, what matters is which object the person takes and when):
    per-task switch-off of the layout level (shift, turn, spacing, mirror, standing spot); timing, hand threshold and the
    placement jitter stay."""
    pt = ((cfg or CFG).get('per_task') or {}).get(task) or {}
    out = dict(sp)
    if not pt.get('layout', True):
        out.update(shift=[0., 0.], rot_deg=0., spacing=1., mirror=False, stand=[0., 0.], layout_off=True)
    if not pt.get('hand_switch', True):      # 30/11: one hand (the right one): the left arm crossed the robot's side in W1/W2
        out.update(hand_threshold_m=-10., hand_switch_off=True)
    # 52/QĐ-HL (05/12/2026, user: fewer variables in the hardest tasks): timing level off = no early start, the mid start rest,
    # a fixed mid reaction delay; placement level off = no placement jitter
    if not pt.get('timing', True):
        T = (cfg or CFG)['timing']
        out.update(early=False, start_rest_s=float(np.mean(T['start_rest_s'])), reaction_fixed_s=float(np.mean(T['reaction_s'])),
                   timing_off=True)
    if not pt.get('place', True):
        out.update(place_off=True)
    return out


def mirror_x(xy, midline_x):
    p = np.array(xy, float)
    p[..., 0] = 2. * midline_x - p[..., 0]
    return p


def vary(points, sp, midline_x, centre=None, mirror=True, turn=True):
    """Layout level for a cluster of 2-D points (N, 2): mirror (about x = midline_x), then turn and scale about the cluster
    centre, then shift. `mirror=False` / `turn=False` for clusters that must keep their side / axis."""
    P = np.asarray(points, float).reshape(-1, 2).copy()
    c = P.mean(0) if centre is None else np.asarray(centre, float).copy()
    if mirror and sp['mirror']:
        P = mirror_x(P, midline_x); c = mirror_x(c, midline_x)
    a = np.radians(sp['rot_deg']) if turn else 0.
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return c + (P - c) @ R.T * sp['spacing'] + np.asarray(sp['shift'])


def move_point(p, sp, midline_x, mirror=True):
    """Layout level for a single point (shift + mirror only)."""
    q = np.asarray(p, float).copy()
    if mirror and sp['mirror']:
        q[0] = 2. * midline_x - q[0]
    q[:2] = q[:2] + np.asarray(sp['shift'])
    return q


class Placer:
    """Placement level: each call -> (dx, dy) offset (m) and a yaw (deg) for one placement by the person."""

    def __init__(self, sp, cfg=None):
        self.rng = np.random.default_rng(sp['place_seed']); self.c = (cfg or CFG)['place']
        self.off = bool(sp.get('place_off'))

    def offset(self):
        if self.off:                                 # 52/QĐ-HL: placement level off
            return np.zeros(2), 0.
        d = np.clip(self.rng.normal(0., self.c['sigma_m'], 2), -self.c['clip_m'], self.c['clip_m'])
        return d, float(self.rng.uniform(-self.c['yaw_deg'], self.c['yaw_deg']))


def reaction_sampler(sp, cfg=None):
    """Seconds the person keeps holding after a wait for the robot has been satisfied."""
    if sp.get('reaction_fixed_s') is not None:       # 52/QĐ-HL: timing level off
        return lambda: float(sp['reaction_fixed_s'])
    rng = np.random.default_rng(sp['reaction_seed']); lo, hi = (cfg or CFG)['timing']['reaction_s']
    return lambda: float(rng.uniform(lo, hi))
