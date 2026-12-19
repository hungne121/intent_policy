"""W2 — sort six colour blocks into three colour trays (Cowork). The person picks blocks in a random order and
puts each into its colour tray; a block the robot holds or is over (observable claim) is skipped."""

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import carry, hold, move
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import shift_decor

TASK, MAX_TICKS = 'W2', 1600
COLORS = ['red', 'blue', 'green']
TRAY = {c: np.array([x, -0.02]) for c, x in zip(COLORS, (0.10, 0.28, 0.46))}  # 55/QĐ-DL: trays reachable by both
BLOCK_Z = 0.649
PERSON_REACH_Y = 0.0  # the person takes blocks on its side of the trays only
TRAY_SLOTS = (-0.03, 0.03)  # 58/QĐ-DL: two places per tray (tray half 0.07, block half 0.02)


def color(i):
    return COLORS[i % 3]


SPOTS = [
    (0.14, -0.25),
    (0.42, -0.26),
    (0.22, -0.13),
    (0.38, -0.13),
    (0.16, 0.10),
    (0.42, 0.11),
]  # block places (person / shared / robot side)


def layout(seed, scene):
    """Nominal W2 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the three colour trays and the six block places shifted /
    turned / spaced and mirrored together about the person's midline; each colour keeps its tray (red tray may end on the
    right), each block its colour. JSON-safe lists (logged with the task_active event)."""
    lay = {'tray': {c: TRAY[c].tolist() for c in COLORS}, 'spots': [list(p) for p in SPOTS], 'vspec': None}
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'W2')
    mid = float(scene['human']['stand_xy'][0])
    pts = lv.vary(np.array([TRAY[c] for c in COLORS] + [np.array(p) for p in SPOTS]), vs, mid)
    lay.update(
        tray={c: pts[i].tolist() for i, c in enumerate(COLORS)}, spots=[pts[3 + i].tolist() for i in range(6)], vspec=vs
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def tray_xy(ep, c):
    """Centre of the tray of colour `c` in this episode (layout of the scene), else the nominal TRAY."""
    t = (getattr(ep, 'layout', None) or {}).get('tray')
    return np.asarray(t[c], float) if t else TRAY[c]


def build(seed):
    scene, positions, xml = make(TASK)
    scene['human']['stand_xy'] = [0.28, -0.56]
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    for i, c in enumerate(COLORS):
        t = lay['tray'][c]
        xml = shift_decor(xml, f'tray{i}', dx=t[0] - (0.10, 0.28, 0.46)[i] if lay['vspec'] else 0.0, dy=t[1] - (-0.14))
    # 55/QĐ-DL: two blocks on the person's side, two in the shared middle, two on the robot's side
    rng = np.random.default_rng(1)
    for i, (x, y) in enumerate(lay['spots']):
        positions[f'block{i}'] = (x + float(rng.uniform(-0.01, 0.01)), y + float(rng.uniform(-0.01, 0.01)), BLOCK_Z)
    order = [int(i) for i in np.random.default_rng(seed).permutation(6)]
    return scene, positions, xml, {'order': order, 'layout': lay}


def sorted_block(ep, i):
    return np.linalg.norm(ep.pos(f'block{i}')[:2] - tray_xy(ep, color(i))) < 0.07 and ep.pos(f'block{i}')[2] < 0.68


def free_slot(ep, c, prefer, moving=None):
    """58/QĐ-DL: first free place in the colour tray, in the order `prefer` (the person's side first for the person,
    the robot's side first for the robot); a second block used to be stacked on the first."""
    for dx in prefer:
        xy = tray_xy(ep, c) + [dx, 0.0]
        if all(np.linalg.norm(ep.pos(f'block{j}')[:2] - xy) > 0.025 for j in range(6) if f'block{j}' != moving):
            return xy
    return tray_xy(ep, c) + [prefer[0], 0.0]


def human(ep, info):
    home = ep.human.hanging_palm(ep.human.active)
    cur = home
    det = detector(ep)
    yield from hold(home, 0.8, phase='idle')
    for i in info['order']:
        b = f'block{i}'
        if det.w_robot_claims(b, [f'block{j}' for j in range(6)]):
            ep.event('human_skips_claimed', block=b)
            continue
        if (
            ep.pos(b)[2] > 0.70
            or np.linalg.norm(ep.pos(b)[:2] - tray_xy(ep, color(i))) < 0.07
            or ep.pos(b)[1] > PERSON_REACH_Y
        ):
            continue  # sorted already, or on the robot's side of the table
        dest = np.r_[free_slot(ep, color(i), TRAY_SLOTS, b), BLOCK_Z]
        yield from hold(cur, until=lambda: not det.w_robot_in_tray(dest), phase='yield')
        cur = yield from carry(
            ep, b, dest, cur, dz=0.03, lift=0.07, reach_s=0.9, carry_s=0.9, lower_s=0.4, phase=f'block{i}'
        )
    yield from move(cur, home, 0.9, lift=0.04, phase='rest')
    yield from hold(home, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
