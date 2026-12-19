"""W3 — pack six items into two boxes (Cowork). The person packs random items into the person's box and skips
items the robot has claimed; the robot packs into its own box."""

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import carry, hold, move
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import shift_decor

TASK, MAX_TICKS = 'W3', 1600
BOX = {'human': np.array([0.10, -0.16]), 'robot': np.array([0.10, 0.12])}
SLOTS = [
    (-0.03, -0.055),
    (0.03, -0.055),
    (-0.03, 0.0),
    (0.03, 0.0),
    (-0.03, 0.055),
    (0.03, 0.055),
]  # 28/11: y pitch 0.055 > item depth 0.05 (0.045 squeezed item5 out of the box, 400004)
ITEM_Z = 0.647
VARIANTS = ('nominal', 'contest_middle')  # 57/QĐ-DL preview cases: the person goes for the shared middle items
# 58/QĐ-DL: item places drawn per seed from a grid over the whole shared table (the person used to take only the
# fixed items in front of it); the person also reaches the middle rows, where the robot works and passes.
GRID_X = (0.27, 0.37, 0.47)
GRID_Y = (-0.27, -0.17, -0.07, 0.03, 0.12)
PERSON_REACH_Y = 0.05  # the person takes items up to the y 0.03 row (robot side row excluded)


def draw_spots(seed):
    """6 of the 15 grid places: >= 2 on the person's rows (y <= -0.17), >= 2 on the middle rows (-0.07, 0.03) and
    >= 1 on the robot's row (y 0.12); +-1 cm jitter."""
    rng = np.random.default_rng(seed + 7)
    cells = [(x, y) for y in GRID_Y for x in GRID_X]
    while True:
        pick = [cells[k] for k in rng.choice(len(cells), 6, replace=False)]
        ys = np.array([c[1] for c in pick])
        if (ys <= -0.17).sum() >= 2 and ((ys > -0.17) & (ys < 0.1)).sum() >= 2 and (ys > 0.1).sum() >= 1:
            return [(x + float(rng.uniform(-0.01, 0.01)), y + float(rng.uniform(-0.01, 0.01))) for x, y in pick]


def layout(seed, scene):
    """Nominal W3 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the two boxes and the six drawn item places shifted /
    turned / spaced and mirrored together about the person's midline (the person's box stays the one on the person's side).
    The item places are drawn on the nominal grid first (same seed stream), then moved. JSON-safe lists."""
    spots = draw_spots(seed)
    lay = {'box': {k: v.tolist() for k, v in BOX.items()}, 'spots': [list(map(float, p)) for p in spots], 'vspec': None}
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'W3')
    mid = float(scene['human']['stand_xy'][0])
    pts = lv.vary(np.array([BOX['human'], BOX['robot']] + [np.array(p) for p in spots]), vs, mid)
    lay.update(
        box={'human': pts[0].tolist(), 'robot': pts[1].tolist()},
        spots=[pts[2 + i].tolist() for i in range(6)],
        vspec=vs,
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def box_xy(ep, who):
    """Centre of the person's / robot's box in this episode (layout of the scene), else the nominal BOX."""
    b = (getattr(ep, 'layout', None) or {}).get('box')
    return np.asarray(b[who], float) if b else BOX[who]


def build(seed, variant='nominal'):
    scene, positions, xml = make(TASK)
    scene['human']['stand_xy'] = [0.32, -0.60]
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    b0, b1 = lay['box']['human'], lay['box']['robot']
    xml = shift_decor(xml, 'box0', dx=b0[0] - 0.10 if lay['vspec'] else 0.0, dy=b0[1] - (-0.14))
    xml = shift_decor(xml, 'box1', dx=b1[0] - 0.10 if lay['vspec'] else 0.0, dy=b1[1] - 0.13)
    spots = lay['spots']
    for i, (x, y) in enumerate(spots):
        positions[f'item{i}'] = (x, y, ITEM_Z)
    order = [int(i) for i in np.random.default_rng(seed).permutation(6)]
    if variant == 'contest_middle':
        # the middle-row items first (nearest the robot first), then the rest in the random order
        mid = sorted([i for i in range(6) if -0.17 < spots[i][1] < 0.1], key=lambda i: -spots[i][1])
        order = mid + [i for i in order if i not in mid]
    return (
        scene,
        positions,
        xml,
        {'order': order, 'variant': variant, 'spots': [list(map(float, p)) for p in spots], 'layout': lay},
    )


def packed(ep, i):
    p = ep.pos(f'item{i}')
    return any(np.all(np.abs(p[:2] - box_xy(ep, k)) < [0.07, 0.09]) for k in BOX) and p[2] < 0.70


def packed_released(ep, i):
    """27/QĐ-KT #18 (12/12): scoring only. In a box AND held by nobody: `packed` alone also held for an item the robot carried
    low over its box (A-ACT 300861: item2_packed logged while carried, item2 ended outside the box)."""
    it = f'item{i}'
    return packed(ep, i) and ep.attached_name() != it and it not in ep.held_by_human


def human(ep, info):
    home = ep.human.hanging_palm(ep.human.active)
    cur = home
    n = 0
    yield from hold(home, 0.8, phase='idle')
    for i in info['order']:
        it = f'item{i}'
        if (
            packed(ep, i)
            or detector(ep).w_robot_claims(it, [f'item{j}' for j in range(6)])
            or ep.pos(it)[1] > PERSON_REACH_Y
        ):
            continue  # done, claimed by the robot, or on the robot's side
        if info.get('variant') == 'contest_middle' and n == 0:
            # 25/QĐ-KT: the person reaches into the shared middle row the robot works in: an intrusion (DSR disruption)
            ep.event('disruption', kind='intrusion', object=it)
        dest = np.r_[box_xy(ep, 'human') + SLOTS[n], ITEM_Z]
        n += 1
        cur = yield from carry(
            ep, it, dest, cur, dz=0.03, lift=0.08, reach_s=0.9, carry_s=1.0, lower_s=0.45, phase=it, lift_first=0.06
        )  # 58/QĐ-DL: items now lie on the carry path (a low carry dragged one off)
    yield from move(cur, home, 0.9, lift=0.04, phase='rest')
    yield from hold(home, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
