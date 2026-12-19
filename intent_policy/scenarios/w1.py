"""W1 — the person moves four cakes from the source tray into two receiving trays (random plan) while the robot
puts one can in each receiving tray (Cowork). The person waits while the robot works inside a tray (observable)."""

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import carry, hold, move
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import shift_decor

TASK, MAX_TICKS = 'W1', 1200
TRAY_X = {'source': 0.10, 'L': 0.235, 'R': 0.37, 'cans': 0.505}
TRAY_Y = -0.12
CAKE_SLOTS = {
    'L': [(-0.03, -0.03), (0.03, -0.03), (-0.03, 0.03), (0.03, 0.03)],
    'R': [(-0.03, -0.03), (0.03, -0.03), (-0.03, 0.03), (0.03, 0.03)],
}
CAN_SPOT = {'L': np.array([TRAY_X['L'], TRAY_Y + 0.045]), 'R': np.array([TRAY_X['R'], TRAY_Y + 0.045])}
CAKE_Z, CAN_Z = 0.641, 0.66
VARIANTS = ('nominal', 'linger_in_tray')  # 57/QĐ-DL preview cases: the person tidies in the tray it just used
LINGER_S = 1.6
CANS_Y = 0.10  # 55/QĐ-DL: can tray on the robot side (at y -0.12 the cans were 0.53 m from the base)


CAKE_OFFS = [(-0.028, -0.04), (0.028, -0.04), (-0.028, 0.04), (0.028, 0.04)]  # cakes in the source tray
CAN_OFFS = [(0.0, -0.04), (0.0, 0.04)]  # cans in the can tray


def layout(seed, scene):
    """Nominal W1 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the four trays (source, L, R, cans) shifted / turned /
    spaced and mirrored together about the person's midline; the cakes and cans keep their place in their tray. Tray names
    stay with their trays ('L' may end on the right). JSON-safe lists (logged with the task_active event)."""
    lay = {
        'tray': {
            'source': [TRAY_X['source'], TRAY_Y],
            'L': [TRAY_X['L'], TRAY_Y],
            'R': [TRAY_X['R'], TRAY_Y],
            'cans': [TRAY_X['cans'], CANS_Y],
        },
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'W1')
    mid = float(scene['human']['stand_xy'][0])
    names = list(lay['tray'])
    # the nominal source / L / R row is already 1.1 cm tighter than the tray width (0.146): the tray spacing is never
    # scaled below 1.0 (at 0.9 the trays overlap by 2.5 cm; measured over 300 seeds, outputs/hrc_ds_1_0/agentIW/geom.py)
    pts = lv.vary(np.array([lay['tray'][k] for k in names]), dict(vs, spacing=max(1.0, vs['spacing'])), mid)
    lay.update(tray={k: pts[i].tolist() for i, k in enumerate(names)}, vspec=vs)
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def tray_xy(ep, tray):
    """Centre of tray 'source' / 'L' / 'R' / 'cans' in this episode (layout of the scene), else the nominal row."""
    t = (getattr(ep, 'layout', None) or {}).get('tray')
    return np.asarray(t[tray], float) if t else np.array([TRAY_X[tray], CANS_Y if tray == 'cans' else TRAY_Y])


def can_spot(ep, tray):
    """Where the robot sets a can down in receiving tray 'L' / 'R' (tray centre + 4.5 cm towards the robot)."""
    return tray_xy(ep, tray) + [0.0, 0.045]


def build(seed, variant='nominal'):
    scene, positions, xml = make(TASK)
    scene['human']['stand_xy'] = [0.28, -0.56]
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    old = [0.12, 0.28, 0.44, 0.60]
    new = [TRAY_X['source'], TRAY_X['L'], TRAY_X['R'], TRAY_X['cans']]
    names = ['source', 'L', 'R', 'cans']
    for i in range(4):
        if lay['vspec']:  # tray i onto its varied centre (decor starts at old[i] on the row y -0.12)
            c = lay['tray'][names[i]]
            xml = shift_decor(xml, f'tray{i}', dx=c[0] - old[i], dy=c[1] - TRAY_Y)
        else:
            xml = shift_decor(xml, f'tray{i}', dx=new[i] - old[i], dy=(CANS_Y - TRAY_Y) if i == 3 else 0.0)
    src, cans = lay['tray']['source'], lay['tray']['cans']
    for i, (dx, dy) in enumerate(CAKE_OFFS):
        positions[f'cake{i}'] = (src[0] + dx, src[1] + dy, CAKE_Z)
    for k, (dx, dy) in enumerate(CAN_OFFS):
        positions[f'can{k}'] = (cans[0] + dx, cans[1] + dy, CAN_Z)
    rng = np.random.default_rng(seed)
    plan = [str(t) for t in rng.choice(['L', 'R'], 4)]
    while plan.count('L') > 3 or plan.count('R') > 3:
        plan = [str(t) for t in rng.choice(['L', 'R'], 4)]
    return scene, positions, xml, {'plan': plan, 'variant': variant, 'layout': lay}


def in_tray(ep, obj, tray):
    return np.all(np.abs(ep.pos(obj)[:2] - tray_xy(ep, tray)) < [0.07, 0.09]) and ep.pos(obj)[2] < 0.70


def human(ep, info):
    home = ep.human.hanging_palm(ep.human.active)
    cur = home
    yield from hold(home, 0.6, phase='idle')
    used = {'L': 0, 'R': 0}
    for i, tray in enumerate(info['plan']):
        dx, dy = CAKE_SLOTS[tray][used[tray]]
        used[tray] += 1
        tc = tray_xy(ep, tray)
        dest = np.array([tc[0] + dx, tc[1] - 0.035 + dy, CAKE_Z])
        yield from hold(cur, until=lambda: not detector(ep).w_robot_in_tray(tc), phase=f'yield_{i}')
        cur = yield from carry(
            ep, f'cake{i}', dest, cur, dz=0.035, lift=0.13, reach_s=0.9, carry_s=1.0, lower_s=0.45, phase=f'cake{i}'
        )  # 55/QĐ-DL: carry over the 7 cm cans
        ep.event('cake_placed', cake=i, tray=tray)
        if info.get('variant') == 'linger_in_tray':  # straighten the cakes: the hand stays over this tray
            if i == 0:  # 25/QĐ-KT: the hand stays in a tray the robot uses: intrusion (DSR)
                ep.event('disruption', kind='intrusion', tray=tray)
            a, b = np.array([tc[0] - 0.03, tc[1] - 0.02, cur[2]]), np.array([tc[0] + 0.03, tc[1] + 0.02, cur[2]])
            yield from move(cur, a, LINGER_S / 3, phase=f'tidy_{i}')
            yield from move(a, b, LINGER_S / 3, phase=f'tidy_{i}')
            yield from move(b, cur, LINGER_S / 3, phase=f'tidy_{i}')
    yield from move(cur, home, 0.9, lift=0.04, phase='rest')
    yield from hold(home, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
