"""C1 — lay a cloth under each cup (Collaborator; amendment 14/11, cruise fix 16/11). Two trays far apart, a cup
on each and a folded cloth in front of each. The person stands between the trays; in a random order, once the
robot waits at its neutral point between the trays (observable), the person takes the cloth in front of a tray,
lifts it, waits for the cup to be lifted clear, spreads the cloth on the tray and withdraws to rest; the next
round starts after the cup is back on the cloth and the gripper has left."""

import xml.etree.ElementTree as ET

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import hold
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import DT, STATION, apply_station, connected_human, smooth

TASK, MAX_TICKS = 'C1', 1600
REACH_ARC_M = 0.10  # 66/QĐ-DL: reach arc height over the straight path (was .04)
CLOTH_GRIP_DY_M = -0.03  # 66/QĐ-DL: grip 3 cm towards the person from the cloth centre
TRAY_X = {'L': 0.12, 'R': 0.48}
CRUISE_Z = 0.78  # 16/11: 0.84 put the UR3e at full elbow extension (docs/reports/C1_GIAT_NGUYEN_NHAN_2026-11-16.md)
NEUTRAL = np.array([0.30, -0.10, CRUISE_Z])
TRAY_Y, CLOTH_Y, HELD_Y = (
    -0.10,
    -0.29,
    -0.27,
)  # tray / cup row, folded cloths in front, cloth held while the cup is lifted


def layout(seed, scene):
    """Nominal C1 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the two trays (cup on each) with their cloths
    shifted / turned / spaced and mirrored together about the person's midline (mirror: the 'L' tray and cloth stand on
    the right, names and success checks follow the objects); the person's spot moved. Robot reach: the trays sit at
    the UR3e's horizontal reach (base (0.30, 0.33), nominal 0.466 m, station robot_reach_m 0.47; cruise height note
    above), so a tray (and its cloth) that would end farther from the base is pulled back along the base ray to the
    nominal distance; likewise no tray farther to the person's side than nominal (0.20 m, the far-tray cloth grip is reach /
    lean limited, 68/QĐ-DL B.1). Mirror axis: x = 0.30 (see below). NEUTRAL (the robot's own waiting point, read by events.c1_robot_at_neutral) stays fixed."""
    lay = {
        'trays': {s: [x, TRAY_Y] for s, x in TRAY_X.items()},
        'cloths': {s: [x, CLOTH_Y] for s, x in TRAY_X.items()},
        'held_y': HELD_Y,
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    # mirror about the tray pair's own axis x = 0.30 (= robot base x): the trays sit at both agents' reach limit, and a
    # mirror about the person's x (0.28) would put one tray 4 cm farther out (static check 28/11: x 0.08)
    vs = lv.spec(seed)
    mid = float(np.mean(list(TRAY_X.values())))
    names = list(TRAY_X)
    pts = lv.vary(np.array([lay['trays'][s] for s in names] + [lay['cloths'][s] for s in names]), vs, mid)
    base = np.asarray(STATION['robot_base_xy'], float)
    r_max = max(float(np.linalg.norm(np.array([x, TRAY_Y]) - base)) for x in TRAY_X.values())
    stand_x = scene['human']['stand_xy'][0] + vs['stand'][0]
    lat_max = max(abs(x - scene['human']['stand_xy'][0]) for x in TRAY_X.values())  # 0.20 m: the far-tray cloth grip
    for k, s in enumerate(names):
        t, c = pts[k], pts[k + len(names)]
        dx = float(np.clip(t[0] - stand_x, -lat_max, lat_max)) - (t[0] - stand_x)
        t, c = t + [dx, 0.0], c + [dx, 0.0]  # the person's reach: no tray farther to the side than nominal
        d = float(np.linalg.norm(t - base))
        if d > r_max:  # keep the cup within the nominal reach; its cloth moves with it
            t_new = base + (t - base) * r_max / d
            c = c + (t_new - t)
            t = t_new
        lay['trays'][s], lay['cloths'][s] = t.tolist(), c.tolist()
    lay['held_y'] = HELD_Y + float(np.mean([lay['trays'][s][1] for s in names]) - TRAY_Y)
    lay['vspec'] = vs
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def build(seed):
    scene, positions, xml = make(TASK)
    scene['human']['stand_xy'] = [0.28, -0.47]
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    if not scene['human'].get('natural_posture'):  # 74/QĐ-DL: no per-task human setting with the natural person
        scene['human']['max_lean_deg'] = 45.0
    root = ET.fromstring(xml)
    for suffix in TRAY_X:
        (x, y), (cx, cy) = lay['trays'][suffix], lay['cloths'][suffix]
        old_x, old_y = positions['cup' + suffix][:2]
        for geom in root.findall('./worldbody/geom'):
            if geom.get('name', '').startswith('decor_tray' + suffix + '_'):
                gpos = np.fromstring(geom.get('pos'), sep=' ')
                gpos[0] += x - old_x
                if lay['vspec'] is not None:
                    gpos[1] += y - old_y
                geom.set('pos', ' '.join(map(str, gpos)))
        xyz = positions['cup' + suffix]
        positions['cup' + suffix] = (x, xyz[1] if lay['vspec'] is None else y, xyz[2])
        xyz = positions['cloth' + suffix]
        positions['cloth' + suffix] = (cx, cy, xyz[2])
    xml = connected_human(scene, ET.tostring(root, encoding='unicode'))
    xml = apply_station(
        scene,
        xml,
        stand_xy=list(scene['human']['stand_xy']),
        cam={'pos': [-1.45, 0.10, 1.65], 'target': [0.30, -0.30, 0.78], 'fovy': 65},
    )
    order = [str(o) for o in np.random.default_rng(seed).permutation(['L', 'R'])]
    return scene, positions, xml, {'order': order, 'layout': lay}


def human(ep, info):
    det = detector(ep)
    lay = info.get('layout') or {}
    vs = lay.get('vspec')
    placer = lv.Placer(vs) if vs else None
    # 75/QĐ-DL: hold(until=...) = the former wait loops (same frames) + the v2 reaction delay / start rest when on
    for r, side in enumerate(info['order']):
        cup, cloth = 'cup' + side, 'cloth' + side
        target = ep.initial[cup]
        home = ep.human.hanging_palm(ep.human.active)
        ep.event('human_wait_neutral', round=r)
        if vs and vs['early']:  # 75/QĐ-DL: an early person does not wait for the robot (start rest kept)
            yield from hold(home, DT, shape='grasp', shape_from='relaxed', progress=0.0, phase='wait_neutral')
        else:
            yield from hold(
                home,
                until=det.c1_robot_at_neutral,
                shape='grasp',
                shape_from='relaxed',
                progress=0.0,
                phase='wait_neutral',
            )
        # commanded palm positions throughout, as in the reviewed version: the reach-limited real palm differs at
        # the far tray and must not enter the spread offset (16/11 port fix)
        start = home.copy()
        # 66/QĐ-DL: take the cloth by its edge near the person; gripping the centre put the fingers over the cup
        # tray rim (y -0.16): wrist-rim overlap in 75/71 non-A v0.4 episodes
        grip = ep.pos(cloth) + [0, CLOTH_GRIP_DY_M, 0.055]
        # 57/QĐ-DL: reach over the cloth, then lower onto it (as `carry`). The straight path from the hanging hand
        # came up from below the table edge, swept the wrist along the table into the cloth (16 mm, 60 N) and
        # stood it on edge before the grasp, so it was carried upright through the hand.
        over_cloth = grip + [0, 0, 0.06]
        n = int(round(0.8 / DT))
        for i in range(1, n + 1):
            u = smooth(i / n)
            # 66/QĐ-DL: higher arc (was 4 cm) so the reach passes over the cups (seed 300152: hand into cupL 15 mm / 936 N)
            yield {
                'palm': start + (over_cloth - start) * u + [0, 0, REACH_ARC_M * np.sin(np.pi * i / n)],
                'shape': 'grasp',
                'shape_from': 'relaxed',
                'progress': 0.0,
                'phase': 'reach_cloth',
            }
        n = int(round(0.3 / DT))
        for i in range(1, n + 1):
            yield {
                'palm': over_cloth + (grip - over_cloth) * smooth(i / n),
                'shape': 'grasp',
                'shape_from': 'relaxed',
                'progress': 0.0,
                'phase': 'reach_cloth',
            }
        n = int(round(0.35 / DT))
        for i in range(1, n + 1):
            yield {
                'palm': grip,
                'shape': 'grasp',
                'shape_from': 'relaxed',
                'progress': smooth(i / n),
                'phase': 'grasp_cloth',
            }
        # 68/QĐ-DL B.1: the far-tray grip is reach / lean limited (seed 300400: 13 cm off) -> wait for the hand
        yield from ep.settle_hand(
            {'palm': grip, 'shape': 'grasp', 'shape_from': 'relaxed', 'progress': 1.0, 'phase': 'grasp_cloth'}
        )
        ep.human_grasp(cloth)
        held = np.array([target[0], lay.get('held_y', HELD_Y), 0.77])
        n = int(round(0.7 / DT))
        for i in range(1, n + 1):
            yield {
                'palm': grip + (held - grip) * smooth(i / n),
                'shape': 'grasp',
                'progress': 1.0,
                'phase': 'lift_cloth',
            }
        yield from hold(
            held, until=lambda: det.c1_cup_lifted_clear(cup), shape='grasp', progress=1.0, phase='wait_cup_clear'
        )
        hand_offset = ep.pos(cloth)[:2] - held[:2]
        spread = np.array([target[0] - hand_offset[0], target[1] - hand_offset[1], 0.680])
        if placer is not None:  # 75/QĐ-DL: the person never lays the cloth exactly on the same spot
            spread[:2] += placer.offset()[0]
        # 55/QĐ-DL: lay the cloth, do not throw it: lower it in front of the tray, glide it in just above the rim,
        # set it down, release, lift the hand, then withdraw
        # 66/QĐ-DL: glide 1 cm higher (was 2 cm above the set-down point): the wrist dipped 4.6 mm into the tray rim
        front = spread + np.array([0.0, -0.08, 0.03])
        over = spread + np.array([0.0, 0.0, 0.03])
        for a, b, dur in ((held, front, 0.9), (front, over, 0.9)):
            n = int(round(dur / DT))
            for i in range(1, n + 1):
                yield {'palm': a + (b - a) * smooth(i / n), 'shape': 'grasp', 'progress': 1.0, 'phase': 'spread_cloth'}
        # set down until the cloth touches the tray (observed cloth height; resting centre z 0.627)
        spread = over - np.array([0.0, 0.0, max(0.0, ep.pos(cloth)[2] - 0.629)])
        n = int(round(0.5 / DT))
        for i in range(1, n + 1):
            yield {
                'palm': over + (spread - over) * smooth(i / n),
                'shape': 'grasp',
                'progress': 1.0,
                'phase': 'spread_cloth',
            }
        for _ in range(4):
            yield {'palm': spread, 'shape': 'grasp', 'progress': 1.0, 'phase': 'spread_cloth'}
        ep.human_release(cloth)
        up = spread + np.array([0.0, 0.0, 0.06])
        n = int(round(0.4 / DT))
        for i in range(1, n + 1):
            yield {
                'palm': spread + (up - spread) * smooth(i / n),
                'shape': 'grasp',
                'shape_from': 'relaxed',
                'progress': 1 - smooth(i / n),
                'phase': 'withdraw',
            }
        n = int(round(1.0 / DT))
        for i in range(1, n + 1):
            yield {'palm': up + (home - up) * smooth(i / n), 'shape': 'relaxed', 'phase': 'withdraw'}
        yield from hold(home, until=lambda: det.c1_cup_returned(cup, target), shape='relaxed', phase='wait_cup_return')
    while True:
        yield {'palm': ep.human.hanging_palm(ep.human.active), 'shape': 'relaxed', 'phase': 'done'}


def human_done(ep):
    return ep.human_phase == 'done'
