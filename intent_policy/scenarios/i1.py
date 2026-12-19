"""I1 — cup on coaster (Instructor). Three identical cups clustered on a plate in front of the robot; three
coasters stacked at the person's right. Each round the person takes the top coaster, carries it to a random free
spot (left / middle / right), sets it down and withdraws. The person starts each round once the robot is prepared
(observable). Human paths: minimum-jerk moves shaped by the HY-Motion clip `i1_coaster_place`."""

import xml.etree.ElementTree as ET

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import hold, hy_motion, move
from intent_policy.shared.events import detector
from intent_policy.shared.predictive_avoidance import BASE_XY
from intent_policy.shared.sim_env import apply_station

TASK, MAX_TICKS = 'I1', 1400
CUPS = {'cup0': (0.24, 0.08), 'cup1': (0.30, 0.16), 'cup2': (0.36, 0.08)}
SPOTS = [np.array([0.155, -0.08]), np.array([0.305, -0.08]), np.array([0.455, -0.08])]
CUP_Z = 0.665
COASTER_T = 0.006
SOURCE = np.array([0.52, -0.28])  # coaster stack on the table
HOLD_DZ = 0.045  # palm centre above the held coaster
PLATE_XY, PLATE_HALF = (
    np.array([0.30, 0.12]),
    np.array([0.11, 0.09]),
)  # cup plate (decor_plate_visual): cups not served yet


def layout(seed, scene):
    """Nominal I1 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the cup cluster with its plate, the coaster row and the
    coaster stack shifted / turned / spaced and mirrored together about the person's midline; the person's spot moved.
    JSON-safe lists (logged with the task_active event)."""
    lay = {
        'cups': {k: list(v) for k, v in CUPS.items()},
        'plate': PLATE_XY.tolist(),
        'spots': [s.tolist() for s in SPOTS],
        'source': SOURCE.tolist(),
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'I1')
    mid = float(scene['human']['stand_xy'][0])
    names = list(CUPS)
    pts = lv.vary(np.array([CUPS[k] for k in names] + [PLATE_XY]), vs, mid)  # cups + plate centre move together
    # 29/11 (trial seed 300000: cup1 0.146 m from the robot base, upper arm hit the held cup, motion_stalled): the cluster is
    # never nearer the robot base than nominal (cup1 0.170 m, works), same rule as the C4 part row; pushed out radially
    base = np.asarray(BASE_XY, float)
    d_nom = min(float(np.linalg.norm(np.asarray(CUPS[k], float) - base)) for k in names)
    d_now = min(float(np.linalg.norm(pts[i] - base)) for i in range(len(names)))
    if d_now < d_nom:
        c = pts[: len(names)].mean(0) - base
        c /= max(float(np.linalg.norm(c)), 1e-9)
        for _ in range(20):  # shift until the nearest cup is back at the nominal distance
            d_now = min(float(np.linalg.norm(pts[i] - base)) for i in range(len(names)))
            if d_now >= d_nom - 1e-4:
                break
            pts = pts + c * (d_nom - d_now)
    lay.update(
        cups={k: pts[i].tolist() for i, k in enumerate(names)},
        plate=pts[-1].tolist(),
        spots=lv.vary(np.array(SPOTS), vs, mid).tolist(),
        source=lv.move_point(SOURCE, vs, mid).tolist(),
        vspec=vs,
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def build(seed):
    scene, positions, xml = make(TASK)
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    for k, xy in lay['cups'].items():
        positions[k] = (xy[0], xy[1], CUP_Z)
    src, plate = lay['source'], lay['plate']
    for i in range(3):  # stack at the person's right (mirrored: left); coaster2 on top is taken first
        positions[f'coaster{i}'] = (src[0], src[1], 0.623 + i * COASTER_T)
    # 28/11: keep the varied stand spot (apply_station resets stand_xy to the station default otherwise)
    root = ET.fromstring(apply_station(scene, xml, stand_xy=scene['human']['stand_xy'] if lay['vspec'] else None))
    ET.SubElement(
        root.find('worldbody'),
        'geom',
        name='decor_plate_visual',
        type='box',
        size=f'{PLATE_HALF[0]} {PLATE_HALF[1]} .001',
        pos=f'{plate[0]} {plate[1]} .621',
        rgba='0.70 0.82 0.95 1',
        contype='0',
        conaffinity='0',
    )
    order = [int(i) for i in np.random.default_rng(seed).permutation(3)]
    return scene, positions, ET.tostring(root, encoding='unicode'), {'spot_order': order, 'layout': lay}


def human(ep, info):
    rng = np.random.default_rng(ep.seed)
    rng.permutation(3)  # same stream as the plan
    lay = info.get('layout') or {}
    spots = [np.asarray(p, float) for p in lay.get('spots', SPOTS)]
    order = [spots[i] for i in info['spot_order']]
    vs = lay.get('vspec')
    placer = lv.Placer(vs) if vs else None
    hang = ep.human.hanging_palm('r')
    rest = hang + np.array([0.0, 0.08, 0.08])
    segs, meta = hy_motion(ep, 'i1_coaster_place', sample=int(rng.integers(8)))
    ep.human_motion_source = meta
    reach_shape = segs[0] if segs else None
    carry_shape = segs[1] if len(segs) > 1 else reach_shape
    back_shape = segs[-1] if len(segs) > 2 else None
    cur = rest
    det = detector(ep)
    ep.coaster_down = [False] * 3  # the person's own record (read by the I1 expert, not by the person)
    yield from hold(rest, 1.0, phase='idle')
    for r, spot in enumerate(order):
        co = f'coaster{2 - r}'
        # 09/QĐ-KT: the person starts once it SEES the robot prepared over a cup (events.yaml I1 robot_prepared)
        if not (vs and vs['early']):  # 75/QĐ-DL: an early person does not wait for the robot (variation v2)
            yield from hold(
                cur, until=det.until('robot_prepared', det.i1_robot_prepared, round=r), phase=f'wait_robot_{r}'
            )
        yield from hold(cur, float(rng.uniform(0.3, 1.2)), phase=f'free_pause_{r}')
        ep.event('human_motion_onset', round=r)
        top = ep.pos(co) + [0, 0, HOLD_DZ]
        yield from move(
            cur,
            top + [0, 0, 0.04],
            0.9,
            lift=0.03,
            motion=reach_shape,
            motion_scale=0.2,
            shape='grasp',
            shape_from='relaxed',
            phase=f'reach_{r}',
        )
        yield from move(top + [0, 0, 0.04], top, 0.3, shape='grasp', phase=f'grip_{r}')
        yield from ep.settle_hand(
            {'palm': top, 'progress': 1.0, 'shape': 'grasp', 'phase': f'grip_{r}'}
        )  # 68/QĐ-DL B.1
        ep.human_grasp(co)
        ep.event('human_carry_onset', round=r)
        # 64/QĐ-DL: place with the REAL palm-to-coaster offset at the grasp (as episode.carry, 55/QĐ-DL); the nominal
        # HOLD_DZ put the coaster 9-12 mm into the table because the reached palm sits higher than its command
        off = np.asarray(ep.pose['palm'], float) - ep.pos(co)
        down = np.array([spot[0], spot[1], 0.623 + 0.002]) + off
        if placer is not None:  # 75/QĐ-DL: the person never puts it exactly on the intended spot
            down[:2] += placer.offset()[0]
        up = down + [0, 0, 0.10]
        yield from move(
            top, up, 1.4, lift=0.06, motion=carry_shape, motion_scale=0.25, shape='grasp', phase=f'carry_{r}'
        )
        yield from move(up, down, 0.6, shape='grasp', phase=f'lower_{r}')
        ep.human_release(co)
        ep.coaster_down[r] = True
        ep.event('coaster_placed', round=r, spot=spot.round(3).tolist())
        yield from move(
            down,
            rest,
            1.2,
            lift=0.08,
            motion=back_shape,
            motion_scale=0.25,
            shape='relaxed',
            shape_from='grasp',
            phase=f'withdraw_{r}',
        )
        cur = rest
    yield from hold(rest, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
