"""C2 — the person hands a dusting brush to the robot, lifts the cup and the clock (random order) so the robot
can sweep the dust under each, then takes the brush back (Collaborator). Dust = grids of small marks that vanish
under the bristle footprint (visual proxy). The brush body keeps the builder name `cloth` (52/QĐ-DL)."""

import xml.etree.ElementTree as ET

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import dirt_geoms, hold, hy_motion, move
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import STATION, apply_station

TASK, MAX_TICKS = 'C2', 1400
HANDOVER = np.array(
    [0.28, -0.14, STATION['task_tuning']['C2']['handover_z_m']]
)  # cloth centre where the human offers / receives it
# 14/11: the towel lies along the upturned hand: its near edge at the palm, most of it beyond the fingertips.
# The robot pinches it ACROSS (fingers closing along world X, see TOOL_YAW) 3 cm past its centre, 6.5 cm
# beyond the human fingertips, so no robot finger comes near the hand.
# Brush: bristle block (body origin) + handle along +Y (towards the robot). The human offers it on the open
# palm with the bristles on the fingers and the handle beyond the fingertips; the robot pinches the handle.
BRISTLE_HALF = (0.02, 0.025, 0.012)  # 4 x 5 cm bristle block, 2.4 cm tall
HANDLE_HALF = (0.008, 0.05, 0.012)  # 1.6 cm wide handle (gripper probe 06/11), 10 cm long (55/QĐ-DL)
HANDLE_Y = 0.075  # handle centre relative to the bristle centre
PALM_TO_CLOTH = np.array(
    [0.0, 0.02, -0.047]
)  # 55/QĐ-DL: the hand holds the bristle block FROM ABOVE (palm 4.7 cm over its centre);
# the palm-up scoop hit the stand (26 mm) and sank the fingers into the bristles (12 mm)
RACK_XY, RACK_TOP = (0.28, -0.27), 0.70  # brush stand (16/11: 3 cm further from the shelf than the towel rack)
ROBOT_GRIP_OFF = np.array([0.0, 0.11])  # pinch the handle 11 cm from the bristle centre, clear of the holding fingers
TOOL_YAW_DEG = 0.0  # with the station's base yaw this closes the fingers along world X (probe 14/11)
CLOTH_SIZE = BRISTLE_HALF  # collider of the scene body = bristle block
DUST_HALF = 0.004  # dust marks: 4 x 4 grid per spot, 8 mm squares, 1.2 cm pitch
DUST_PITCH = 0.012
SHELF_FLOOR = 0.623
SPOTS = {'cup': [(0.13, -0.11), (0.18, -0.12), (0.22, -0.11)], 'clock': [(0.33, -0.11), (0.38, -0.12), (0.43, -0.11)]}
STANDBY = np.array([0.28, 0.14, 0.80])  # 55/QĐ-DL: 8 cm further back, the held brush stayed in the person's reach path
SHELF_XY = np.array([0.28, -0.0775])  # shelf centre (scenarios/layout.py C2 'shelf')
PREP_Y = STATION['task_tuning']['C2']['prep_y_m']  # robot-side standoff y in front of the lifted object


def layout(seed, scene, positions):
    """Nominal C2 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the shelf with the cup, the clock and their dust
    grids shifted, spaced and mirrored together about the person's midline (mirror: the cup stands on the right, the
    dust grids and every check follow the object names); the brush stand, the person's offer point (HANDOVER) and the
    robot's standby moved with the same shift / mirror; the person's spot moved. Not turned (turn=False): the shelf is
    an axis-aligned open box whose back wall sits 1.7 cm behind the cup-side dust (62/QĐ-DL) and the wipe sweeps along
    the shelf; a turn of 8 deg moves the end spots 2 cm in y. The robot gives the brush back at the nominal HANDOVER
    (its own choice; events.c2_brush_presented reads that constant)."""
    lay = {
        'objects': {o: list(positions[o][:2]) for o in ('cup', 'clock')},
        'spots': {o: [list(s) for s in v] for o, v in SPOTS.items()},
        'shelf': SHELF_XY.tolist(),
        'rack': list(RACK_XY),
        'handover': HANDOVER.tolist(),
        'standby': STANDBY.tolist(),
        'prep_y': PREP_Y,
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'C2')
    mid = float(scene['human']['stand_xy'][0])
    names = [(o, None) for o in ('cup', 'clock')] + [(o, k) for o in SPOTS for k in range(len(SPOTS[o]))]
    P = np.array([lay['objects'][o] if k is None else lay['spots'][o][k] for o, k in names])
    Q = lv.vary(P, vs, mid, centre=SHELF_XY, turn=False)  # spacing about the shelf centre
    for (o, k), q in zip(names, Q):
        if k is None:
            lay['objects'][o] = q.tolist()
        else:
            lay['spots'][o][k] = q.tolist()
    for o in lay['spots']:  # a mirrored row runs right to left: keep each row left to right, the wipe
        lay['spots'][o].sort(key=lambda s: s[0])  # sweeps 1.5 cm past spots[0] (left) and spots[-1] (right)
    shelf = lv.move_point(SHELF_XY, vs, mid)
    lay.update(
        shelf=shelf.tolist(),
        rack=lv.move_point(np.array(RACK_XY), vs, mid).tolist(),
        handover=np.r_[lv.move_point(HANDOVER[:2], vs, mid), HANDOVER[2]].tolist(),
        standby=np.r_[lv.move_point(STANDBY[:2], vs, mid), STANDBY[2]].tolist(),
        prep_y=PREP_Y + float(shelf[1] - SHELF_XY[1]),
        vspec=vs,
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def build(seed):
    scene, positions, xml = make(TASK)
    lay = layout(seed, scene, positions)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    scene['objects']['cloth']['size'] = list(CLOTH_SIZE)
    rack = lay['rack']
    positions['cloth'] = (rack[0], rack[1], RACK_TOP + BRISTLE_HALF[2] + 0.002)
    if lay['vspec'] is not None:
        for o, xy in lay['objects'].items():
            positions[o] = (xy[0], xy[1], positions[o][2])

    root = ET.fromstring(xml)
    body = root.find("./worldbody/body[@name='cloth']")
    g = body.find('geom')
    g.set('size', ' '.join(str(v) for v in BRISTLE_HALF))
    g.set('rgba', '0.25 0.25 0.28 1')
    for extra in [e for e in body.findall('geom') if e.get('name', '').endswith('_visual')]:
        body.remove(extra)  # drop the scanned towel mesh
    ET.SubElement(
        body,
        'geom',
        name='cloth_handle',
        type='box',
        size=' '.join(str(v) for v in HANDLE_HALF),
        pos=f'0 {HANDLE_Y} 0',
        rgba='0.80 0.55 0.25 1',
        contype='1',
        conaffinity='1',
    )
    half_h = (RACK_TOP - 0.62) / 2
    ET.SubElement(
        root.find('worldbody'),
        'geom',
        name='decor_rack_0',
        type='box',
        size=f'.05 .05 {half_h:.3f}',
        pos=f'{rack[0]} {rack[1]} {0.62 + half_h:.3f}',
        rgba='0.55 0.45 0.35 1',
        contype='1',
        conaffinity='1',
    )
    world = root.find('worldbody')
    if lay['vspec'] is not None:  # the shelf moves with its objects (shift / mirror; symmetric box)
        d = np.asarray(lay['shelf']) - SHELF_XY
        for geom in world.findall('geom'):
            if geom.get('name', '').startswith('decor_shelf_'):
                gpos = np.fromstring(geom.get('pos'), sep=' ')
                gpos[:2] += d
                geom.set('pos', ' '.join(map(str, gpos)))
    for old in [e for e in world.findall('geom') if e.get('name', '').startswith('dirt_preview_')]:
        world.remove(old)  # the gallery's 6 round marks -> dust grids
    i = 0
    for spots in lay['spots'].values():
        for x, y in spots:
            for a in range(4):
                for b in range(4):
                    ET.SubElement(
                        world,
                        'geom',
                        name=f'dirt_preview_{i}',
                        type='box',
                        size=f'{DUST_HALF} {DUST_HALF} .0001',
                        pos=f'{x + (a - 1.5) * DUST_PITCH:.4f} {y + (b - 1.5) * DUST_PITCH:.4f} {SHELF_FLOOR + 0.0002:.4f}',
                        rgba='.45 .38 .30 1',
                        contype='0',
                        conaffinity='0',
                    )
                    i += 1
    order = [str(o) for o in np.random.default_rng(seed).permutation(['cup', 'clock'])]
    return (
        scene,
        positions,
        apply_station(scene, ET.tostring(root, encoding='unicode')),
        {'order': order, 'layout': lay},
    )


def sweep_dust(ep):
    """Hide dust marks under the bristle footprint while the bristles touch the shelf floor."""
    c = ep.pos('cloth')
    n = 0
    if c[2] - BRISTLE_HALF[2] > SHELF_FLOOR + 0.006:
        return 0
    for g in dirt_geoms(ep.m):
        if (
            ep.m.geom_rgba[g, 3] > 0
            and abs(ep.m.geom_pos[g, 0] - c[0]) < BRISTLE_HALF[0]
            and abs(ep.m.geom_pos[g, 1] - c[1]) < BRISTLE_HALF[1]
        ):
            ep.m.geom_rgba[g, 3] = 0.0
            n += 1
    return n


def world_tick(ep):
    """World rule (Episode.step, every tick, expert and policy alike): the bristles wipe the dust."""
    sweep_dust(ep)


def human(ep, info):
    order = info['order']
    lay = info.get('layout') or {}
    vs = lay.get('vspec')
    placer = lv.Placer(vs) if vs else None
    det = detector(ep)
    home = ep.human.hanging_palm(ep.human.active)
    # 16/11: shape the reaching paths with a HY-Motion clip (as I1 does) instead of pure straight moves
    try:
        segs, _ = hy_motion(ep, 'c2_rack_lift', sample=int(np.random.default_rng(ep.seed).integers(8)))
        reach_shape = segs[0] if segs else None
    except Exception:
        reach_shape = None
    above = ep.pos('cloth') - PALM_TO_CLOTH  # palm over the bristle block on the stand
    yield from hold(home, 1.0, phase='idle')
    yield from move(
        home,
        above + [0, 0, 0.06],
        1.2,
        lift=0.04,
        motion=reach_shape,
        motion_scale=0.2,
        shape='grasp',
        shape_from='relaxed',
        phase='reach_cloth',
    )
    yield from move(above + [0, 0, 0.06], above, 0.4, shape='grasp', phase='grip_cloth')
    yield from hold(above, 0.2, shape='grasp', phase='grip_cloth')
    yield from ep.settle_hand({'palm': above, 'shape': 'grasp', 'phase': 'grip_cloth'})  # 68/QĐ-DL B.1
    ep.human_grasp('cloth')
    raised = above + [0, 0, 0.04]
    yield from move(above, raised, 0.6, shape='grasp', phase='lift_cloth')
    offer = (np.asarray(lay['handover']) if vs else HANDOVER) - PALM_TO_CLOTH  # handle towards the robot
    if placer is not None:  # 75/QĐ-DL: the person never offers it at exactly the same point
        offer[:2] += placer.offset()[0]
    yield from move(raised, offer, 1.2, shape='grasp', phase='offer_cloth')
    yield from hold(
        offer, until=det.until('robot_holds_brush', det.c2_robot_holds_brush), shape='grasp', phase='wait_robot_grip'
    )
    ep.human_release('cloth')
    ep.event('handover_complete')
    back = offer + [0, -0.08, 0.02]  # draw the hand back, away from the gripper, before rising
    yield from move(offer, back, 0.4, shape='relaxed', shape_from='grasp', phase='withdraw')
    yield from move(back, home, 0.9, lift=0.04, shape='relaxed', phase='withdraw')
    cur = home
    for obj in order:
        top = ep.pos(obj) + [
            0,
            0,
            (0.037 if obj == 'cup' else 0.035) + 0.055,
        ]  # 16/11: +1 cm, the wrist capsule sank 23 mm into the cup
        # 16/11: 1.6 s instead of 1.0 s (peak palm speed was 1.0 m/s), HY-Motion curvature at 0.2
        yield from move(
            cur,
            top + [0, 0, 0.06],
            1.6,
            lift=0.04,
            motion=reach_shape,
            motion_scale=0.2,
            shape='grasp',
            shape_from='relaxed',
            phase=f'reach_{obj}',
        )
        yield from move(top + [0, 0, 0.06], top, 0.35, shape='grasp', phase=f'grip_{obj}')
        # Let the smoothed reaching hand settle over the object before lifting vertically.
        yield from hold(top, 0.35, shape='grasp', phase=f'settle_{obj}')
        yield from ep.settle_hand({'palm': top, 'shape': 'grasp', 'phase': f'settle_{obj}'})  # 68/QĐ-DL B.1
        ep.human_grasp(obj)
        # lift the object well above the shelf and draw it back towards the body, so the robot can wipe
        # underneath without coming within the safety distance of the hand
        up = (
            top + [0, -0.20, 0.28]
        )  # kept: lower holds (14/16 cm, 18/24 cm tried 16/11) bring the robot elbow inside the keep-clear distance of the hand
        yield from move(top, up, 1.2, shape='grasp', phase=f'lift_{obj}')
        ep.event('object_lifted', object=obj)
        # Hold the object up until the robot has wiped and withdrawn from the shelf region.
        # 09/QĐ-KT: the area under the object is visibly clean (no dust mark left) and the robot has left the shelf
        yield from hold(
            up,
            until=det.until('area_clean', lambda: det.c2_area_clean(obj) and det.c2_robot_left_shelf(), object=obj),
            shape='grasp',
            phase=f'hold_{obj}',
        )
        yield from move(up, top, 1.2, shape='grasp', phase=f'replace_{obj}')
        # closed-loop set-down: the waist lean is rate-limited, so the reached palm differs between pick-up and
        # return; nudge the hand until the object is back on its mark (observable: the object's own position)
        cmd = np.array(top, float)
        for _ in range(12):
            err = ep.initial[obj] - ep.pos(obj)
            if np.linalg.norm(err[:2]) < 0.004 and abs(err[2]) < 0.004:
                break
            cmd = cmd + np.clip(err, -0.01, 0.01)
            yield {'palm': cmd, 'shape': 'grasp', 'phase': f'replace_{obj}'}
        top = cmd
        ep.human_release(obj)
        ep.event('object_replaced', object=obj, place_error_m=float(np.linalg.norm(ep.pos(obj) - ep.initial[obj])))
        yield from move(top, top + [0, 0, 0.06], 0.3, shape='relaxed', shape_from='grasp', phase=f'release_{obj}')
        cur = top + [0, 0, 0.06]
    yield from move(cur, home, 0.8, lift=0.04, shape='relaxed', phase='rest')
    # Receive the cloth back once the robot presents it.
    # reach once the robot has stopped presenting the brush (observable: brush held at the handover point, TCP
    # still; 09/QĐ-KT events.yaml C2 brush_presented)
    still = [0]

    def presented():
        still[0] = still[0] + 1 if det.c2_brush_presented() else 0
        return still[0] >= det.p['brush_presented']['still_ticks']

    yield from hold(home, until=det.until('brush_presented', presented), phase='wait_cloth')
    recv = ep.pos('cloth') - PALM_TO_CLOTH  # over the brush where the robot actually presents it
    yield from move(
        home, recv + [0, -0.06, 0.06], 0.7, lift=0.04, shape='grasp', shape_from='relaxed', phase='reach_cloth_back'
    )
    yield from move(
        recv + [0, -0.06, 0.06],
        recv + [0, 0, 0.06],
        0.3,
        lift=0.04,
        shape='grasp',
        shape_from='relaxed',
        phase='reach_cloth_back',
    )
    yield from move(recv + [0, 0, 0.06], recv, 0.4, shape='grasp', phase='reach_cloth_back')
    yield from ep.settle_hand(
        {'palm': recv, 'progress': 1.0, 'shape': 'grasp', 'phase': 'reach_cloth_back'}
    )  # 68/QĐ-DL B.1
    ep.human_grasp('cloth')
    ep.event('human_holds_cloth')
    yield from hold(
        recv, until=det.until('robot_released', det.c2_robot_released), shape='grasp', phase='wait_robot_release'
    )
    # put the brush back on its stand, then rest (55/QĐ-DL: carrying it down to the hanging hand bent the wrist into it)
    stand = ep.initial['cloth'] - PALM_TO_CLOTH
    yield from move(recv, stand + [0, 0, 0.05], 1.0, lift=0.03, shape='grasp', phase='take_cloth')
    yield from move(stand + [0, 0, 0.05], stand + [0, 0, 0.004], 0.5, shape='grasp', phase='take_cloth')
    ep.human_release('cloth')
    ep.event('brush_on_stand')
    yield from move(
        stand + [0, 0, 0.004], stand + [0, -0.06, 0.06], 0.4, shape='relaxed', shape_from='grasp', phase='take_cloth'
    )
    yield from move(stand + [0, -0.06, 0.06], home, 0.8, lift=0.03, shape='relaxed', phase='take_cloth')
    yield from hold(home, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
