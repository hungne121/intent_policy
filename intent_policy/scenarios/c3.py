"""C3 — person and robot lift a two-handled tray together; the person's left hand wipes the table under it
with a dusting brush (55/QĐ-DL; visual mark proxy, kinematic second hand); both lower it (Collaborator).
The brush body keeps the builder name `cloth`."""

import copy
import xml.etree.ElementTree as ET

import numpy as np

from intent_policy.scenarios.layout import align_robot_station, base, build_scene_xml
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import hold, marks_left, move, move_path, wipe_marks
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import STATION, connected_human

TASK, MAX_TICKS = 'C3', 900
TRAY_XY = np.array([0.28, -0.05])
TRAY_HALF = (0.16, 0.10)
TRAY_T = 0.004
HANDLE = {'human': np.array([0.28, -0.05 - 0.10 - 0.02]), 'robot': np.array([0.28, -0.05 + 0.10 + 0.02])}
HANDLE_Z = 0.62 + TRAY_T + 0.025  # 55/QĐ-DL: raised grip bar, centre 2.5 cm above the tray floor
HANDLE_HALF = (0.05, 0.012, 0.02)  # 10 cm long, 2.4 cm thick, 4 cm tall: easy for the hand and the gripper
BRUSH_HALF = (0.02, 0.025, 0.012)
PALM_TO_BRUSH = np.array([0.0, -0.15, 0.085])  # 56/QĐ-DL: palm on the raised end of a 15 cm handle, behind the bristles
C3_CLOTH_AWAY = 0.04  # 29/11 ADR-C3: natural person only, brush 4 cm further from the person (+y)
C3_TAKE_RISE, C3_TAKE_HOVER, C3_TAKE_BACK = (
    0.12,
    0.06,
    0.05,
)  # 29/11 ADR-C3: natural take path: up (and back) from rest, above the take point
CLOTH_TAKE_DZ = (
    0.02  # 29/11: natural person only, see human(): palm 1.0-1.2 cm, fingers 1.8 cm inside the cloth (measured)
)
LIFT = 0.14  # 55/QĐ-DL: room for the brushing forearm under the tray (was 0.10)
# 56/QĐ-DL: dust under the left half of the tray, where the long-handled brush reaches with a modest lean
SPOTS = [(0.14, -0.10), (0.20, -0.10), (0.25, -0.07), (0.20, -0.04), (0.14, -0.04)]
HOLD_PALM = np.array([0.10, -0.36, 0.76])  # left hand holding the brush, bristles over the table edge
CLOTH_XY = (0.14, -0.27)  # brush on the table (56/QĐ-DL: handle end within the left hand's measured reach)
ENTRY = np.array([0.12, -0.30, 0.72])  # brush entry / exit point of the wipe under the raised tray


def layout(seed, scene):
    """Nominal C3 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the tray with both handles, the dust, the brush,
    the brush-holding point and the wipe entry shifted and mirrored together about the person's midline; the dust
    pattern also turned and spaced about its own centre; the person's spot moved. Mirror: the dust lies under the
    right half and the person swaps hands (left hand on the grip bar, right hand brushing; `hands`). The tray itself is
    not turned or spaced (turn=False, spacing 1): its orientation is not part of the scene positions and the gripper
    closes across the grip bar at a fixed yaw (TOOL_YAW_DEG); the handles stay 12 cm from the tray centre."""
    # 29/11 ADR-C3 (fix_1129/c3_geom.py, seed 300004): the handle end lay ~1 cm past the resting fingertips of the natural
    # person (its rest hand is 12 cm forward); the swinging fingers hit it as the arm rose. Natural person only: the brush lies
    # C3_CLOTH_AWAY further from the person (handle end ~5 cm clear of the resting fingers, still within easy reach)
    cloth_xy = np.asarray(CLOTH_XY, float) + (
        [0.0, C3_CLOTH_AWAY] if scene.get('human', {}).get('natural_posture', False) else 0.0
    )
    lay = {
        'tray': TRAY_XY.tolist(),
        'handle': {k: v.tolist() for k, v in HANDLE.items()},
        'spots': [list(s) for s in SPOTS],
        'cloth': cloth_xy.tolist(),
        'hold_palm': HOLD_PALM.tolist(),
        'entry': ENTRY.tolist(),
        'hands': ['r', 'l'],
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.spec(seed)
    mid = float(scene['human']['stand_xy'][0])
    rigid = dict(vs, rot_deg=0.0, spacing=1.0)
    mv = lambda p: lv.vary(np.asarray(p, float)[None, :2], rigid, mid, centre=TRAY_XY, turn=False)[0]
    spots = lv.vary(np.array(SPOTS), rigid, mid, centre=TRAY_XY, turn=False)  # with the tray ...
    spots = lv.vary(spots, dict(vs, mirror=False, shift=[0.0, 0.0]), mid)  # ... then turned / spaced in place
    lay.update(
        tray=mv(TRAY_XY).tolist(),
        handle={k: mv(v).tolist() for k, v in HANDLE.items()},
        spots=spots.tolist(),
        cloth=mv(cloth_xy).tolist(),
        hold_palm=np.r_[mv(HOLD_PALM), HOLD_PALM[2]].tolist(),
        entry=np.r_[mv(ENTRY), ENTRY[2]].tolist(),
        hands=['l', 'r'] if vs['mirror'] else ['r', 'l'],
        vspec=vs,
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def build(seed):
    import os

    scene = copy.deepcopy(base)
    scene['zone_markers'] = False
    scene['human'].update(
        {
            'hand_mesh_mode': 'compiled_variants',
            'idle_palm_offset': [0.12, 0.07, 0.50],
            'hang_blend_m': 0.10,
            'hang_rest_upright': True,
            'idle_clearance_m': 0.01,
            'self_clearance_m': 0.01,
            'lean_rate_deg_s': 40.0,
            'reach_margin': 0.88,
            'max_extension': 0.94,
            'stand_xy': [0.30, -0.58],
        }
    )
    scene['human']['held_object_frame'] = STATION.get('human_held_object_frame', 'world')  # 61/QĐ-DL
    lay = layout(seed, scene)
    tray_xy, cloth_xy = lay['tray'], lay['cloth']
    model = os.environ.get('HUMAN_MODEL', STATION.get('human_model'))
    if model in ('v3', 'v4'):
        scene['human']['model_version'] = model
    scene['cameras']['high'] = {'pos': [0.3, 0.95, 1.65], 'target': [0.3, -0.20, 0.86], 'fovy': 65}
    scene['cameras']['top'] = {'pos': [0.30, 0.04, 1.72], 'target': [0.30, -0.04, 0.62], 'fovy': 54}
    scene['objects'] = {
        'tray': {'shape': 'box', 'size': [TRAY_HALF[0], TRAY_HALF[1], TRAY_T], 'color': 'tray', 'mass': 0.12},
        'cloth': {'shape': 'box', 'size': list(BRUSH_HALF), 'color': 'blue', 'mass': 0.03},
    }
    scene['decor'] = []
    positions = {
        'tray': (tray_xy[0], tray_xy[1], 0.62 + TRAY_T),
        'cloth': (cloth_xy[0], cloth_xy[1], 0.62 + BRUSH_HALF[2] + 0.002),
    }  # 56/QĐ-DL: handle end within the left hand's measured reach
    root = ET.fromstring(build_scene_xml(scene))  # reads scene['layout'] (configs/layout.yaml) as the base layout path
    scene['layout'] = lay  # then: every Episode reads this episode's layout from the scene (75/QĐ-DL)
    align_robot_station(root)
    body = root.find("./worldbody/body[@name='tray']")
    g = body.find('geom')
    rgba = (g.get('rgba') or '0.75 0.88 0.98 1').split()
    g.set(
        'rgba', ' '.join(rgba[:3] + ['0.45'])
    )  # 56/QĐ-DL: see-through tray, so the brushing under it is visible from top
    for side, xy in lay['handle'].items():
        ET.SubElement(
            body,
            'geom',
            name=f'tray_handle_{side}',
            type='box',
            size=' '.join(str(v) for v in HANDLE_HALF),
            pos=f'0 {xy[1] - tray_xy[1]:.3f} {HANDLE_Z - (0.62 + TRAY_T):.3f}',
            rgba='0.45 0.30 0.15 1',
            mass='0.02',
        )
    brush = root.find("./worldbody/body[@name='cloth']")
    brush.find('geom').set('rgba', '0.25 0.25 0.28 1')
    ET.SubElement(
        brush,
        'geom',
        name='cloth_handle',
        type='box',
        size='.008 .07 .008',
        pos='0 -.085 .036',
        quat='.985 -.174 0 0',
        rgba='0.80 0.55 0.25 1',
        contype='0',
        conaffinity='0',
        mass='0',
    )
    world = root.find('worldbody')
    for i, (x, y) in enumerate(lay['spots']):
        ET.SubElement(
            world,
            'geom',
            name=f'dirt_preview_{i}',
            type='cylinder',
            size='.017 .0001',
            pos=f'{x} {y} .6202',
            rgba='.27 .16 .08 1',
            contype='0',
            conaffinity='0',
        )
    return scene, positions, connected_human(scene, ET.tostring(root, encoding='unicode')), {'layout': lay}


def human(ep, info):
    lay = info.get('layout') or {}
    hands = lay.get('hands', ['r', 'l'])
    hold_palm = np.asarray(lay.get('hold_palm', HOLD_PALM), float)
    if (
        lay.get('vspec') and hands[0] != ep.human.active
    ):  # 75/QĐ-DL mirrored layout: the left hand holds the tray, the right one brushes
        ep.human.set_active(hands[0])
        ep.event('hand_switch', hand=hands[0])
    home = ep.human.hanging_palm(hands[0])
    idle_home = ep.human.hanging_palm(hands[1])
    handle = np.r_[
        lay['handle']['human'] if lay else HANDLE['human'], HANDLE_Z + HANDLE_HALF[2] + 0.03
    ]  # palm over the grip bar
    cloth0 = ep.pos('cloth')
    # 29/11 (trial C3 0/10, outputs/hrc_ds_1_0/fix_1129/c3_cloth_300000.log): with the natural person the idle hand's fingers went
    # 1.8 cm into the cloth on the way down and the palm stayed 1.0-1.2 cm inside it for ~1 s before the grasp event (the hold
    # waits for a 1 cm reach the pushed-out hand never makes): the take point is raised by CLOTH_TAKE_DZ (natural person only)
    take = cloth0 + PALM_TO_BRUSH + ([0.0, 0.0, CLOTH_TAKE_DZ] if getattr(ep.human, 'natural', False) else 0.0)
    # left hand takes the cloth first (kinematic second hand), right hand goes to the human handle
    yield from hold(home, 0.6, idle_palm=idle_home, phase='idle')
    if getattr(ep.human, 'natural', False):
        # 29/11 ADR-C3 (fix_1129/c3_cloth_30000{1,3,4}.log): the fingers, already curled to grasp, clipped the raised handle end
        # the moment the hand left its rest (t 3.0-3.8 s, ~1 cm). Natural prehension (Jeannerod 1984): the hand travels
        # open and closes only near the object; over an object in the way it goes up and over. Path: up, over the take
        # point, down; hand relaxed for the first 85 % of the path, grasp shape at the end.
        # the handle end sits ~2 cm past the resting fingertips (natural rest is forward), so the hand first draws back
        # towards the body while rising (fix_1129/c3_adr_30000{1,3,4}.log: straight up still clipped it, 3-8 mm)
        back = -np.asarray(ep.human.forward, float) * C3_TAKE_BACK
        pts = [idle_home, idle_home + back + [0.0, 0.0, C3_TAKE_RISE], take + [0.0, 0.0, C3_TAKE_HOVER], take]
        for f in move_path(pts, 1.2, phase='left_take_cloth'):
            yield {'palm': home, 'idle_palm': f['palm'], 'idle_shape': 'grasp' if f['progress'] > 0.85 else 'relaxed'}
    else:
        for f in move(idle_home, take, 1.0, lift=0.04, phase='left_take_cloth'):
            yield {'palm': home, 'idle_palm': f['palm'], 'idle_shape': 'grasp'}
    reached = lambda: np.linalg.norm(np.asarray(ep.pose['idle_palm']) - take) < 0.01
    yield from hold(home, 1.0, until=reached, idle_palm=take, idle_shape='grasp', phase='left_take_cloth')
    ep.idle_hand_objects['cloth'] = cloth0 - take  # the cloth keeps its place relative to the hand at the grasp
    ep.event('human_grasp', object='cloth', hand='idle')  # 65/QĐ-DL: the idle-hand grasp is an intended contact
    idle = take
    for f in move(idle, hold_palm, 0.8, phase='left_hold'):
        yield {'palm': home, 'idle_palm': f['palm'], 'idle_shape': 'grasp'}
    idle = hold_palm.copy()
    # 55/QĐ-DL: come over the grip bar first, then lower onto it (a diagonal reach pushed the tray 10 cm)
    for f in move(
        home, handle + [0, 0, 0.08], 1.1, lift=0.04, shape='grasp', shape_from='relaxed', phase='reach_handle'
    ):
        yield {**f, 'idle_palm': idle, 'idle_shape': 'grasp'}
    for f in move(handle + [0, 0, 0.08], handle, 0.4, shape='grasp', phase='reach_handle'):
        yield {**f, 'idle_palm': idle, 'idle_shape': 'grasp'}
    yield from ep.settle_hand(
        {
            'palm': handle,
            'progress': 1.0,
            'shape': 'grasp',
            'phase': 'reach_handle',  # 68/QĐ-DL B.1
            'idle_palm': idle,
            'idle_shape': 'grasp',
        }
    )
    ep.human_grasp('tray')
    ep.event('human_grasp_handle')
    yield from hold(
        handle,
        until=detector(ep).until('robot_holds_tray', detector(ep).c3_robot_holds_tray),
        shape='grasp',
        idle_palm=idle,
        idle_shape='grasp',
        phase='wait_robot_handle',
    )
    yield from hold(handle, 0.3, shape='grasp', idle_palm=idle, idle_shape='grasp', phase='wait_robot_handle')
    ep.event('lift_onset')
    for f in move(handle, handle + [0, 0, LIFT], 1.4, shape='grasp', phase='lift'):
        yield {**f, 'idle_palm': idle, 'idle_shape': 'grasp'}
    up = handle + [0, 0, LIFT]
    # wipe under the raised tray with the left hand: sweep along the spots at table height
    path = [
        np.r_[x, y, 0.62 + BRUSH_HALF[2] + 0.002] + PALM_TO_BRUSH for x, y in lay.get('spots', SPOTS)
    ]  # bristles on the table
    cur = idle
    entry = np.asarray(lay.get('entry', ENTRY), float)
    for p in [entry] + path + [entry]:
        for f in move(cur, p, 0.55, phase='wipe'):
            brush = ep.pos('cloth')
            if abs(brush[2] - BRUSH_HALF[2] - 0.62) < 0.02:
                wipe_marks(ep, brush[:2], 0.035)
            yield {'palm': up, 'shape': 'grasp', 'idle_palm': f['palm'], 'idle_shape': 'grasp', 'phase': 'wipe'}
        cur = p
    ep.event('wipe_end', marks_left=marks_left(ep))
    for f in move(cur, idle, 0.6, phase='wipe_exit'):
        yield {'palm': up, 'shape': 'grasp', 'idle_palm': f['palm'], 'idle_shape': 'grasp'}
    yield from hold(up, 0.3, shape='grasp', idle_palm=idle, idle_shape='grasp', phase='pre_lower')
    ep.event('lower_onset')
    for f in move(up, handle, 1.4, shape='grasp', phase='lower'):
        yield {**f, 'idle_palm': idle, 'idle_shape': 'grasp'}
    yield from hold(handle, 0.4, shape='grasp', idle_palm=idle, idle_shape='grasp', phase='settle')
    ep.human_release('tray')
    ep.event('human_release_handle')
    for f in move(handle, home, 0.9, lift=0.05, shape='relaxed', shape_from='grasp', phase='withdraw'):
        yield {**f, 'idle_palm': idle, 'idle_shape': 'grasp'}
    yield from hold(home, 1.0, idle_palm=idle, idle_shape='grasp', phase='done')


def human_done(ep):
    return ep.human_phase == 'done'
