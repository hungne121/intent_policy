"""I3 — give the cake the person points at, with change of mind (Instructor). Four distinct cakes in two trays in
front of the person, a receive tray between the robot and the cake trays. Once the robot stands at the shared
neutral point between the trays, the person points at cake A (HY-Motion clip) and keeps pointing until the robot
visibly heads for A with an empty gripper, then withdraws. Variants (14/11): `nominal`; `switch_before_commit`
(short partial withdraw, second reach to B while the robot is still above A, before the grasp);
`switch_after_commit` (full withdraw, 1.2 s pause, second reach to B after the robot grasped A)."""

import xml.etree.ElementTree as ET

import numpy as np
import yaml

from intent_policy.benchmark.grasp_sequence import sequence_reason
from intent_policy.scenarios.i2 import vary_within_reach
from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import (
    DT,
    ROOT,
    STATION,
    apply_station,
    motion_deviation,
    shift_decor,
    smooth,
    smooth_motion_path,
)
from intent_policy.sim.motion_bank_v2 import clip_id, palm_path, segment_ranges, to_scene

TASK, MAX_TICKS = 'I3', 900
VARIANTS = ('nominal', 'switch_before_commit', 'switch_after_commit')
CAKES = ('Lx', 'Ly', 'Rx', 'Ry')
FORCE_LIMIT_N = 10.0  # pilot grasp force (PLAN_AUDIT, 10/11)
PLATE_XY = np.array([0.28, 0.08])
PLATE_HALF = np.array([0.07, 0.06])
CAKE_R = 0.025
RECEIVE_TOL = PLATE_HALF - CAKE_R
STAY_TOL, RETURN_TOL = 0.01, 0.02
MIDPOINT = np.array([0.28, -0.10, 0.82])  # shared neutral point between the cake trays
SWITCH_WITHDRAW_M = float(STATION['switch_withdraw_m'])
BANK = ROOT / 'outputs/_inputs/hymotion_v2_candidates/hymotion_out'


SRC_TRAY = {'L': np.array([0.16, -0.10]), 'R': np.array([0.40, -0.10])}  # cake trays (scenarios/layout.py I3)


def layout(seed, scene, positions):
    """Nominal I3 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the four cakes with their two trays and the neutral
    point between them shifted / turned / spaced and mirrored together about the person's midline; the receive tray moved
    (shift + mirror). Cake names stay with their objects (the tray 'L' may end on the right). JSON-safe lists."""
    lay = {
        'cakes': {k: list(positions[k][:2]) for k in CAKES},
        'src_tray': {k: v.tolist() for k, v in SRC_TRAY.items()},
        'receive': PLATE_XY.tolist(),
        'midpoint': MIDPOINT.tolist(),
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.spec(seed)
    mid = float(scene['human']['stand_xy'][0])
    cluster = np.array([positions[k][:2] for k in CAKES] + [SRC_TRAY['L'], SRC_TRAY['R'], MIDPOINT[:2]])
    pts, lam, veff = vary_within_reach(
        cluster, vs, mid, targets=[0, 1, 2, 3, 6], centre=cluster[:4].mean(0)
    )  # cakes + neutral point
    lay.update(
        cakes={k: pts[i].tolist() for i, k in enumerate(CAKES)},
        src_tray={'L': pts[4].tolist(), 'R': pts[5].tolist()},
        midpoint=[float(pts[6][0]), float(pts[6][1]), float(MIDPOINT[2])],
        receive=lv.move_point(PLATE_XY, veff, mid).tolist(),
        vspec=vs,
        reach_scale=lam,
    )
    return lay


def receive_xy(ep):
    """This episode's receive-tray centre (layout of the scene), else the nominal PLATE_XY."""
    return np.asarray((getattr(ep, 'layout', None) or {}).get('receive', PLATE_XY), float)


def midpoint(ep):
    """This episode's shared neutral point between the cake trays, else the nominal MIDPOINT."""
    return np.asarray((getattr(ep, 'layout', None) or {}).get('midpoint', MIDPOINT), float)


def build(seed, variant='nominal'):
    rng = np.random.default_rng(seed)
    scene, positions, xml = make(TASK)
    lay = layout(seed, scene, positions)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    vs = lay['vspec']
    scene['gripper_force_limit_n'] = FORCE_LIMIT_N
    scene['human']['stand_xy'][0] += float(rng.uniform(-0.02, 0.02))
    jitter = {k: rng.uniform(-0.008, 0.008, 2) for k in positions}
    if vs:  # move the decor and the objects onto the varied layout (xml / positions: nominal when off)
        for n in 'LR':
            xml = shift_decor(
                xml, 'source' + n, dx=lay['src_tray'][n][0] - SRC_TRAY[n][0], dy=lay['src_tray'][n][1] - SRC_TRAY[n][1]
            )
        xml = shift_decor(xml, 'receive', dx=lay['receive'][0] - PLATE_XY[0], dy=lay['receive'][1] - PLATE_XY[1])
        positions = {
            k: (lay['cakes'][k][0], lay['cakes'][k][1], v[2]) if k in lay['cakes'] else v for k, v in positions.items()
        }
        scene['human']['stand_xy'][0] += vs['stand'][0]
    positions = {k: (v[0] + float(jitter[k][0]), v[1] + float(jitter[k][1]), v[2]) for k, v in positions.items()}
    root = ET.fromstring(xml)
    for actuator in root.find('actuator'):
        if actuator.get('name') == 'gripper':
            actuator.set('forcerange', f'-{FORCE_LIMIT_N:g} {FORCE_LIMIT_N:g}')
    xml = apply_station(
        scene,
        ET.tostring(root, encoding='unicode'),
        stand_xy=[scene['human']['stand_xy'][0], -0.54 + (vs['stand'][1] if vs else 0.0)],
    )
    a = str(rng.choice(CAKES))
    b = str(rng.choice([c for c in CAKES if c != a])) if variant != 'nominal' else None
    onset = 0.25 + float(rng.uniform(0.0, 0.4))
    if vs:  # 75/QĐ-DL: >= 2 s rest, then varied (one draw for every task)
        onset = vs['start_rest_s']
    return scene, positions, xml, {'variant': variant, 'A': a, 'B': b, 'onset_s': onset, 'layout': lay}


def _clip_commands(ep, info):
    """Palm / pointing commands of the whole gesture (one row per tick) and the hold ticks."""
    variant = info['variant']
    withdraw_s = {'nominal': 1.0, 'switch_before_commit': 0.5, 'switch_after_commit': 1.0}[variant]
    pause_s = {'nominal': 0.0, 'switch_before_commit': 0.1, 'switch_after_commit': 1.2}[variant]
    src = BANK / ('i3_point_cake.npz' if variant == 'nominal' else 'i3_switch.npz')
    with np.load(src, allow_pickle=False) as raw:
        k3d = raw['keypoints3d'][0].copy()
    w = to_scene(
        k3d, np.array([*ep.scene['human']['stand_xy'], 0]), ep.scene['human']['facing_deg'], ep.scene['floor_z']
    )
    generated = palm_path(w)
    parts = segment_ranges(generated, tails=True)
    first = 1 if variant != 'nominal' and len(parts) > 2 else 0
    a0, z0 = parts[first]
    path_a = smooth_motion_path(generated[a0:z0])
    a1, z1 = parts[first + 1] if len(parts) > first + 1 else parts[first]
    path_b = smooth_motion_path(generated[a1:z1])
    ep.human_motion_source = {
        'clip_id': clip_id(k3d),
        'source': str(src.relative_to(ROOT)),
        'frames': [int(a0), int(z0)],
    }
    home = ep.human.hanging_palm(ep.human.active)
    clear = home + np.array([0.08, 0.14, 0.12])
    A = ep.initial[info['A']]
    B = ep.initial[info['B']] if info['B'] else A
    arm_a = np.array([A[0], A[1] - 0.27, 0.84])
    arm_b = np.array([B[0], B[1] - 0.27, 0.84])
    cmds, holds = [], {}
    # variation v2: a withdrawing hand stops pointing at once (the index swings past the next cake within 0.1 s: seed 400002
    # tick 116-121, ray 2 cm from Ry while A = Rx, 5 stable frames confirm Ry and the robot re-targets). Off: collected behaviour.
    stop_pt = 0.95 if (info.get('layout') or {}).get('vspec') else 0.001

    def still(palm, dur):
        for _ in range(int(round(dur / DT))):
            cmds.append((palm.copy(), None, 0.0))

    def go(p0, p1, dur, point, s0, s1, dev=None, arc=0.0):
        k = int(round(dur / DT))
        for i in range(1, k + 1):
            u = smooth(i / k)
            palm = p0 + (p1 - p0) * u + np.array([0.0, 0.0, arc * np.sin(np.pi * i / k)])
            if dev is not None:
                palm = palm + motion_deviation(dev, u)
            st = s0 + (s1 - s0) * u
            cmds.append((palm, point if st > (stop_pt if s1 < s0 else 0.001) else None, st))

    still(home, info['onset_s'])
    n = int(round(2.10 / DT))
    for i in range(1, n + 1):  # reach A via the clear point, HY-Motion shape
        t = i * DT
        reach = smooth(t / 2.10)
        pre = smooth(t / 0.75)
        cmds.append((home + (clear - home) * pre + (arm_a - clear) * reach + motion_deviation(path_a, reach), A, reach))
    holds[len(cmds) - 1] = info['A']
    if variant == 'nominal':
        go(arm_a, clear, withdraw_s * 0.7, A, 1.0, 0.0)
        go(clear, home, withdraw_s * 0.5, None, 0.0, 0.0)
    else:
        if variant == 'switch_before_commit':
            back_to = arm_a + (home - arm_a) * 0.6
            go(arm_a, back_to, withdraw_s, A, 1.0, 0.0, arc=0.03)
            still(back_to, pause_s)
            go(back_to, arm_b, 1.2, B, 0.0, 1.0, dev=path_b, arc=0.03)
        else:
            go(arm_a, clear, withdraw_s * 0.7, A, 1.0, 0.0)
            go(clear, home, withdraw_s * 0.5, None, 0.0, 0.0)
            still(home, pause_s)
            go(home, clear, 0.4, None, 0.0, 0.0)
            go(clear, arm_b, 1.5, B, 0.0, 1.0, dev=path_b)
        holds[len(cmds) - 1] = info['B']
        go(arm_b, clear, 0.7, B, 1.0, 0.0)
        go(clear, home, 0.5, None, 0.0, 0.0)
    still(home, 0.5)
    return cmds, holds


def human(ep, info):
    ep.human.set_active('r')
    cmds, holds = _clip_commands(ep, info)
    clock, started, released, hold_start = 0, False, set(), {}
    det = detector(ep)
    # 23/QĐ-KT: the person's change of mind is a disruption (events.py DSR); emitted when it leaves target A for B
    a_clock = min(holds) if holds else None
    switched = info.get('variant', 'nominal') == 'nominal'
    tick = 0
    while True:
        # the person starts once the robot stands at the neutral point (observable)
        if not started and det.i3_robot_at_neutral():
            started = True
            ep.event('robot_neutral_ready')
            ep.event('human_cue', cue='robot_at_neutral')
        if started:
            tgt = holds.get(clock)
            if tgt is not None and clock not in released:
                # keep pointing until the robot visibly heads for THIS cake with an empty gripper (cap 8 s)
                hold_start.setdefault(clock, (det.tcp_xy_dist(ep.initial[tgt]), tick))
                d0, t0 = hold_start[clock]
                if det.i3_robot_heads_to(ep.initial[tgt], d0) or tick - t0 > 160:
                    released.add(clock)
                    ep.event('human_withdraw_after_robot_toward_' + tgt, timed_out=tick - t0 > 160)
                    ep.event('human_cue', cue='robot_heads_to_cake', cake=tgt, timed_out=tick - t0 > 160)
            if tgt is None or clock in released:
                if not switched and a_clock is not None and clock == a_clock:
                    switched = True
                    ep.event(
                        'human_intention_change', cake_from=info['A'], cake_to=info['B'], robot_holds=ep.attached_name()
                    )
                clock += 1
        palm, point, strength = cmds[min(clock, len(cmds) - 1)]
        phase = 'done' if clock >= len(cmds) - 1 else ('idle' if not started else 'gesture')
        yield {
            'palm': palm,
            'point_at': point if strength > 0.001 else None,
            'shape': 'point',
            'shape_from': 'relaxed',
            'progress': strength,
            'aim_blend': strength,
            'phase': phase,
        }
        tick += 1


def human_done(ep):
    return ep.human_phase == 'done'


def check(ep, info, retry_ok=None):
    """Evaluator-only (I3 quality gate `task_success`): the last pointed cake on the receive tray, the others
    unmoved, and the grasp sequence matching the variant."""
    a, b = info['A'], info['B']
    target = b or a
    reasons = []
    dxy = np.abs(ep.pos(target)[:2] - receive_xy(ep))
    if not (np.all(dxy < RECEIVE_TOL) and 0.63 < ep.pos(target)[2] < 0.66):
        reasons.append(f'{target} not in receive tray')
    rest = getattr(ep, 'n7_rest', {})  # KT-27 #3: an N7-displaced cake is judged at its new rest place
    for k in CAKES:
        # KT-27 #9: in switch_after_commit the robot had grasped A and must put it back: RETURN_TOL (2 cm, defined here for
        # that purpose but never used) instead of the 1 cm 'untouched' tolerance; the untouched cakes keep STAY_TOL
        tol = RETURN_TOL if (info['variant'] == 'switch_after_commit' and k == a) else STAY_TOL
        ref = np.asarray(rest.get(k, ep.initial[k]), float)
        if k != target and np.linalg.norm(ep.pos(k)[:2] - ref[:2]) > tol:
            reasons.append(f'{k} moved')
    grasps = [e['object'] for e in ep.events if e['event'] == 'robot_grasp']
    if retry_ok is None:  # 31/QĐ-HL: configs/hrc/evaluator.yaml (default false = old evaluator)
        retry_ok = bool(
            yaml.safe_load((ROOT / 'configs/hrc/evaluator.yaml').read_text()).get('grasp_sequence_retry_ok', False)
        )
    # 66/QĐ-DL: the switch time is on the person's clock (seed); a robot that had not yet grasped A when the person
    # switched (the slower observed expert) correctly takes only B. Outcome-based: [A, B] (A taken, returned) or [B].
    reason = sequence_reason(info['variant'], grasps, a, target, retry_ok)
    if reason:
        reasons.append(reason)
    return not reasons, '; '.join(reasons) or None
