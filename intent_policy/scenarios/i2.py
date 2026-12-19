"""I2 — put the cake on the plate the person points at (Instructor). One cake on its central source; three
destination plates. The person points at one plate (left hand for the left plate, else right) with the HY-Motion
clip `i2_point_plate` (reach 2.2 s), keeps pointing until the robot visibly carries the cake towards the chosen
plate, then withdraws (contingent, logged). 12/11 user update; seed 300106 is the middle-plate review seed."""

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import (
    BASE_XY,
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

TASK, MAX_TICKS = 'I2', 700
PLATES = {f'plate{i}': np.array([x, -0.11, 0.64]) for i, x in enumerate((0.105, 0.30, 0.495))}
CLIP = ROOT / 'outputs/_inputs/hymotion_v2_candidates/hymotion_out/i2_point_plate.npz'


SOURCE_XY = np.array([0.30, 0.06])  # source tray + cake (scenarios/layout.py I2)
POINT_DY = 0.18  # the pointing palm is held this far in front of the plate (y)


REACH_CAP_M = 0.482  # horizontal base-to-target limit at the 0.80 m carry height (probe: reach.py, err 1.2 mm at 0.48, 15 mm at 0.50)


def vary_within_reach(points, vs, mid, targets, cap=REACH_CAP_M, **kw):
    """lv.vary, scaled back towards the nominal layout (shift, turn and spacing change x lam, lam = 1, 0.9 ... 0) until no
    robot target point `targets` (indices into `points`) lies farther from the robot base than max(cap, its nominal
    distance): the UR3e IK fails beyond ~0.49 m at carry height and the nominal outer plates / cakes already sit at 0.47-0.48.
    Returns (points, lam, the scaled spec) - the scaled spec also moves the points that are not reach targets."""
    P = np.asarray(points, float)
    base = np.asarray(BASE_XY, float)
    nom = [float(np.linalg.norm(P[i] - base)) for i in targets]
    for lam in np.linspace(1.0, 0.0, 11):
        v = dict(
            vs,
            shift=[lam * c for c in vs['shift']],
            rot_deg=lam * vs['rot_deg'],
            spacing=1.0 + lam * (vs['spacing'] - 1.0),
        )
        out = lv.vary(P, v, mid, **kw)
        if all(float(np.linalg.norm(out[i] - base)) <= max(cap, n) + 1e-9 for i, n in zip(targets, nom)):
            return out, float(lam), v
    v = dict(vs, shift=[0.0, 0.0], rot_deg=0.0, spacing=1.0)
    return lv.vary(P, v, mid, **kw), 0.0, v


def pull_into_reach(pts, targets, nominal, cap=REACH_CAP_M):
    """Independent targets (the plates): each point farther from the base than max(cap, its nominal distance) is moved
    along the base direction onto that radius. Returns (points, largest move in m)."""
    P = np.asarray(pts, float).copy()
    base = np.asarray(BASE_XY, float)
    moved = 0.0
    for i, n in zip(targets, nominal):
        d = P[i] - base
        r = float(np.linalg.norm(d))
        lim = max(cap, n)
        if r > lim:
            P[i] = base + d * (lim / r)
            moved = max(moved, r - lim)
    return P, moved


def layout(seed, scene, positions):
    """Nominal I2 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the three plates, the source tray and the cake shifted /
    turned / spaced and mirrored together about the person's midline (plate0 stays the plate of the person's left hand:
    the pointing hand follows the plate, not its name). JSON-safe lists (logged with the task_active event)."""
    lay = {'plates': {k: v.tolist() for k, v in PLATES.items()}, 'source': SOURCE_XY.tolist(), 'vspec': None}
    if not lv.enabled():
        return lay
    vs = lv.spec(seed)
    mid = float(STATION['human_stand_xy'][0])
    names = list(PLATES)
    nominal = np.array([PLATES[k][:2] for k in names] + [SOURCE_XY])
    pts = lv.vary(nominal, vs, mid)
    pts, lam = pull_into_reach(pts, [0, 1, 2], [float(np.linalg.norm(p - np.asarray(BASE_XY))) for p in nominal[:3]])
    lay.update(
        plates={k: [float(pts[i][0]), float(pts[i][1]), float(PLATES[k][2])] for i, k in enumerate(names)},
        source=pts[-1].tolist(),
        vspec=vs,
        reach_pulled_m=lam,
    )
    return lay


def plates(ep):
    """This episode's plate positions {name: xyz} (layout of the scene), else the nominal PLATES."""
    lay = getattr(ep, 'layout', None) or {}
    return {k: np.asarray(v, float) for k, v in lay.get('plates', PLATES).items()}


def pointing_arm(pl, name):
    """Left hand for the plate at the person's left (smallest x), else right (nominal: plate0 -> 'l')."""
    return 'l' if min(pl, key=lambda k: pl[k][0]) == name else 'r'


def build(seed):
    scene, positions, xml = make(TASK)
    lay = layout(seed, scene, positions)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    stand = None
    if lay['vspec']:
        vs = lay['vspec']
        stand = [STATION['human_stand_xy'][0] + vs['stand'][0], STATION['human_stand_xy'][1] + vs['stand'][1]]
        for k, p in lay['plates'].items():
            xml = shift_decor(xml, k, dx=p[0] - PLATES[k][0], dy=p[1] - PLATES[k][1])
        xml = shift_decor(xml, 'source', dx=lay['source'][0] - SOURCE_XY[0], dy=lay['source'][1] - SOURCE_XY[1])
        positions['cake'] = (lay['source'][0], lay['source'][1], positions['cake'][2])
    xml = apply_station(scene, xml, stand_xy=stand)
    rng = np.random.default_rng(seed)
    chosen = str(rng.choice(list(PLATES)))
    onset = float(rng.uniform(2.3, 2.8))
    if lay['vspec']:  # 75/QĐ-DL: >= 2 s rest, then varied (one draw for every task)
        onset = lay['vspec']['start_rest_s']
    pl = {k: np.asarray(v, float) for k, v in lay['plates'].items()}
    return scene, positions, xml, {'plate': chosen, 'onset_s': onset, 'arm': pointing_arm(pl, chosen), 'layout': lay}


def human(ep, info):
    with np.load(CLIP, allow_pickle=False) as raw:
        keypoints = raw['keypoints3d'][0].copy()
    world = to_scene(
        keypoints, np.array([*ep.scene['human']['stand_xy'], 0]), ep.scene['human']['facing_deg'], ep.scene['floor_z']
    )
    path = palm_path(world)
    parts = segment_ranges(path, tails=True)
    a, b = parts[0] if parts else (0, len(path))
    motion = smooth_motion_path(path[a:b])
    ep.human.set_active(info['arm'])
    ep.human_motion_source = {'clip_id': clip_id(keypoints), 'source': str(CLIP.relative_to(ROOT)), 'arm': info['arm']}
    home = ep.human.hanging_palm(ep.human.active)
    plate = plates(ep)[info['plate']]
    forward = np.array([plate[0], plate[1] - POINT_DY, 0.86])
    withdraw_tick, prev_tcp = None, None
    for tick in range(10**6):
        t = tick * DT
        out = smooth((t - info['onset_s']) / 2.2)
        palm = home + (forward - home) * out + motion_deviation(motion, out) * 0.15
        strength = out
        # contingent withdrawal: the cake is carried towards the chosen plate (observable robot progress)
        tcp = ep.tcp()
        if withdraw_tick is None and strength > 0.95 and detector(ep).i2_cake_moves_to(plate, prev_tcp):
            withdraw_tick = tick
            ep.event('human_withdraw_after_robot_direction')
            ep.event('human_cue', cue='cake_moves_to_plate')
        prev_tcp = tcp
        phase = 'point'
        if withdraw_tick is not None:
            fade = smooth((tick - withdraw_tick) * DT / 0.8)
            palm = palm * (1 - fade) + home * fade
            strength *= 1 - fade
            phase = 'withdraw' if fade < 1 else 'done'
        elif out <= 0.001:
            phase = 'idle'
        yield {
            'palm': palm,
            'point_at': plate if strength > 0.001 else None,
            'shape': 'point',
            'shape_from': 'relaxed',
            'progress': strength,
            'aim_blend': strength,
            'phase': phase,
        }


def human_done(ep):
    return ep.human_phase == 'done'


def check(ep, info):
    """Evaluator-only: the cake ended on the plate the person chose."""
    cake = ep.pos('cake')
    ok = bool(np.all(np.abs(cake[:2] - plates(ep)[info['plate']][:2]) < [0.035, 0.03]))
    return ok, None if ok else 'wrong_plate'
