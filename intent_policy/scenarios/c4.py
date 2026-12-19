"""C4 — the person holds an upturned palm at one of three sockets (random order), receives the matching part from
the robot and installs it (Collaborator)."""

import numpy as np

from intent_policy.scenarios.layout import make
from intent_policy.shared import layout_variation as lv
from intent_policy.shared.episode import hold, move
from intent_policy.shared.events import detector
from intent_policy.shared.sim_env import DT, STATION

TASK, MAX_TICKS = 'C4', 1400
SOCKETS = {i: np.array([x, -0.06]) for i, x in enumerate((0.16, 0.28, 0.40))}  # 55/QĐ-DL: 6 cm nearer the robot (reach)
PART_Y = 0.12  # 55/QĐ-DL: parts away from the robot body (were at y 0.20)
PALM_DZ = 0.09  # upturned palm above the socket
PART_ON_PALM = 0.054  # part centre above the palm centre when resting on the palm support
IN_HAND = np.array([0.0, 0.03, 0.0])
SEATED_Z = 0.62 + 0.006 + 0.023 + 0.001  # part centre resting on the socket disk
COLLAR_R = 0.022  # inner radius of the socket collar (part radius 0.018)
HOLD_EXTRA = 0.01  # part held this much lower in the turned hand: its top clears the palm
# 58/QĐ-DL change of mind (01/KH-DL step 3; commit = the robot grips the part). The person holds the palm at socket A
# for h s (its own clock + seed, independent of the robot), then moves it to socket B. Nominal preview 17/11:
# palm stops at A -> forecast choice +0.15-0.30 s, observed choice +0.25-0.50 s, robot grip +1.75-2.65 s,
# part on the palm >= +4.2 s. before: h ~ U(0.6, 1.2) (both modes chose A, nobody gripped);
# after: h ~ U(2.95, 3.6) (latest grip + 0.3 s, before the earliest handover).
VARIANTS = ('nominal', 'switch_before_commit', 'switch_after_commit')
SWITCH_HOLD_S = {'switch_before_commit': (0.6, 1.2), 'switch_after_commit': (2.95, 3.6)}


PREP_XY = (0.28, 0.12)  # robot waiting point over the part row (c4_expert)
PART_GAP_EXTRA_M = 0.01  # variation v2 only: part row this much farther from the sockets (layout())


def layout(seed, scene):
    """Nominal C4 layout, or its 75/QĐ-DL variation v2 (TTr-DL-11): the socket row (with the robot's waiting point)
    shifted / turned / spaced and mirrored about the person's midline (mirror: socket 0 and part 0 stand on the right,
    indices and checks follow); each part straight behind its socket (clearance and reach rules below); the fixed assembly block moves with the middle socket
    (not turned: the 8-fold collars are symmetric, the base tray keeps >= 1 cm round every socket at the extreme draw);
    the person's spot moved."""
    lay = {
        'sockets': {i: s.tolist() for i, s in SOCKETS.items()},
        'parts': {i: [float(s[0]), PART_Y] for i, s in SOCKETS.items()},
        'prep': list(PREP_XY),
        'vspec': None,
    }
    if not lv.enabled():
        return lay
    vs = lv.for_task(lv.spec(seed), 'C4')
    mid = float(scene['human']['stand_xy'][0])
    idx = sorted(SOCKETS)
    P = np.array([lay['sockets'][i] for i in idx] + [lay['parts'][i] for i in idx])
    c = P.mean(0)
    Q = lv.vary(P, vs, mid, centre=c)
    # each part straight behind its socket, 1 cm farther than nominal (not turned with the row): measured 28/11 (seed
    # 400005, nominal layout, natural person) the offered fingers come 0.040 m from the gripper picking the part = the
    # expert wait distance expert_keep_clear_m 0.04, zero margin; a turned row (x offset 2.5 cm) or a palm 1-3 mm nearer
    # deadlocked 5/6 seeds (robot_holds_for_human at 0.030-0.031 m, person waits for the part)
    gap = PART_Y - SOCKETS[1][1] + PART_GAP_EXTRA_M
    # robot reach: the part is handed over (and the gripper retreats straight up to handover_z_m) over the palm 2 cm in front
    # of the socket; seed 400000 (socket 0 at y -0.094, palm -0.125) stalled on that retreat (TCP 0.478 m from the base,
    # station robot_reach_m 0.47). The whole cluster moves towards the robot until no socket is farther from the base than
    # the farthest nominal one (0.414 m)
    base = np.asarray(STATION['robot_base_xy'], float)
    r_nom = max(float(np.linalg.norm(s - base)) for s in SOCKETS.values())
    dy = max(
        [0.0] + [float(base[1] - np.sqrt(max(r_nom**2 - (q[0] - base[0]) ** 2, 0.0)) - q[1]) for q in Q[: len(idx)]]
    )
    Q = Q + [0.0, dy]
    lay.update(
        sockets={i: Q[k].tolist() for k, i in enumerate(idx)},
        parts={i: [Q[k][0], Q[k][1] + gap] for k, i in enumerate(idx)},
        prep=(lv.vary(np.array([PREP_XY]), vs, mid, centre=c)[0] + [0.0, dy]).tolist(),
        reach_dy=dy,
        vspec=vs,
    )
    scene['human']['stand_xy'] = [
        scene['human']['stand_xy'][0] + vs['stand'][0],
        scene['human']['stand_xy'][1] + vs['stand'][1],
    ]
    return lay


def sockets_of(ep):
    """{i: socket xy} of this episode (75/QĐ-DL variation v2), else SOCKETS."""
    lay = getattr(ep, 'layout', None) or {}
    if lay.get('vspec') is None:
        return SOCKETS
    return {int(i): np.asarray(s, float) for i, s in lay['sockets'].items()}


def build(seed, variant='nominal'):
    scene, positions, xml = make(TASK)
    scene['human']['stand_xy'] = [0.30, -0.56]
    lay = layout(seed, scene)
    scene['layout'] = lay  # every Episode reads it from the scene (75/QĐ-DL)
    sockets = {i: np.asarray(s, float) for i, s in lay['sockets'].items()} if lay['vspec'] is not None else SOCKETS
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    for i, s in sockets.items():
        positions[f'part{i}'] = (
            (s[0], PART_Y, positions[f'part{i}'][2])
            if lay['vspec'] is None
            else (lay['parts'][i][0], lay['parts'][i][1], positions[f'part{i}'][2])
        )
        # sockets are fixed to the table (55/QĐ-DL: the free disks sank and let the parts slide off)
        body = root.find(f"./worldbody/body[@name='socket{i}']")
        geom = body.find('geom')
        color = geom.get('rgba')
        root.find('worldbody').remove(body)
        positions.pop(f'socket{i}', None)
        ET.SubElement(
            root.find('worldbody'),
            'geom',
            name=f'decor_socket{i}',
            type='cylinder',
            size='.022 .003',
            pos=f'{s[0]} {s[1]} .623',
            rgba=color or '0.5 0.5 0.5 1',
            contype='1',
            conaffinity='1',
        )
        # 56/QĐ-DL: a 1.4 cm collar (4 mm clearance) so a seated part stays in its socket (a flat disk let it tip and roll)
        for k in range(8):
            a = np.pi * k / 4
            r = COLLAR_R + 0.003
            ET.SubElement(
                root.find('worldbody'),
                'geom',
                name=f'decor_socket{i}_collar{k}',
                type='box',
                size='.003 .0095 .007',
                pos=f'{s[0] + r * np.cos(a):.4f} {s[1] + r * np.sin(a):.4f} .633',
                euler=f'0 0 {a:.4f}',
                rgba=color or '0.5 0.5 0.5 1',
                contype='1',
                conaffinity='1',
            )
    # 57/QĐ-DL: tray, socket disks and collars form one fixed block centred on the socket row (the tray stayed at
    # y -0.12 when 55/QĐ-DL moved the sockets to y -0.06, so they sat on its edge)
    world = root.find('worldbody')
    block = ET.SubElement(world, 'body', name='assembly_block', pos=f'{sockets[1][0]} {sockets[1][1]} 0')
    tray_y = -0.12
    for g in list(world.findall('geom')):
        name = g.get('name', '')
        if name.startswith(('decor_assembly_base_', 'decor_socket')):
            p = np.fromstring(g.get('pos'), sep=' ')
            if name.startswith('decor_assembly_base_'):  # base tray: centred on the middle socket
                p[1] += SOCKETS[1][1] - tray_y
                p[:2] -= SOCKETS[1]
            else:
                p[:2] -= sockets[1]
            g.set('pos', ' '.join(f'{v:.5f}' for v in p))
            world.remove(g)
            block.append(g)
    for eq in list(root.find('equality') if root.find('equality') is not None else []):
        if 'socket' in (eq.get('name', '') + eq.get('body1', '') + eq.get('body2', '')):
            root.find('equality').remove(eq)
    xml = ET.tostring(root, encoding='unicode')
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(3)]
    info = {'order': order, 'variant': variant, 'layout': lay}
    if variant != 'nominal':
        turn = int(rng.integers(0, 2))  # the switch happens at turn 1 or 2 (seed)
        b = int(rng.choice([i for i in order[turn + 1 :]]))
        lo, hi = SWITCH_HOLD_S[variant]
        info.update({'switch_turn': turn, 'A': order[turn], 'B': b, 'hold_s': float(rng.uniform(lo, hi))})
        # after the switch: B now, then A, then the rest
        info['order'] = order[:turn] + [b, order[turn]] + [i for i in order[turn + 1 :] if i != b]
    return scene, positions, xml, info


def human(ep, info):
    det = detector(ep)
    home = ep.human.hanging_palm(ep.human.active)
    cur = home
    if getattr(ep, 'vspec', None):  # 75/QĐ-DL: start rest (the script used to move at t = 0)
        yield from hold(home, DT, phase='idle')
    sockets = sockets_of(ep)
    vs = (info.get('layout') or {}).get('vspec')
    placer = lv.Placer(vs) if vs else None
    recv_at = lambda k: np.array([sockets[k][0], sockets[k][1] - 0.02, 0.62 + PALM_DZ])
    for turn, i in enumerate(info['order']):
        s = sockets[i]
        recv = recv_at(i)
        if placer is not None:  # 75/QĐ-DL: the palm is never offered at exactly the same point; never nearer the
            d = placer.offset()[0]  # robot than nominal (fingers vs the picking gripper, see layout())
            recv[:2] += [d[0], min(d[1], 0.0)]
        if info.get('switch_turn') == turn:
            # change of mind: palm up at A first, hold h s, then move the open palm to B (= i)
            a = recv_at(info['A'])
            for f in move(cur, a, 1.4, lift=0.05, shape='offer', shape_from='relaxed', phase=f'reach_{info["A"]}'):
                yield {**f, 'palm_up': f['progress']}
            ep.event('palm_up', socket=info['A'])
            yield from hold(a, info['hold_s'], shape='offer', palm_up=1.0, phase=f'wait_part_{info["A"]}')
            ep.event('human_intention_change', socket_from=info['A'], socket_to=i, robot_holds=ep.attached_name())
            for f in move(a, recv, 0.9, lift=0.03, shape='offer', phase=f'reach_{i}'):
                yield {**f, 'palm_up': 1.0}
        else:
            for f in move(cur, recv, 1.4, lift=0.05, shape='offer', shape_from='relaxed', phase=f'reach_{i}'):
                yield {**f, 'palm_up': f['progress']}
        ep.event('palm_up', socket=i)
        part = f'part{i}'
        # 09/QĐ-KT: the person closes the hand once it SEES / feels the part resting on its palm (events.yaml C4
        # part_on_palm); the grasp is the person's action (it used to be done by the expert). 1.2 (15/QĐ-KT A2): the
        # robot may still hold it (i) or have let go of it onto the palm (ii); the log says which.
        yield from hold(
            recv,
            until=det.until(
                'part_on_palm', lambda: det.c4_part_on_palm(i, ep.pose['palm']), detail=lambda: det.c4_path(i), socket=i
            ),
            shape='offer',
            palm_up=1.0,
            phase=f'wait_part_{i}',
        )
        ep.human_grasp(part)
        for f in move(recv, recv, 0.4, shape='grasp', shape_from='offer', phase=f'grip_{i}'):
            yield {**f, 'palm_up': 1.0}
        # Keep the actual handover transform; teleporting into the fingers caused an impulse.
        ep.event('human_holds_part', part=part)
        yield from hold(
            recv,
            until=det.until('robot_clear', lambda: det.c4_robot_clear(recv), socket=i),
            shape='grasp',
            palm_up=1.0,
            phase=f'wait_robot_clear_{i}',
        )
        # 56/QĐ-DL: the wrist turns palm-down carrying the part round the thumb side (pronation), so it ends under
        # the palm; it used to stay above the turned hand, which then had to go into the table to seat it and
        # knocked it off when lifting.
        offset0 = ep.pos(part) - np.asarray(ep.pose['palm'])
        turned = lambda p: (
            (1.0 + HOLD_EXTRA * p / np.linalg.norm(offset0))
            * np.array(
                [
                    offset0[0] * np.cos(np.pi * p) - offset0[2] * np.sin(np.pi * p),
                    offset0[1],
                    offset0[0] * np.sin(np.pi * p) + offset0[2] * np.cos(np.pi * p),
                ]
            )
        )
        offset = turned(1.0)
        down = np.array([s[0], s[1], SEATED_Z + 0.002]) - offset
        above = down + [0, 0, 0.08]
        for f in move(recv, above, 0.9, shape='grasp', phase=f'to_socket_{i}'):
            ep.set_human_hold_offset(part, turned(f['progress']))
            yield {**f, 'palm_up': 1.0 - f['progress']}
        yield from move(above, down, 0.6, shape='grasp', phase=f'insert_{i}')
        # closed-loop set-down onto the socket (observable part position), then release
        goal = np.array([s[0], s[1], SEATED_Z])
        cmd = np.array(down, float)
        for _ in range(16):
            err = goal - ep.pos(part)
            if np.linalg.norm(err) < 0.004:
                break
            cmd = cmd + np.clip(err, -0.008, 0.008)
            yield {'palm': cmd, 'shape': 'grasp', 'phase': f'insert_{i}'}
        down = cmd
        ep.human_release(part)
        ep.event('install_complete', socket=i)
        # open the hand flat in place over the seated part (relaxed fingers droop into it and dragged it off),
        # lift straight up, then relax
        yield from move(down, down, 0.3, shape='offer', shape_from='grasp', phase=f'release_{i}')
        yield from move(down, down + [0, 0, 0.06], 0.4, shape='offer', phase=f'release_{i}')
        yield from move(
            down + [0, 0, 0.06], above + [0, 0, 0.04], 0.3, shape='relaxed', shape_from='offer', phase=f'release_{i}'
        )
        cur = above + [0, 0, 0.04]
    yield from move(cur, home, 0.9, lift=0.04, phase='rest')
    yield from hold(home, 1.0, phase='done')


def human_done(ep):
    return ep.human_phase == 'done'


def check(ep, info):
    """Evaluator only, after c4_expert.success() (parts seated in their sockets, robot holding nothing). 15/QĐ-KT A5:
    C4 is complete only if the PERSON took every part (ep.human_grasp, the shared grasp: a weld that needs the hand
    within HUMAN_GRASP_GAP_M of the part) and let it go into its socket. A part the robot seated itself does not count."""
    taken = {e.get('object') for e in ep.events if e.get('event') == 'human_grasp'}
    for i in sorted(SOCKETS):
        part = f'part{i}'
        if part not in taken:
            return False, 'part_not_taken_by_person'
        if part in ep.held_by_human:
            return False, 'part_still_in_hand'
    return True, None
