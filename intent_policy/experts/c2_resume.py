"""C2 expert that RESUMES from a mid-episode state (40/QĐ-HL DAgger takeover; the policy has the cloth in the gripper and dust is
left). Same building blocks as `c2_expert.Expert.run` steps 2-3 (wipe under the lifted object at the expert's wipe height, give the
brush back); the original expert is untouched. Objects whose dust is already gone count as wiped."""

import numpy as np

from intent_policy.experts.c2_expert import Expert as C2Expert
from intent_policy.experts.c2_expert import layout_of
from intent_policy.scenarios.c2 import BRISTLE_HALF, HANDOVER, ROBOT_GRIP_OFF, SHELF_FLOOR
from intent_policy.shared.episode import dirt_geoms, marks_left
from intent_policy.shared.sim_env import GRASP_DZ, GRIP_CLOSED


def marks_left_by_object(ep):
    """Dust marks still visible per object (owner = nearest spot, as events.c2_area_clean)."""
    sp = [(o, np.asarray(q)) for o, qq in layout_of(ep)[0].items() for q in qq]  # 75/QĐ-DL: this episode's spots
    left = {'cup': 0, 'clock': 0}
    for g in dirt_geoms(ep.m):
        if ep.m.geom_rgba[g, 3] > 0:
            left[min(sp, key=lambda os: np.linalg.norm(ep.m.geom_pos[g, :2] - os[1]))[0]] += 1
    return left


class Expert(C2Expert):
    MAX_YAW_DEG, MAX_TILT_DEG = 25.0, 20.0  # beyond these the fixed-yaw pinch misses the 1.6 cm handle

    def pick_dropped(self):
        ep = self.ep
        bid = ep.m.body('cloth').id
        R = ep.d.xmat[bid].reshape(3, 3)
        tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        # handle direction now vs the expert's grasp direction (ROBOT_GRIP_OFF, brush on its stand)
        v = ep.d.geom_xpos[ep.m.geom('cloth_handle').id][:2] - ep.pos('cloth')[:2]
        g = np.asarray(ROBOT_GRIP_OFF, float)
        dyaw = np.degrees(np.arctan2(g[0] * v[1] - g[1] * v[0], g @ v))
        ep.event(
            'resume_pick_dropped',
            tilt_deg=round(float(tilt), 1),
            dyaw_deg=round(float(dyaw), 1),
            pos=np.round(ep.pos('cloth'), 3).tolist(),
        )
        if tilt > self.MAX_TILT_DEG or abs(dyaw) > self.MAX_YAW_DEG or ep.pos('cloth')[2] < 0.55:
            raise RuntimeError(f'c2_resume: dropped brush not pickable (tilt {tilt:.0f} deg, yaw {dyaw:.0f} deg)')
        tcp = ep.tcp()
        yield from ep.open_gripper()
        yield from ep.goto(np.r_[tcp[:2], max(tcp[2], 0.86)], 'resume_lift')

        # grasp point = the expert's pinch point on the handle (body frame (0, ROBOT_GRIP_OFF_y, 0): the handle lies along the
        # body y axis at the bristle height), taken through the brush's full 3D pose; seed 300001: 6 deg tilt put it 12 mm low
        def goal(h):
            Rb = ep.d.xmat[bid].reshape(3, 3)
            return ep.pos('cloth') + Rb @ np.array([0.0, float(ROBOT_GRIP_OFF[1]), 0.0]) + [0.0, 0.0, h]

        # across at 0.86 m first, then down (seed 300001: the slanted path from above the cup to the brush clipped the cup)
        yield from ep.goto(lambda: np.r_[goal(0.0)[:2], 0.86], 'approach', tol=0.01)
        yield from ep.goto(lambda: goal(0.06), 'approach')
        yield from ep.goto(lambda: goal(GRASP_DZ), 'descend', keep_clear=0.0)
        ok = yield from ep.close_on('cloth')
        if not ok:
            raise RuntimeError('c2_resume: re-grasp of the dropped brush failed')
        yield from ep.goto(np.r_[ep.tcp()[:2], 0.80], 'lift', GRIP_CLOSED)

    def place_on_stand(self):
        """50/QĐ-HL: brush back on its stand (the start pose, events.py C2 brush_on_stand: < 3 cm, < 2 cm high)."""
        ep = self.ep
        d = ep.tcp() - ep.pos('cloth')  # this grasp's TCP - brush offset: the brush, not the TCP, goes to the stand
        target = np.asarray(ep.initial['cloth'], float) + d
        # tol 2 cm on the transfer (seed 300001: the TCP stopped 1 cm above the waypoint and the move counted as stalled)
        yield from ep.goto(np.r_[target[:2], target[2] + 0.06], 'move', GRIP_CLOSED, tol=0.02)
        yield from ep.goto(target + [0.0, 0.0, 0.005], 'lower', GRIP_CLOSED, keep_clear=0.0, tol=0.008)
        yield from ep.open_gripper()
        ep.event('robot_release', object='cloth')
        yield from ep.goto(np.r_[target[:2], max(target[2] + 0.08, 0.80)], 'retreat')
        yield from ep.goto(np.array([0.25, 0.05, 0.82]), 'home')
        ep.phase = 'done'

    def run(self):
        ep = self.ep
        SPOTS, _, STANDBY, _ = layout_of(ep)  # 75/QĐ-DL (nominal constants when the variation is off)
        if ep.attached_name() != 'cloth':
            # 41/QĐ-HL: the policy never took the cloth (stalled at the handover; the person still offers it): run the full C2 expert,
            # whose first step is taking the cloth from the offering hand. A cloth that was dropped later (on the shelf) is not resumable.
            if ep.human_phase in ('offer_cloth', 'wait_robot_grip') and 'cloth' in ep.held_by_human:
                yield from C2Expert.run(self)
                return
            # 50/QĐ-HL (04/12/2026, user: "nếu làm rơi khăn thì expert có thể nhặt lại"): a brush the policy dropped is picked up
            # again from where it lies, at the handle (the expert's grasp point, ROBOT_GRIP_OFF turned with the brush yaw), then
            # the wiping goes on. Only a brush lying upright with its handle across the fixed finger axis can be pinched.
            if 'cloth' in ep.held_by_human:
                raise RuntimeError('c2_resume: the person holds the brush')
            yield from self.pick_dropped()
            ep.place_offset = None  # measured below from the new grasp
            if any(e['event'] == 'human_holds_cloth' for e in ep.events):
                # the person had taken the brush back and dropped it on the way to the stand: the robot puts it on the stand
                yield from self.place_on_stand()
                return
        left = marks_left_by_object(ep)
        self.wiped = {o: True for o in ('cup', 'clock') if left[o] == 0}
        po = getattr(
            ep, 'place_offset', None
        )  # (TCP - cloth) measured at the takeover: the policy holds the cloth differently from the expert
        if po is None and ep.attached_name() == 'cloth':
            d = ep.tcp() - ep.pos('cloth')
            po = (float(d[0]), float(d[1]), float(d[2]) - GRASP_DZ)
        off = np.array(po[:2]) if po is not None else np.array(ROBOT_GRIP_OFF, float)
        dz = float(po[2]) if po is not None else 0.0  # z part relative to the expert's own grasp (GRASP_DZ)
        tcp = ep.tcp()
        yield from ep.goto(np.r_[tcp[:2], 0.80], 'resume_lift', GRIP_CLOSED)  # leave the shelf area vertically first
        yield from ep.goto(STANDBY, 'retreat', GRIP_CLOSED)  # clear to robot side before wiping / returning
        while len(self.wiped) < 2:

            def lifted():
                for o in ('cup', 'clock'):
                    if o not in self.wiped and ep.pos(o)[2] > ep.initial[o][2] + 0.07:
                        return o
                return None

            yield from ep.wait(lambda: lifted() is not None, 'wait_lift', GRIP_CLOSED)
            obj = lifted()
            spots = [np.array(s) for s in SPOTS[obj]]

            def hand_clear():
                w = ep.wrist()
                return w[2] > 0.85 and all(np.linalg.norm(w[:2] - s) > 0.12 for s in spots)

            yield from ep.wait(hand_clear, 'wait_hand_clear', GRIP_CLOSED)
            ep.event('wipe_start', object=obj)
            wipe_z = SHELF_FLOOR + BRISTLE_HALF[2] + GRASP_DZ + 0.001 + dz
            yield from ep.goto(np.r_[spots[0] + off, 0.74], 'move', GRIP_CLOSED)
            yield from ep.goto(np.r_[spots[0] + off, wipe_z], 'wipe_lower', GRIP_CLOSED)
            ends = [spots[0] + [-0.015, 0.0], spots[-1] + [0.015, 0.0]]
            for attempt in range(
                3
            ):  # repeat the sweep until this object's dust is gone (the person keeps the object lifted until then)
                for s in [ends[0]] + spots + [ends[1]] + spots[::-1][1:] + [ends[0]]:
                    for cmd in ep.goto(np.r_[s + off, wipe_z], 'wipe', GRIP_CLOSED, tol=0.012):
                        yield cmd
                if marks_left_by_object(ep)[obj] == 0:
                    break
            self.wiped[obj] = True
            ep.event('wipe_end', object=obj, marks_left=marks_left(ep))
            yield from ep.goto(np.r_[spots[-1] + off, 0.74], 'lift', GRIP_CLOSED)
            yield from ep.goto(STANDBY, 'retreat', GRIP_CLOSED)
        yield from ep.wait(
            lambda: (
                ep.human_phase in ('rest', 'wait_cloth')
                and ep.pos('clock')[2] < ep.initial['clock'][2] + 0.02
                and ep.pos('cup')[2] < ep.initial['cup'][2] + 0.02
            ),
            'wait_objects_back',
            GRIP_CLOSED,
        )
        yield from ep.goto(HANDOVER + [*off, GRASP_DZ + 0.06 + dz], 'move', GRIP_CLOSED)
        yield from ep.goto(HANDOVER + [*off, GRASP_DZ + dz], 'present_cloth', GRIP_CLOSED, keep_clear=0.0)
        yield from ep.wait(
            lambda: 'cloth' in ep.held_by_human and ep.human_phase == 'wait_robot_release', 'present_cloth', GRIP_CLOSED
        )
        yield from ep.open_gripper()
        ep.event('return_handover')
        yield from ep.goto(HANDOVER + [0, 0.10, GRASP_DZ + 0.06], 'retreat', keep_clear=0.0)
        yield from ep.goto(np.array([0.25, 0.05, 0.82]), 'home')
        ep.phase = 'done'
