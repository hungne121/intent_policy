"""C2 expert that RESUMES from a mid-episode state (40/QĐ-HL DAgger takeover; the policy has the cloth in the gripper and dust is
left). Same building blocks as `c2_expert.Expert.run` steps 2-3 (wipe under the lifted object at the expert's wipe height, give the
brush back); the original expert is untouched. Objects whose dust is already gone count as wiped."""
import numpy as np

from intent_policy.experts.c2_expert import Expert as C2Expert
from intent_policy.scenarios.c2 import ROBOT_GRIP_OFF, SPOTS, STANDBY, SHELF_FLOOR, BRISTLE_HALF, HANDOVER
from intent_policy.shared.sim_env import GRIP_CLOSED, GRASP_DZ
from intent_policy.shared.episode import marks_left, dirt_geoms


def marks_left_by_object(ep):
    """Dust marks still visible per object (owner = nearest spot, as events.c2_area_clean)."""
    sp = [(o, np.asarray(q)) for o, qq in SPOTS.items() for q in qq]
    left = {'cup': 0, 'clock': 0}
    for g in dirt_geoms(ep.m):
        if ep.m.geom_rgba[g, 3] > 0:
            left[min(sp, key=lambda os: np.linalg.norm(ep.m.geom_pos[g, :2] - os[1]))[0]] += 1
    return left


class Expert(C2Expert):
    def run(self):
        ep = self.ep
        if ep.attached_name() != 'cloth':
            raise RuntimeError('c2_resume needs the cloth in the gripper')
        left = marks_left_by_object(ep)
        self.wiped = {o: True for o in ('cup', 'clock') if left[o] == 0}
        po = getattr(ep, 'place_offset', None)          # (TCP - cloth) measured at the takeover: the policy holds the cloth differently from the expert
        off = np.array(po[:2]) if po is not None else np.array(ROBOT_GRIP_OFF, float)
        dz = float(po[2]) if po is not None else 0.0     # z part relative to the expert's own grasp (GRASP_DZ)
        tcp = ep.tcp()
        yield from ep.goto(np.r_[tcp[:2], .80], 'resume_lift', GRIP_CLOSED)            # leave the shelf area vertically first
        while len(self.wiped) < 2:
            def lifted():
                for o in ('cup', 'clock'):
                    if o not in self.wiped and ep.pos(o)[2] > ep.initial[o][2] + .07:
                        return o
                return None
            yield from ep.wait(lambda: lifted() is not None, 'wait_lift', GRIP_CLOSED)
            obj = lifted()
            spots = [np.array(s) for s in SPOTS[obj]]
            def hand_clear():
                w = ep.wrist()
                return w[2] > .85 and all(np.linalg.norm(w[:2] - s) > .12 for s in spots)
            yield from ep.wait(hand_clear, 'wait_hand_clear', GRIP_CLOSED)
            ep.event('wipe_start', object=obj)
            wipe_z = SHELF_FLOOR + BRISTLE_HALF[2] + GRASP_DZ + .001 + dz
            yield from ep.goto(np.r_[spots[0] + off, .74], 'move', GRIP_CLOSED)
            yield from ep.goto(np.r_[spots[0] + off, wipe_z], 'wipe_lower', GRIP_CLOSED)
            ends = [spots[0] + [-.015, 0.], spots[-1] + [.015, 0.]]
            for attempt in range(3):                      # repeat the sweep until this object's dust is gone (the person keeps the object lifted until then)
                for s in [ends[0]] + spots + [ends[1]] + spots[::-1][1:] + [ends[0]]:
                    for cmd in ep.goto(np.r_[s + off, wipe_z], 'wipe', GRIP_CLOSED, tol=.012):
                        yield cmd
                if marks_left_by_object(ep)[obj] == 0:
                    break
            self.wiped[obj] = True; ep.event('wipe_end', object=obj, marks_left=marks_left(ep))
            yield from ep.goto(np.r_[spots[-1] + off, .74], 'lift', GRIP_CLOSED)
            yield from ep.goto(STANDBY, 'retreat', GRIP_CLOSED)
        yield from ep.wait(lambda: ep.human_phase in ('rest', 'wait_cloth') and ep.pos('clock')[2] < ep.initial['clock'][2] + .02
                           and ep.pos('cup')[2] < ep.initial['cup'][2] + .02, 'wait_objects_back', GRIP_CLOSED)
        yield from ep.goto(HANDOVER + [*off, GRASP_DZ + .06 + dz], 'move', GRIP_CLOSED)
        yield from ep.goto(HANDOVER + [*off, GRASP_DZ + dz], 'present_cloth', GRIP_CLOSED, keep_clear=0.)
        yield from ep.wait(lambda: 'cloth' in ep.held_by_human and ep.human_phase == 'wait_robot_release', 'present_cloth', GRIP_CLOSED)
        yield from ep.open_gripper(); ep.event('return_handover')
        yield from ep.goto(HANDOVER + [0, .10, GRASP_DZ + .06], 'retreat', keep_clear=0.)
        yield from ep.goto(np.array([.25, .05, .82]), 'home')
        ep.phase = 'done'
