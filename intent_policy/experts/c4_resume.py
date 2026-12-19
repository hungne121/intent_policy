"""C4 expert that RESUMES from a mid-episode state (DAgger takeover).
Reads observable installed-part state (`done`) and whether the robot is currently
holding a part (with `ep.place_offset` measured at takeover), finishes or puts back
any held part, and completes all remaining sockets with the standard C4Expert logic.
"""

import numpy as np

from intent_policy.experts.c4_expert import Expert as C4Expert
from intent_policy.scenarios.c4 import PART_ON_PALM
from intent_policy.shared.sim_env import GRASP_DZ, GRIP_CLOSED, STATION, TRAVEL_Z


class Expert(C4Expert):
    def _done_sockets(self):
        ep = self.ep
        return {
            i
            for i in range(3)
            if np.linalg.norm(ep.pos(f'part{i}')[:2] - self.sockets[i]) < 0.03
            and ep.pos(f'part{i}')[2] < 0.67
            and f'part{i}' not in ep.held_by_human
            and ep.attached_name() != f'part{i}'
        }

    def _finish_held(self, k, done):
        ep = self.ep
        part = f'part{k}'
        po = np.asarray(getattr(ep, 'place_offset', (0.0, 0.0, 0.0)), float)
        if part in ep.held_by_human:
            yield from ep.open_gripper()
            ep.place_offset = (0.0, 0.0, 0.0)
            retreat = np.r_[ep.tcp()[:2], STATION['task_tuning']['C4']['handover_z_m']]
            yield from ep.goto(retreat, 'retreat', keep_clear=0.0)
            return True
        if ep.tcp()[2] < TRAVEL_Z - 0.01:
            yield from ep.goto(np.r_[ep.tcp()[:2], TRAVEL_Z], 'resume_lift', GRIP_CLOSED)
        obs_sock = self.observed_socket(done)
        if obs_sock == k:
            self.closest = np.inf
            lost = lambda: self.leaving(k)
            palm = lambda: ep.pose['palm']
            yield from ep.goto(
                lambda: np.r_[palm()[:2] + po[:2], palm()[2] + PART_ON_PALM + GRASP_DZ + 0.04 + po[2]],
                'move',
                GRIP_CLOSED,
                keep_clear=0.0,
                until=lost,
            )
            if lost():
                yield from self._put_back(part, po)
                return False
            taken = lambda: part in ep.held_by_human
            yield from ep.goto(
                lambda: np.r_[palm()[:2] + po[:2], palm()[2] + PART_ON_PALM + GRASP_DZ + po[2]],
                'lower',
                GRIP_CLOSED,
                keep_clear=0.0,
                until=lambda: taken() or lost(),
            )
            if not taken() and lost():
                yield from self._put_back(part, po)
                return False
            yield from ep.wait(taken, 'wait_human_grasp', GRIP_CLOSED, timeout=40)
            yield from ep.open_gripper()
            ep.event('handover_complete', socket=k)
            ep.place_offset = (0.0, 0.0, 0.0)
            retreat = np.r_[ep.tcp()[:2], STATION['task_tuning']['C4']['handover_z_m']]
            yield from ep.goto(retreat, 'retreat', keep_clear=0.0)
            return True
        yield from self._put_back(part, po)
        return False

    def _put_back(self, part, po):
        ep = self.ep
        dst = np.r_[ep.initial[part][:2] + po[:2], ep.initial[part][2] + GRASP_DZ + po[2]]
        yield from ep.place(dst)
        ep.place_offset = (0.0, 0.0, 0.0)
        ep.event('part_put_back', part=part)

    def serve(self, target, done):
        """Same as C4Expert.serve, except if the policy dropped `part` near the waiting palm,
        re-picking it needs keep_clear=0. so lift does not deadlock on robot_holds_for_human."""
        ep = self.ep
        part = f'part{target}'
        near_palm = (
            ep.pose is not None and float(np.linalg.norm(ep.pos(part)[:2] - np.asarray(ep.pose['palm'])[:2])) < 0.15
        )
        if not near_palm:
            return (yield from super().serve(target, done))
        self.closest = np.inf
        lost = lambda: self.leaving(target)
        xy = ep.pos(part)[:2]
        yield from ep.goto(np.r_[xy, TRAVEL_Z], 'approach', keep_clear=0.0, until=lost)
        if lost():
            return (yield from self.drop_choice(target))
        yield from ep.goto(np.r_[ep.pos(part)[:2], ep.pos(part)[2] + GRASP_DZ], 'descend', keep_clear=0.0, until=lost)
        if lost():
            return (yield from self.drop_choice(target))
        ok = yield from ep.close_on(part)
        if not ok:
            ep.event('pick_failed', socket=target)
            return None
        yield from ep.goto(np.r_[xy, TRAVEL_Z], 'lift', GRIP_CLOSED, keep_clear=0.0)
        if lost():
            return (yield from self.drop_choice(target))
        ep.event('robot_ready', socket=target)
        palm = lambda: ep.pose['palm']
        yield from ep.goto(
            lambda: np.r_[palm()[:2], palm()[2] + PART_ON_PALM + GRASP_DZ + 0.04],
            'move',
            GRIP_CLOSED,
            keep_clear=0.0,
            until=lost,
        )
        if lost():
            return (yield from self.drop_choice(target))
        taken = lambda: part in ep.held_by_human
        yield from ep.goto(
            lambda: np.r_[palm()[:2], palm()[2] + PART_ON_PALM + GRASP_DZ],
            'lower',
            GRIP_CLOSED,
            keep_clear=0.0,
            until=lambda: taken() or lost(),
        )
        if not taken() and lost():
            return (yield from self.drop_choice(target))
        yield from ep.wait(taken, 'wait_human_grasp', GRIP_CLOSED, timeout=40)
        if not taken():
            ep.event('human_grasp_timeout', socket=target)
        yield from ep.open_gripper()
        ep.event('handover_complete', socket=target)
        retreat = np.r_[ep.tcp()[:2], STATION['task_tuning']['C4']['handover_z_m']]
        yield from ep.goto(retreat, 'retreat', keep_clear=0.0)
        return True

    def run(self):
        ep = self.ep
        done = self._done_sockets()
        held = ep.attached_name()
        if held is not None:
            if not held.startswith('part'):
                raise RuntimeError(f'c4_resume: unexpected held object {held}')
            k = int(held[4:])
            ok = yield from self._finish_held(k, done)
            if ok:
                done.add(k)
        else:
            ep.place_offset = (0.0, 0.0, 0.0)
            if ep.tcp()[2] < TRAVEL_Z - 0.01:
                yield from ep.goto(np.r_[ep.tcp()[:2], TRAVEL_Z], 'resume_lift', keep_clear=0.0)
        while len(done) < 3:
            # If the human is currently installing a previously handed part, wait safely at prep_xy
            if any(f'part{i}' in ep.held_by_human for i in range(3)):
                yield from ep.goto(np.r_[self.prep_xy, TRAVEL_Z], 'prepare')
                yield from ep.wait(lambda: not any(f'part{i}' in ep.held_by_human for i in range(3)), 'wait_install')
                done |= self._done_sockets()
                if len(done) >= 3:
                    break
            target = yield from self.choose(done)
            ok = yield from self.serve(target, done)
            if ok is None:
                return
            if ok:
                done.add(target)
                yield from ep.goto(np.r_[self.prep_xy, TRAVEL_Z], 'prepare')
            done |= self._done_sockets()
        ep.phase = 'done'
