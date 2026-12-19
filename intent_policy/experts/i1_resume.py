"""I1 expert that RESUMES from a mid-episode state (DAgger takeover).
Inspects which coasters already have a cup seated, preserves `ep.coaster_down`,
handles an already-held cup (with `ep.place_offset`) or an already-placed coaster
without deadlocking on `hand_speed > 0.05`, and finishes all remaining rounds.
"""

import numpy as np

from intent_policy.experts.i1_expert import FOLLOW_Z, PLACE_PRE_DZ
from intent_policy.experts.i1_expert import Expert as I1Expert
from intent_policy.scenarios.i1 import COASTER_T, CUPS
from intent_policy.shared.sim_env import GRASP_DZ, GRIP_CLOSED, TRAVEL_Z

SEAT_R_M = 0.02  # cups_on(): a cup counts as seated within 2 cm of the coaster centre
COASTER_R_M = 0.045  # configs/scene/common.yaml coaster cylinder radius
UPRIGHT_COS = np.cos(np.radians(20.0))  # cup axis within 20 deg of vertical = standing


class Expert(I1Expert):
    def _upright(self, c):
        ep = self.ep
        return float(ep.d.xmat[ep.m.body(c).id].reshape(3, 3)[2, 2]) > UPRIGHT_COS

    def _cup_on_coaster(self, r):
        ep = self.ep
        co = ep.pos(f'coaster{2 - r}')
        for c in CUPS:
            if c == ep.attached_name():
                continue
            p = ep.pos(c)
            if np.linalg.norm(p[:2] - co[:2]) < 0.02 and abs(p[2] - (co[2] + COASTER_T / 2 + 0.037 + 0.008)) < 0.01:
                return c
        return None

    def run(self):
        ep = self.ep
        if not hasattr(ep, 'coaster_down') or len(ep.coaster_down) != 3:
            ep.coaster_down = [False] * 3
        done_rounds = {}
        for r in range(3):
            c = self._cup_on_coaster(r)
            if c is not None:
                done_rounds[r] = c
        used_cups = set(done_rounds.values())
        remaining = [c for c in CUPS if c not in used_cups]
        if any(ep.pos(c)[2] < 0.50 for c in remaining):
            raise RuntimeError('i1_resume: remaining cup fell off table')
        # 49/QĐ-HL (04/12/2026): a cup the policy knocked over cannot be stood up again by this gripper (seed 300004: the
        # lying cup rolled under the next coaster, the cup placed there fell off the table); reject the episode.
        if any(c != ep.attached_name() and not self._upright(c) for c in CUPS):
            raise RuntimeError('i1_resume: a cup is tipped over')
        # 49/QĐ-HL: a cup the policy left on a placed coaster but off its centre (2 cm success radius < d < coaster radius;
        # seed 300005: 2.6 cm, the next cup then stalled against it). Correct action from this state: re-seat it.
        if ep.attached_name() is None:
            for r in range(3):
                co = f'coaster{2 - r}'
                if r in done_rounds or not ep.coaster_down[r] or co in ep.held_by_human:
                    continue
                cxy = ep.pos(co)[:2]
                near = [c for c in remaining if SEAT_R_M <= np.linalg.norm(ep.pos(c)[:2] - cxy) < COASTER_R_M]
                if not near:
                    continue
                cup = near[0]
                ok = yield from ep.pick(cup)
                if not ok:
                    raise RuntimeError(f'i1_resume: re-seat grasp of {cup} failed')
                seat = lambda: np.r_[ep.pos(co)[:2], ep.pos(co)[2] + COASTER_T / 2 + 0.037 + 0.008 + GRASP_DZ]
                yield from ep.goto(lambda: np.r_[seat()[:2], TRAVEL_Z], 'move', GRIP_CLOSED)
                yield from ep.goto(seat, 'lower', GRIP_CLOSED)
                yield from ep.open_gripper()
                ep.event('cup_on_coaster', round=r, cup=cup, reseated=True)
                yield from ep.goto(lambda: np.r_[seat()[:2], TRAVEL_Z], 'retreat')
                done_rounds[r] = cup
                remaining.remove(cup)

        for r in range(3):
            if r in done_rounds:
                continue
            co = f'coaster{2 - r}'
            held = ep.attached_name()
            if held is not None:
                if held not in remaining:
                    raise RuntimeError(f'i1_resume: unexpected held object {held}')
                cup = held
                remaining.remove(cup)
                po = np.asarray(getattr(ep, 'place_offset', (0.0, 0.0, 0.0)), float)
                if ep.tcp()[2] < FOLLOW_Z - 0.01:
                    yield from ep.goto(np.r_[ep.tcp()[:2], FOLLOW_Z], 'resume_lift', GRIP_CLOSED)
            else:
                po = np.zeros(3)
                ep.place_offset = (0.0, 0.0, 0.0)
                if ep.tcp()[2] < TRAVEL_Z - 0.01:
                    yield from ep.goto(np.r_[ep.tcp()[:2], TRAVEL_Z], 'resume_lift')
                cup = min(remaining, key=lambda c: np.linalg.norm(ep.pos(c)[:2] - ep.tcp()[:2]))
                remaining.remove(cup)
                yield from ep.goto(np.r_[ep.pos(cup)[:2], TRAVEL_Z], 'approach')
                ep.event('robot_prepared', cup=cup)
                coaster_moved = bool(ep.coaster_down[r]) or float(np.linalg.norm(ep.pos(co) - ep.initial[co])) > 0.01
                if not coaster_moved:
                    yield from ep.wait(
                        lambda: (
                            ep.hand_speed > 0.05
                            or bool(ep.coaster_down[r])
                            or float(np.linalg.norm(ep.pos(co) - ep.initial[co])) > 0.01
                        ),
                        'wait_hand_motion',
                    )
                    ep.event('hand_motion_observed', round=r)
                yield from ep.pick(cup)
                yield from ep.goto(np.r_[ep.tcp()[:2], FOLLOW_Z], 'lift', GRIP_CLOSED)
                ep.event('robot_holds_cup', cup=cup)

            if not ep.coaster_down[r]:
                if self.forecast_mode:
                    yield from self.prepare(r, co)
                else:
                    while not ep.coaster_down[r]:
                        yield ep.hold(GRIP_CLOSED)
            target = lambda: ep.pos(co)
            while np.linalg.norm(np.asarray(ep.pose['palm'])[:2] - target()[:2]) <= 0.15:
                goal = (
                    ep.tcp()
                    if not self.forecast_mode
                    else self.ready_point(
                        target(), target()[2] + COASTER_T / 2 + 0.037 + 0.008 + GRASP_DZ + PLACE_PRE_DZ
                    )
                )
                yield self.plan.follow_step(goal, 'wait_hand_clear', GRIP_CLOSED)
            ep.event('hand_clear', round=r)
            place_z = target()[2] + COASTER_T / 2 + 0.037 + 0.008 + GRASP_DZ + po[2]
            if self.forecast_mode:
                yield from ep.goto(lambda: np.r_[target()[:2] + po[:2], place_z + PLACE_PRE_DZ], 'move', GRIP_CLOSED)
            else:
                yield from ep.goto(lambda: np.r_[target()[:2] + po[:2], TRAVEL_Z], 'move', GRIP_CLOSED)
            yield from ep.goto(lambda: np.r_[target()[:2] + po[:2], place_z], 'lower', GRIP_CLOSED)
            yield from ep.open_gripper()
            ep.event('cup_on_coaster', round=r, cup=cup)
            ep.place_offset = (0.0, 0.0, 0.0)
            yield from ep.goto(lambda: np.r_[target()[:2] + po[:2], TRAVEL_Z], 'retreat')
        yield from ep.goto(np.array([0.28, 0.05, 0.82]), 'home')
        ep.phase = 'done'
