"""C1 expert that RESUMES from a mid-episode state (DAgger takeover).
Inspects which tray sides ('L', 'R') already have cloth + cup seated, finishes
replacing an already-held cup (with `ep.place_offset`), and completes any
remaining tray without deadlocking if the human already lifted the cloth.
"""

import numpy as np

from intent_policy.experts.c1_expert import Expert as C1Expert
from intent_policy.scenarios.c1 import CRUISE_Z, NEUTRAL
from intent_policy.shared.sim_env import GRIP_CLOSED, GRIP_OPEN, STATION


class Expert(C1Expert):
    def _done_cups(self):
        ep = self.ep
        done = []
        for s in ('L', 'R'):
            cup, cloth = 'cup' + s, 'cloth' + s
            if (
                ep.attached_name() != cup
                and np.linalg.norm(ep.pos(cloth)[:2] - ep.initial[cup][:2]) < 0.035
                and np.linalg.norm(ep.pos(cup)[:2] - ep.initial[cup][:2]) < 0.03
            ):
                done.append(cup)
        return done

    def _finish_cup(self, cup, po):
        ep = self.ep
        cloth = 'cloth' + cup[-1]
        xy = ep.initial[cup][:2]
        yield from ep.goto(np.array([xy[0], 0.08, 0.84]), 'lift', GRIP_CLOSED, tol=0.008)
        ep.phase = 'hold'
        prev = None
        while True:
            cp = ep.pos(cloth)
            placed = np.linalg.norm(cp[:2] - xy) < 0.035 and cp[2] < 0.65
            wd = float(np.linalg.norm(ep.wrist() - cp))
            hand_back = (
                np.linalg.norm(np.asarray(ep.pose['palm']) - ep.human.hanging_palm(ep.human.active)) < 0.045
                and ep.hand_speed < 0.04
                and wd > 0.19
            )
            f = self.plan.follow_point()
            withdraw = (
                f is not None and prev is not None and wd > prev + 0.0005 and float(np.linalg.norm(f - cp)) > wd + 0.008
            )
            prev = wd
            palm_clear = (
                np.linalg.norm(np.asarray(ep.pose['palm'])[:2] - xy)
                > STATION['task_tuning']['C1']['return_palm_clear_xy_m']
            )
            if placed and cloth not in ep.held_by_human and palm_clear and (hand_back or withdraw):
                ep.event(
                    'return_started',
                    cup=cup,
                    source='forecast_withdraw' if withdraw and not hand_back else 'hand_at_rest',
                )
                break
            yield ep.hold(GRIP_CLOSED)
        yield from ep.goto(np.r_[xy + po[:2], CRUISE_Z], 'return_above', GRIP_CLOSED, tol=0.020)
        yield from ep.wait(lambda: np.linalg.norm(ep.wrist() - ep.pos(cloth)) > 0.19, 'wait_hand_clear', GRIP_CLOSED)
        yield from ep.goto(np.r_[xy + po[:2], 0.696 + po[2]], 'replace', GRIP_CLOSED)
        yield from ep.open_gripper('release', ticks=12)
        ep.place_offset = (0.0, 0.0, 0.0)
        yield from ep.goto(np.r_[xy + po[:2], CRUISE_Z], 'retreat', GRIP_OPEN, tol=0.025)

    def run(self):
        ep = self.ep
        ep.keep_clear = 0.0
        done = self._done_cups()
        held = ep.attached_name()
        if held is not None:
            if held not in ('cupL', 'cupR'):
                raise RuntimeError(f'c1_resume: unexpected held object {held}')
            po = np.asarray(getattr(ep, 'place_offset', (0.0, 0.0, 0.0)), float)
            yield from self._finish_cup(held, po)
            done.append(held)
        else:
            ep.place_offset = (0.0, 0.0, 0.0)
            if ep.tcp()[2] < CRUISE_Z - 0.01:
                yield from ep.goto(np.r_[ep.tcp()[:2], CRUISE_Z], 'resume_lift')

        while len(done) < 2:
            available = [n for n in ('cupL', 'cupR') if n not in done]

            def lifted():
                return [
                    n
                    for n in available
                    if ep.pos('cloth' + n[-1])[2] > ep.initial['cloth' + n[-1]][2] + 0.018
                    or (
                        ep.hand_speed > 0.03
                        and np.linalg.norm(np.asarray(ep.pose['palm']) - ep.pos('cloth' + n[-1]))
                        < STATION['task_tuning']['C1']['reach_cue_m']
                    )
                    or ('cloth' + n[-1]) in ep.held_by_human
                ]

            if not lifted():
                yield from ep.goto(NEUTRAL, 'prepare')
                if self.forecast_mode:
                    started = False
                    while not lifted():
                        f = self.plan.follow_point()
                        if f is None:
                            yield ep.hold()
                            ep.phase = 'wait_person'
                            continue
                        if not started:
                            started = True
                            ep.event('forecast_follow_started')
                        xs = [ep.initial[n][0] for n in available]
                        yield self.plan.follow_step(
                            np.array([np.clip(f[0], min(xs), max(xs)), self._row_y(), CRUISE_Z]), 'forecast_approach'
                        )
                else:
                    yield from ep.wait(lambda: bool(lifted()), 'wait_person')
            cup = min(lifted(), key=lambda n: np.linalg.norm(ep.wrist() - ep.pos('cloth' + n[-1])))
            ep.event('observed_cloth_target', cup=cup)
            yield from ep.goto(np.r_[ep.pos(cup)[:2], CRUISE_Z], 'approach', tol=0.020)
            yield from ep.goto(np.r_[ep.pos(cup)[:2], 0.688], 'descend')
            yield from ep.close_on(cup)
            yield from self._finish_cup(cup, np.zeros(3))
            done.append(cup)
        yield from ep.goto(NEUTRAL, 'prepare')
        ep.phase = 'done'
