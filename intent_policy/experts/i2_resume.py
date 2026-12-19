"""I2 expert that RESUMES from a mid-episode state (DAgger takeover). TTR-KT-06 L2 (06/12): no lift-first when the empty
gripper is already low over the cake (direct re-centre + descend + close).
Inherits the observed pointing state (`selected`, `observed`, `ready`) tracked by
`env.expert.observe()` during the policy phase, then either finishes placing an
already-held cake (with `ep.place_offset`) or lifts, picks the cake, and places
it on the pointed plate.
"""

import numpy as np

from intent_policy.experts.i2_expert import Expert as I2Expert
from intent_policy.shared.sim_env import GRIP_CLOSED, GRIP_OPEN


class Expert(I2Expert):
    def __init__(self, ep, prev_expert=None):
        super().__init__(ep)
        if prev_expert is not None:
            self.selected = getattr(prev_expert, 'selected', None)
            self.observed = list(getattr(prev_expert, 'observed', []))
            self.ready = int(getattr(prev_expert, 'ready', 0))

    def run(self):
        ep = self.ep
        held = ep.attached_name()
        if held == 'cake':
            po = np.asarray(getattr(ep, 'place_offset', (0.0, 0.0, 0.0)), float)
            yield from self.goto(
                np.r_[ep.tcp()[:2], 0.80],
                'resume_lift',
                GRIP_CLOSED,
                follow=self.forecast_mode and self.selected is None,
            )
        else:
            if held is not None:
                raise RuntimeError(f'i2_resume: unexpected held object {held}')
            po = np.zeros(3)
            ep.place_offset = (0.0, 0.0, 0.0)
            src = ep.pos('cake')
            # TTR-KT-06 L2 (06/12/2026): the policy usually hands over hovering just above the cake (R4: TCP z median 0.69 m,
            # xy over the cake). Lifting to 0.80 m first gave labels opposite to the demos (descend + close) -> hover loop.
            # Close to the cake: re-centre and descend directly; otherwise stage above the cake as before.
            direct = ep.tcp()[2] < 0.78 and float(np.linalg.norm(ep.tcp()[:2] - src[:2])) < 0.04
            if direct:
                ep.event(
                    'resume_direct_grasp',
                    dxy_m=round(float(np.linalg.norm(ep.tcp()[:2] - src[:2])), 4),
                    z_m=round(float(ep.tcp()[2]), 4),
                )
                yield from self.goto(np.r_[src[:2], max(float(ep.tcp()[2]), 0.667)], 'recentre_cake', GRIP_OPEN)
            else:
                if ep.tcp()[2] < 0.78:
                    yield from self.goto(np.r_[ep.tcp()[:2], 0.80], 'resume_lift', GRIP_OPEN)
                yield from self.goto(np.r_[src[:2], 0.80], 'above_cake', GRIP_OPEN)
            if self.selected is None:
                if self.forecast_mode:
                    yield from self.wait(
                        lambda: self.plan.active() or (self.selected is not None and self.ready >= 3),
                        'wait_cue',
                        GRIP_OPEN,
                    )
                else:
                    yield from self.wait(lambda: self.selected is not None and self.ready >= 3, 'wait_cue', GRIP_OPEN)
            ep.event('pick_start', basis='forecast' if self.selected is None else 'observed')
            yield from self.goto(np.r_[src[:2], 0.667], 'descend', GRIP_OPEN)
            for cmd in ep.close_on('cake'):
                self.observe()
                yield cmd
            yield from self.goto(
                np.r_[src[:2], 0.80], 'lift', GRIP_CLOSED, follow=self.forecast_mode and self.selected is None
            )

        yield from self.wait(
            lambda: self.selected is not None and np.linalg.norm(ep.wrist() - self.PLATES[self.selected]) > 0.22,
            'wait_target',
            GRIP_CLOSED,
        )
        plate = self.PLATES[self.selected]
        ep.event('transport_start', plate=self.selected)
        yield from self.goto(np.r_[plate[:2] + po[:2], 0.80], 'move_plate', GRIP_CLOSED)
        yield from self.goto(np.r_[plate[:2] + po[:2], 0.674 + po[2]], 'lower_plate', GRIP_CLOSED)
        for cmd in ep.open_gripper('release', ticks=20):
            self.observe()
            yield cmd
        ep.place_offset = (0.0, 0.0, 0.0)
        yield from self.goto(np.r_[plate[:2] + po[:2], 0.80], 'retreat', GRIP_OPEN)
        ep.phase = 'done'
