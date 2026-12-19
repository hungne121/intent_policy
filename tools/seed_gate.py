"""Automatic per-seed gate for hrc-ds-1.0 collection (QD-DL-77 (4), 28/11/2026).

Posture of the scripted person, per tick, from the pose HumanV3.apply returns (read-only: no MuJoCo call, so the
rollout is unchanged): trunk flexion / side bend, wrist past the chest midline, max bone-direction (swing) angular speed, bone-length
deviation. Limits: configs/hrc/collection.yaml `seed_gate` (74/QĐ-DL human-bench limits). Contacts, expert success
and robot limits stay with tools/collect.py classify(). Arm-to-trunk / arm-to-world penetration is in the validator's
contact classes (human_self_violations, contact_violations).

    in collection:  ./run.sh -m tools.collect ... --gate
    table:          ./run.sh -m tools.seed_gate --reports <root>/reports [--out <dir>]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from intent_policy.shared.sim_env import ROOT

GATE = yaml.safe_load((ROOT / 'configs/hrc/collection.yaml').read_text())['seed_gate']
BODY = [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21]
BONES = [(16, 18), (18, 20), (17, 19), (19, 21)]  # upper arm, forearm (l, r)
SWING = [(0, 3), (3, 6), (6, 9), (9, 15), (16, 18), (18, 20), (17, 19), (19, 21)]  # spine, neck-head, arms
ROWS = []
STILL = float(GATE['posture']['still_palm_speed_m_s'])  # QD-DL-81: palm slower than this = hand still


def install():
    """Record posture rows on every HumanV3.apply (call once per process)."""
    import intent_policy.sim.human_v3 as hv
    from intent_policy.shared.sim_env import DT
    from intent_policy.sim.human_body_v2 import SIDE

    if getattr(hv.HumanV3.apply, '_gate', False):
        return
    orig = hv.HumanV3.apply

    def apply(self, data, palm, *args, **kw):
        pose = orig(self, data, palm, *args, **kw)
        try:
            k = np.asarray(pose['k'])
            th = float(np.degrees(pose['lean']))
            psi = float(pose.get('yaw', 0.0))
            Rz = hv.rotation([0.0, 0.0, 1.0], psi)
            f_t = Rz @ self.forward
            l_t = Rz @ (self.R_yaw @ np.array([0.0, 1.0, 0.0]))
            a = np.asarray(pose.get('lean_axis', [1.0, 0.0, 0.0]), float)
            dh = np.cross(a, [0.0, 0.0, 1.0])
            sl = k[hv.SHOULDER['r']] - k[hv.SHOULDER['l']]
            sl /= np.linalg.norm(sl)
            mid = 0.5 * (k[hv.SHOULDER['r']] + k[hv.SHOULDER['l']])
            s = self.active
            row = dict(
                flex=th * float(np.dot(dh, f_t)),
                side=abs(th * float(np.dot(dh, l_t))),
                cross=float(-SIDE[s] * np.dot(k[hv.WRIST[s]] - mid, sl)),
                bones=[float(np.linalg.norm(k[i] - k[j])) for i, j in BONES],
                ang=0.0,
            )
            pp = getattr(self, '_gate_palm', None)
            pc = np.asarray(palm, float)  # QD-DL-81: active palm speed (still / moving)
            row['palm_speed'] = 0.0 if pp is None else float(np.linalg.norm(pc - pp)) / DT
            self._gate_palm = pc.copy()
            dirs = np.array([(k[j] - k[i]) / max(float(np.linalg.norm(k[j] - k[i])), 1e-9) for i, j in SWING])
            prev = getattr(self, '_gate_prev', None)
            if prev is not None:  # bone-direction (swing) speed: what the eye sees; the roll of a
                c = np.clip(np.sum(prev * dirs, axis=1), -1.0, 1.0)  # near-cylindrical segment about its own axis is
                angs = np.degrees(np.arccos(c))  # not visible (28/11 evidence: I1 onset frames 73-77)
                j = int(np.argmax(angs))
                row['ang'] = float(angs[j]) / DT
                row['ang_seg'] = list(SWING[j])
            self._gate_prev = dirs
            ROWS.append(row)
        except Exception as e:  # never break a rollout for a measurement
            ROWS.append(dict(error=repr(e)))
        return pose

    apply._gate = True
    hv.HumanV3.apply = apply


def reset():
    ROWS.clear()


def posture_summary(rows=None):
    rows = [r for r in (ROWS if rows is None else rows) if 'error' not in r]
    if not rows:
        return {'ticks': 0}
    b = np.array([r['bones'] for r in rows])
    return {
        'ticks': len(rows),
        'flex_max': round(max(r['flex'] for r in rows), 1),
        'side_max': round(max(r['side'] for r in rows), 1),
        'cross_max': round(max(r['cross'] for r in rows), 4),
        'ang_speed_max': round(max(r['ang'] for r in rows), 1),
        'bone_dev_max': round(float(np.max(b.max(0) - b.min(0))), 5),
        'ang_at': (lambda i: dict(tick=i, seg=rows[i].get('ang_seg')))(int(np.argmax([r['ang'] for r in rows]))),
        'side_still_max': round(
            max([r['side'] for r in rows if r.get('palm_speed', 0.0) < STILL] or [0.0]), 1
        ),  # QD-DL-81
        'side_at': int(np.argmax([r['side'] for r in rows])),
        'cross_at': int(np.argmax([r['cross'] for r in rows])),
        'ang_p99': round(float(np.percentile([r['ang'] for r in rows], 99)), 1),
        'errors': sum(1 for r in (ROWS if rows is None else rows) if 'error' in r),
    }


def judge(ps):
    """Posture reject reasons (empty = pass)."""
    L = GATE['posture']
    why = []
    if ps.get('ticks', 0) == 0:
        return ['posture:not_measured']
    # QD-DL-81 (user 29/11): a side lean while the hand reaches is natural; only a lean while the hand is still is rejected
    for key, lim, name in (
        ('flex_max', 'flex_deg', 'flex'),
        ('side_still_max', 'side_deg', 'side_bend_still'),
        ('cross_max', 'cross_m', 'arm_cross'),
        ('ang_speed_max', 'ang_speed_deg_s', 'jerk'),
        ('bone_dev_max', 'bone_dev_m', 'bone_length'),
    ):
        if ps[key] > float(L[lim]):
            why.append(f'posture:{name}')
    return why


def table(reports, out=None):
    """Per task: seeds, accepted, reject reasons with rates, alarm (> alarm_rate); odd cases = worst posture."""
    rows = [
        json.loads(l)
        for f in sorted(Path(reports).glob('collect_*.jsonl'))
        for l in f.read_text().splitlines()
        if l.strip()
    ]
    by = defaultdict(list)
    for r in rows:
        by[r['episode_id'].split('-')[1]].append(r)
    res = {}
    for t, rs in sorted(by.items()):
        reasons = Counter(x for r in rs for x in (r.get('reasons') or []))
        n = len(rs)
        res[t] = dict(
            n=n,
            accepted=sum(r['accepted'] for r in rs),
            reasons={k: dict(n=v, rate=round(v / n, 3)) for k, v in reasons.most_common()},
            alarm=[k for k, v in reasons.items() if v / n > float(GATE['alarm_rate'])],
            odd=[
                r['episode_id'] for r in sorted(rs, key=lambda r: -((r.get('posture') or {}).get('flex_max') or 0))[:2]
            ],
        )
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / 'gate_table.json').write_text(json.dumps(res, indent=1))
        lines = [
            '| task | n | accepted | reject reasons (rate) | alarm > 10 % | odd cases |',
            '|---|---|---|---|---|---|',
        ]
        for t, v in res.items():
            rr = ', '.join(f"{k} {x['rate']:.0%}" for k, x in v['reasons'].items()) or '-'
            lines.append(
                f"| {t} | {v['n']} | {v['accepted']} | {rr} | {', '.join(v['alarm']) or '-'} | {', '.join(v['odd'])} |"
            )
        (Path(out) / 'gate_table.md').write_text('\n'.join(lines) + '\n')
    return res


def montage(videos, out, w=320, h=240):
    """One review video per task: up to 4 episode videos tiled 2 x 2 (ffmpeg xstack), the shorter ones padded."""
    import subprocess

    videos = [str(v) for v in videos][:4]
    while len(videos) < 4:
        videos.append(videos[-1])
    inp = sum((['-i', v] for v in videos), [])
    f = ';'.join(f'[{i}:v]scale={w}:{h},setsar=1,tpad=stop=-1:stop_mode=clone[v{i}]' for i in range(4))
    f += ';[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=0[o]'
    longest = max(
        float(
            subprocess.run(
                ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', v],
                capture_output=True,
                text=True,
            ).stdout
            or 0
        )
        for v in videos
    )
    subprocess.run(
        [
            'ffmpeg',
            '-y',
            '-loglevel',
            'error',
            *inp,
            '-filter_complex',
            f,
            '-map',
            '[o]',
            '-t',
            f'{longest:.2f}',
            '-c:v',
            'libx264',
            '-crf',
            '28',
            '-pix_fmt',
            'yuv420p',
            str(out),
        ],
        check=True,
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--reports', required=True)
    p.add_argument('--out', default=None)
    p.add_argument('--montage', nargs='*', default=None, help='review videos to tile into <out>/montage_<task>.mp4')
    p.add_argument('--task', default='all')
    a = p.parse_args()
    if a.montage:
        print(montage(a.montage, Path(a.out or a.reports) / f'montage_{a.task}.mp4'))
        return
    print(json.dumps(table(a.reports, a.out or a.reports), indent=1))


if __name__ == '__main__':
    main()
