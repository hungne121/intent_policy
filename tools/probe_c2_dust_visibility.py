"""33/QĐ-HL item 4b: can the policy see the dust? Render the 3 policy cameras (256x256) of C2 with all dust, with a few marks left,
and with none; report how many pixels differ. No policy, no training.
    ./run.sh -m tools.probe_c2_dust_visibility --seed 300822 --out outputs/diag/phase3_1120/c2_dust_view
"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
from intent_policy.shared.manicast_adapter import load_predictor
from intent_policy.shared.episode import Episode, dirt_geoms
from intent_policy.scenarios import scenario
from intent_policy.scenarios.c2 import SPOTS
from tools.preview import CFG


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=300822); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--left', type=int, default=8)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    sc = scenario('C2'); scene, positions, xml, info = sc.build(a.seed)
    ep = Episode('C2', 'forecast', a.seed, scene, positions, xml, load_predictor(), out=None, max_ticks=sc.MAX_TICKS,
                 review_camera=CFG['review_camera'], review_hw=CFG['review_hw'], variant='nominal')
    h, w = CFG['image_hw']; m = ep.m; env = ep.env
    G = dirt_geoms(m); alpha = m.geom_rgba[G, 3].copy()
    cup_spots = [np.asarray(s) for s in SPOTS['cup']]
    # right-most marks of the cup grid = the 8 marks the policy left in seed 300822
    right = sorted(G, key=lambda g: -m.geom_pos[g, 0])
    right = [g for g in right if min(np.linalg.norm(m.geom_pos[g, :2] - s) for s in cup_spots) < .03][:a.left]
    def render(tag):
        r = {}
        for c in CFG['cameras']:
            img = np.asarray(env.render(c, w, h), np.uint8); r[c] = img
            Image.fromarray(img).save(a.out / f'{tag}_{c}.png')
        return r
    def setmarks(keep):
        m.geom_rgba[G, 3] = 0.
        for g in keep: m.geom_rgba[g, 3] = alpha[G.index(g)]
        import mujoco; mujoco.mj_forward(m, env.data)
    setmarks(G); full = render('all_dust')
    setmarks(right); some = render('few_left')
    setmarks([]); none = render('no_dust')
    res = {}
    for c in CFG['cameras']:
        d = lambda x, y: np.abs(x.astype(int) - y.astype(int)).max(-1)
        res[c] = dict(px_diff_all_vs_none=int((d(full[c], none[c]) > 8).sum()), px_diff_few_vs_none=int((d(some[c], none[c]) > 8).sum()),
                      max_diff_few_vs_none=int(d(some[c], none[c]).max()), marks_left=len(right))
    (a.out / 'result.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
