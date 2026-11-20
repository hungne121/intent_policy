"""37/QĐ-HL: train sets of the fine-tune package C (E0, E1, E2, E2m). One output folder per branch with the layout of
tools/train_policy.py (<branch>/D_forecast/{train,val}, manifest.jsonl, branch_report.json).
  E0   original train set only
  E1   + clean corrective episodes of the cells i2_dwell, i3_fixed_before   (improved nominal motion, no injected error)
  E2   + clean corrective episodes of i2_recover, i3_s1_before, i3_s1_after, i3_s2_before
  E2m  E2 thinned to the number of episodes of E1, per cell proportional (largest remainder), episodes drawn with --seed
Clean = outputs/corrective_1120/MANIFEST_CLEAN.jsonl (accepted, mask valid, physics_valid true). The original train / val roots
are used as they are (LeRobot roots, never modified: val is symlinked, E0 symlinks train). The stats of the checkpoint are NOT
recomputed: stats.json / stats_source.json of the original train root are copied (the fine-tune keeps the normalisation of the
checkpoint, tools/train_policy.py --init-from).
    ./run.sh -m tools.build_e_sets --orig <train_set_w2fixed> --corr-root <dir with ds_<cell>/hrc_forecast> --clean <MANIFEST_CLEAN.jsonl> --out <dir>"""
import argparse, json, shutil
from collections import Counter
from pathlib import Path
import numpy as np

CELLS = {'E1': ['i2_dwell', 'i3_fixed_before'], 'E2': ['i2_recover', 'i3_s1_before', 'i3_s1_after', 'i3_s2_before']}


def read_sidecar(root: Path) -> list[dict]:
    return [json.loads(l) for l in (root / 'meta/hrc_episodes.jsonl').read_text().splitlines() if l.strip()]


def pick_e2m(clean: dict, n: int, seed: int) -> dict:
    """Per-cell proportional (largest remainder) random subset of the E2 clean episodes, total n."""
    cells = CELLS['E2']; tot = sum(len(clean[c]) for c in cells)
    raw = {c: n * len(clean[c]) / tot for c in cells}
    take = {c: int(raw[c]) for c in cells}
    for c in sorted(cells, key=lambda c: raw[c] - take[c], reverse=True)[:n - sum(take.values())]:
        take[c] += 1
    rng = np.random.default_rng(seed)
    return {c: sorted(rng.choice(len(clean[c]), take[c], replace=False).tolist()) for c in cells}


def build_branch(name, orig, corr_root, clean, out, picks):
    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    d = out / name / 'D_forecast'; d.mkdir(parents=True, exist_ok=True)
    (d / 'val').symlink_to((orig / 'D_forecast/val').resolve())
    tr = orig / 'D_forecast/train'
    rows = []                                                      # manifest rows of the NEW episodes
    if not picks:
        (d / 'train').symlink_to(tr.resolve())
    else:
        tmp = out / name / '_tmp'; tmp.mkdir(parents=True, exist_ok=True)
        sources = [LeRobotDataset(f'local/orig_{name}', root=tr)]
        side = read_sidecar(tr); n0 = len(side)
        new_side = []
        for cell, sel in picks.items():
            lr = corr_root / f'ds_{cell}/hrc_forecast'
            sc = {m['episode_id']: m for m in read_sidecar(lr)}
            keep = sorted(sc[clean[cell][i]['episode_id']]['episode_index'] for i in sel)
            ds = LeRobotDataset(f'local/{cell}', root=lr)
            drop = [i for i in range(ds.meta.total_episodes) if i not in keep]
            if drop:
                o = tmp / cell; shutil.rmtree(o, ignore_errors=True)
                ds = delete_episodes(ds, drop, output_dir=o, repo_id=f'local/{cell}_{name}')
            sources.append(ds)
            by_idx = {m['episode_index']: m for m in sc.values()}
            for i in keep:
                new_side.append(dict(by_idx[i], source_episode_index=i, source_cell=cell))
        merged = merge_datasets(sources, output_repo_id=f'local/E_{name}_train', output_dir=d / 'train')
        lens = {int(i): int(t) - int(f) for i, f, t in zip(merged.meta.episodes['episode_index'], merged.meta.episodes['dataset_from_index'], merged.meta.episodes['dataset_to_index'])}
        if len(lens) != n0 + len(new_side):
            raise SystemExit(f'{name}: merged {len(lens)} episodes, expected {n0 + len(new_side)}')
        with (d / 'train/meta/hrc_episodes.jsonl').open('w') as f:
            for k, m in enumerate(side + new_side):
                m = dict(m, episode_index=k, merged_episode_index=k)
                f.write(json.dumps(m) + '\n')
        for k, m in enumerate(new_side):
            c = clean[m['source_cell']]
            ci = next(x for x in c if x['episode_id'] == m['episode_id'])
            rows.append(dict(branch=name, episode_id=m['episode_id'], cell=m['source_cell'], task=m['task_name'], seed=int(m['seed']),
                             plate=ci.get('plate'), physics_valid=ci['physics_valid'], mask_windows=ci['mask_windows'], frames=lens[n0 + k]))
        shutil.rmtree(tmp, ignore_errors=True)
        for f in ('stats.json', 'stats_source.json'):               # normalisation of the checkpoint, not recomputed
            if (tr / 'meta' / f).exists():
                shutil.copy(tr / 'meta' / f, d / 'train/meta' / f)
        (d / 'train/meta/stats_source.json').write_text(json.dumps(dict(
            note='copied from the original train root: the 37/QĐ-HL fine-tune keeps the normalisation of the M* 60k checkpoint',
            original=str(tr)), indent=1))
    orig_manifest = out / 'orig_manifest.jsonl'
    (out / name / 'manifest.jsonl').write_text(''.join(l for l in (orig / 'manifest.jsonl').read_text().splitlines(True)))
    rep = dict(branch=name, new_episodes=len(rows), new_frames=sum(r['frames'] for r in rows), by_cell=dict(Counter(r['cell'] for r in rows)),
               by_task=dict(Counter(r['task'] for r in rows)), by_plate=dict(Counter(str(r['plate']) for r in rows)),
               frames_by_cell={c: sum(r['frames'] for r in rows if r['cell'] == c) for c in sorted({r['cell'] for r in rows})},
               physics_valid_all_true=all(r['physics_valid'] for r in rows), episodes=rows)
    (out / name / 'branch_report.json').write_text(json.dumps(rep, indent=1))
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--orig', type=Path, required=True); p.add_argument('--corr-root', type=Path, required=True)
    p.add_argument('--clean', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--branches', nargs='+', default=['E0', 'E1', 'E2', 'E2m']); p.add_argument('--seed', type=int, default=1000)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f'{a.out} is not empty')
    clean = {}
    for l in a.clean.read_text().splitlines():
        r = json.loads(l)
        if not (r['accepted'] and r['physics_valid'] and r['learnable']):
            raise SystemExit(f'not clean: {r["episode_id"]}')
        clean.setdefault(r['cell'], []).append(r)
    for c in clean:
        clean[c].sort(key=lambda r: r['seed'])
    n_e1 = sum(len(clean[c]) for c in CELLS['E1'])
    picks = {'E0': {}, 'E1': {c: list(range(len(clean[c]))) for c in CELLS['E1']}, 'E2': {c: list(range(len(clean[c]))) for c in CELLS['E2']},
             'E2m': pick_e2m(clean, n_e1, a.seed)}
    reps = [build_branch(b, a.orig, a.corr_root, clean, a.out, picks[b]) for b in a.branches]
    (a.out / 'E_SETS_REPORT.json').write_text(json.dumps([{k: v for k, v in r.items() if k != 'episodes'} for r in reps], indent=1))
    for r in reps:
        print({k: v for k, v in r.items() if k != 'episodes'})


if __name__ == '__main__':
    main()
