"""39/40/QĐ-HL: ONE merged train set = original train set + the corrective / takeover episodes of configs/hrc/merge_recipe.yaml (counts =
failure rate x original episodes per case, tools/failure_rate_recipe.py), plus the control branch F0 = original only. Layout
<out>/{F,F0}/D_forecast/{train,val} + manifest.jsonl + MERGE_REPORT.json. Sources: `corr:<cell>` (outputs/corrective_1120, only the clean
episodes of MANIFEST_CLEAN.jsonl: accepted, mask valid, physics_valid) and `dag:<task>:<variant>` (outputs/dagger_1122, grade A episodes of
the takeover collection; W1 / W2 / C2 carry physics_valid=false like all the original episodes of these tasks, 66/QĐ-DL). The original roots
are never modified; normalisation stats of the checkpoint are NOT recomputed (copied from the original train root).
    ./run.sh -m tools.build_merged_set --orig <train_set_w2fixed> --out <dir> [--corr-root ... --dag-root ... --seed 1000]"""
import argparse, json, shutil
from collections import Counter
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sidecar(root: Path) -> list[dict]:
    return [json.loads(l) for l in (root / 'meta/hrc_episodes.jsonl').read_text().splitlines() if l.strip()]


def choose(rows, n, seed):
    rows = sorted(rows, key=lambda r: int(r['seed']))
    if n >= len(rows):
        return rows
    idx = sorted(np.random.default_rng(seed).choice(len(rows), n, replace=False).tolist())
    return [rows[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--orig', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--recipe', type=Path, default=ROOT / 'configs/hrc/merge_recipe.yaml')
    ap.add_argument('--corr-root', type=Path, default=ROOT / 'outputs/corrective_1120')
    ap.add_argument('--dag-root', type=Path, default=ROOT / 'outputs/dagger_1122/ds/hrc_forecast')
    ap.add_argument('--seed', type=int, default=1000)
    a = ap.parse_args()
    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f'{a.out} is not empty')
    rec = yaml.safe_load(a.recipe.read_text())
    clean = {}
    for l in (a.corr_root / 'MANIFEST_CLEAN.jsonl').read_text().splitlines():
        r = json.loads(l); clean.setdefault(r['cell'], set()).add(r['episode_id'])
    dag_rows = sidecar(a.dag_root)
    selections, short = [], []                       # (name, root, [sidecar rows])
    for key, n in rec['sources'].items():
        kind, *rest = key.split(':')
        if kind == 'corr':
            root = a.corr_root / f'ds_{rest[0]}/hrc_forecast'
            rows = [r for r in sidecar(root) if r['accepted'] and r['episode_id'] in clean[rest[0]]]
        else:
            root = a.dag_root
            rows = [r for r in dag_rows if r['accepted'] and r['task_name'] == rest[0] and r['task_variant'] == rest[1]]
        got = choose(rows, n, a.seed)
        if len(got) < n:
            short.append(dict(source=key, wanted=n, available=len(got)))
        selections.append((key, root, got))
    tr = a.orig / 'D_forecast/train'
    orig_rows = sidecar(tr); n0 = len(orig_rows)
    # F0: control (original only)
    d0 = a.out / 'F0/D_forecast'; d0.mkdir(parents=True)
    (d0 / 'train').symlink_to(tr.resolve()); (d0 / 'val').symlink_to((a.orig / 'D_forecast/val').resolve())
    (a.out / 'F0/manifest.jsonl').write_text((a.orig / 'manifest.jsonl').read_text())
    # F: merged
    d = a.out / 'F/D_forecast'; d.mkdir(parents=True)
    (d / 'val').symlink_to((a.orig / 'D_forecast/val').resolve())
    tmp = a.out / 'F/_tmp'; tmp.mkdir()
    sources, new_rows = [LeRobotDataset('local/orig_F', root=tr)], []
    for name, root, rows in selections:
        if not rows:
            continue
        keep = sorted(int(r['episode_index']) for r in rows)
        ds = LeRobotDataset(f'local/{name.replace(":", "_")}', root=root)
        drop = [i for i in range(ds.meta.total_episodes) if i not in keep]
        if drop:
            o = tmp / name.replace(':', '_'); shutil.rmtree(o, ignore_errors=True)
            ds = delete_episodes(ds, drop, output_dir=o, repo_id=f'local/{name.replace(":", "_")}_sel')
        sources.append(ds)
        by_idx = {int(r['episode_index']): r for r in rows}
        for i in keep:
            new_rows.append(dict(by_idx[i], source_episode_index=i, source_name=name))
    merged = merge_datasets(sources, output_repo_id='local/F_train', output_dir=d / 'train')
    lens = {int(i): int(t) - int(f) for i, f, t in zip(merged.meta.episodes['episode_index'], merged.meta.episodes['dataset_from_index'], merged.meta.episodes['dataset_to_index'])}
    if len(lens) != n0 + len(new_rows):
        raise SystemExit(f'merged {len(lens)} episodes, expected {n0 + len(new_rows)}')
    with (d / 'train/meta/hrc_episodes.jsonl').open('w') as f:
        for k, m in enumerate(orig_rows + new_rows):
            f.write(json.dumps(dict(m, episode_index=k, merged_episode_index=k)) + '\n')
    for fn in ('stats.json', 'stats_source.json'):
        if (tr / 'meta' / fn).exists():
            shutil.copy(tr / 'meta' / fn, d / 'train/meta' / fn)
    (d / 'train/meta/stats_source.json').write_text(json.dumps(dict(note='copied from the original train root (fine-tune keeps the checkpoint normalisation)', original=str(tr)), indent=1))
    (a.out / 'F/manifest.jsonl').write_text((a.orig / 'manifest.jsonl').read_text())
    shutil.rmtree(tmp, ignore_errors=True)
    rep = dict(recipe=rec['sources'], short=short, original_episodes=n0, added_episodes=len(new_rows), total_episodes=n0 + len(new_rows),
               added_frames=sum(lens[n0 + k] for k in range(len(new_rows))), by_source=dict(Counter(r['source_name'] for r in new_rows)),
               by_task=dict(Counter(r['task_name'] for r in new_rows)),
               by_task_total={t: c + Counter(r['task_name'] for r in orig_rows)[t] for t, c in Counter(r['task_name'] for r in new_rows).items()},
               physics_valid_false_new=sum(not r['physics_valid'] for r in new_rows))
    (a.out / 'MERGE_REPORT.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
