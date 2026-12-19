"""Merge original hrc-ds-1.0 D_forecast/train with one or more DAgger takeover datasets (group=DAG).
Never modifies the original train root; copies original stats.json so checkpoint normalisation stays fixed
for fine-tuning (`tools.train_policy --init-from`).

Usage:
    ./run.sh -m tools.merge_dagger_ds10 \\
        --orig /workspace/train_set_full \\
        --dagger /workspace/dagger_r1/hrc_forecast \\
        --out /workspace/train_set_dag_r1
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def read_sidecar(root: Path) -> list[dict]:
    p = root / 'meta/hrc_episodes.jsonl'
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        '--orig', type=Path, required=True, help='Original train_set_full root (contains D_forecast/{train,val})'
    )
    ap.add_argument(
        '--dagger', type=Path, nargs='+', required=True, help='One or more DAgger hrc_forecast dataset roots'
    )
    ap.add_argument('--out', type=Path, required=True, help='Output merged train_set root')
    ap.add_argument(
        '--keep',
        type=Path,
        default=None,
        help='50/QĐ-HL: JSON {dagger_root: [episode_index, ...]}; for a listed root only these accepted episodes are merged '
        '(the per-task quota of 39/QĐ-HL, taken in seed order)',
    )
    ap.add_argument(
        '--dataset',
        default='D_forecast',
        choices=['D_forecast', 'D_observed'],
        help='KT-27 (12/12): D_observed for R-ACT (takeovers recorded by the reactive expert into hrc_observed)',
    )
    a = ap.parse_args()
    keep_map = {str(Path(k).resolve()): set(v) for k, v in json.loads(a.keep.read_text()).items()} if a.keep else {}

    from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f'{a.out} is not empty')

    tr_orig = a.orig / a.dataset / 'train'
    val_orig = a.orig / a.dataset / 'val'
    orig_rows = read_sidecar(tr_orig)
    n0 = len(orig_rows)

    d_fc = a.out / a.dataset
    d_fc.mkdir(parents=True, exist_ok=True)
    (d_fc / 'val').symlink_to(val_orig.resolve())
    tmp = a.out / '_tmp'
    tmp.mkdir(parents=True, exist_ok=True)

    sources = [LeRobotDataset('local/orig_train', root=tr_orig)]
    new_rows = []
    for k, dag_root in enumerate(a.dagger):
        rows = [r for r in read_sidecar(dag_root) if r.get('accepted', True)]
        if str(dag_root.resolve()) in keep_map:
            rows = [r for r in rows if int(r['episode_index']) in keep_map[str(dag_root.resolve())]]
        if not rows:
            continue
        keep = sorted(int(r['episode_index']) for r in rows)
        ds = LeRobotDataset(f'local/dag_{k}', root=dag_root)
        drop = [i for i in range(ds.meta.total_episodes) if i not in keep]
        if drop:
            sub = tmp / f'dag_{k}'
            shutil.rmtree(sub, ignore_errors=True)
            ds = delete_episodes(ds, drop, output_dir=sub, repo_id=f'local/dag_{k}_sel')
        sources.append(ds)
        by_idx = {int(r['episode_index']): r for r in rows}
        for i in keep:
            new_rows.append(dict(by_idx[i], source_episode_index=i, source_name=dag_root.name))

    if not new_rows:
        raise SystemExit('No accepted DAgger episodes found to merge!')

    merged = merge_datasets(sources, output_repo_id='local/hrc_ds10_dag_train', output_dir=d_fc / 'train')
    lens = {
        int(i): int(t) - int(f)
        for i, f, t in zip(
            merged.meta.episodes['episode_index'],
            merged.meta.episodes['dataset_from_index'],
            merged.meta.episodes['dataset_to_index'],
        )
    }
    if len(lens) != n0 + len(new_rows):
        raise SystemExit(f'merged {len(lens)} episodes, expected {n0 + len(new_rows)}')

    with (d_fc / 'train/meta/hrc_episodes.jsonl').open('w') as f:
        for idx, m in enumerate(orig_rows + new_rows):
            f.write(json.dumps(dict(m, episode_index=idx, merged_episode_index=idx)) + '\n')

    for fn in ('stats.json', 'stats_source.json'):
        if (tr_orig / 'meta' / fn).exists():
            shutil.copy(tr_orig / 'meta' / fn, d_fc / 'train/meta' / fn)
    (d_fc / 'train/meta/stats_source.json').write_text(
        json.dumps(
            {
                'note': 'copied from original train root (fine-tune preserves checkpoint normalisation)',
                'original': str(tr_orig),
            },
            indent=2,
        )
        + '\n'
    )

    if (a.orig / 'manifest.jsonl').exists():
        (a.out / 'manifest.jsonl').write_text((a.orig / 'manifest.jsonl').read_text())

    shutil.rmtree(tmp, ignore_errors=True)
    orig_by_task = Counter(r['task_name'] for r in orig_rows)
    new_by_task = Counter(r['task_name'] for r in new_rows)
    rep = {
        'original_episodes': n0,
        'added_episodes': len(new_rows),
        'total_episodes': n0 + len(new_rows),
        'added_frames': sum(lens[n0 + k] for k in range(len(new_rows))),
        'by_task_added': dict(sorted(new_by_task.items())),
        'by_task_total': {t: orig_by_task[t] + new_by_task[t] for t in sorted(orig_by_task)},
        'by_variant_added': dict(sorted(Counter(f"{r['task_name']}/{r['task_variant']}" for r in new_rows).items())),
    }
    (a.out / 'MERGE_REPORT.json').write_text(json.dumps(rep, indent=2) + '\n')
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == '__main__':
    main()
