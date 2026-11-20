"""35/QĐ-HL B1: end-to-end check of the injected-error mask on a REAL collected dataset through the same functions train_policy uses
(build_frame_masks + apply_chunk_mask) and LeRobot's own batches (delta_timestamps, action_is_pad). The expected mask is computed
independently from each sample's frame time + k/fps and the sidecar window [start, end) (fallback end = first return_above).
    ./run.sh -m tools.check_inject_mask_e2e <hrc_forecast root> [<hrc_forecast root> ...] [--episodes 4]"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from intent_policy.policies.inject_mask import apply_chunk_mask, build_frame_masks, injected_windows

CHUNK, FPS = 40, 20


def main():
    p = argparse.ArgumentParser(); p.add_argument('roots', nargs='+', type=Path); p.add_argument('--episodes', type=int, default=4)
    a = p.parse_args()
    ok_all = True
    for root in a.roots:
        meta = {m['episode_index']: m for m in map(json.loads, (root / 'meta/hrc_episodes.jsonl').read_text().splitlines())}
        ds = LeRobotDataset('local/chk', root=root, delta_timestamps={'action': [i / FPS for i in range(CHUNK)]})
        inj = build_frame_masks(ds, meta)
        with_win = [e for e, m in meta.items() if injected_windows(m, 1e9)][: a.episodes]
        rows, bad, masked_steps, masked_samples, n = [], 0, 0, 0, 0
        for e in with_win:
            lo_hi = injected_windows(meta[e], float(meta[e]['duration']) + 1.0)
            idxs = [i for i in range(len(ds)) if int(ds.hf_dataset[i]['episode_index']) == e] if False else None
            c = ds.hf_dataset.with_format('numpy', columns=['index', 'episode_index', 'timestamp'])
            ep = np.asarray(c['episode_index']).reshape(-1); ix = np.asarray(c['index']).reshape(-1); ts = np.asarray(c['timestamp']).reshape(-1)
            sel = ix[ep == e]
            for k in range(0, len(sel), 16):
                batch_idx = sel[k:k + 16]
                items = [ds[int(i)] for i in batch_idx]
                b = {'action_is_pad': torch.stack([it['action_is_pad'] for it in items]).clone()}
                before = b['action_is_pad'].clone()
                b = apply_chunk_mask(b, inj, torch.as_tensor(batch_idx), CHUNK)
                for r, i in enumerate(batch_idx):
                    t0 = float(ts[ix == i][0])
                    exp = np.array([any(lo - 1e-6 <= t0 + s / FPS < hi - 1e-6 for lo, hi in lo_hi) for s in range(CHUNK)])
                    got = (b['action_is_pad'][r] & ~before[r]).numpy()
                    exp = exp & ~before[r].numpy()
                    bad += int((exp != got).any()); n += 1; masked_steps += int(got.sum()); masked_samples += int(got.any())
        rows.append(dict(root=str(root), episodes_checked=len(with_win), samples=n, mismatching_samples=bad, masked_steps=masked_steps, masked_samples=masked_samples))
        ok_all &= bad == 0 and n > 0
        print(json.dumps(rows[-1]))
    print('E2E_MASK_OK' if ok_all else 'E2E_MASK_FAIL')


if __name__ == '__main__':
    main()
