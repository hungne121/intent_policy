"""Mask of deliberately injected errors (32/QĐ-HL item 2; 28/QĐ-HL: corrective demonstrations).

A corrective episode contains a short segment where the expert deliberately does the wrong thing (closes before the new cue
is applied, commits to a wrong neighbour, lifts before the grasp attached). The policy must learn the recovery from the
states that follow, never the error itself. Events (episode sidecar `events`, never the policy input):
    start: injected_close_after_switch (S1) | injected_wrong_commit (S2) | injected_early_lift (I2)
    end:   inject_end (kind s1 / s2 / i2); fallback when the expert recovers through the ordinary change-of-mind path (S2 wrong
           first commit, no `wrong_cake_attached`): the first phase `return_above` after the start (the undo of the wrong grasp)
Window = [t_start, t_end] (seconds). A start without an end masks until the episode end (conservative).
Chunk rule: action step k of the chunk of frame f is masked iff frame f + k lies in a window (same episode).
"""

import numpy as np

START = ('injected_close_after_switch', 'injected_wrong_commit', 'injected_early_lift')
END = 'inject_end'
FALLBACK_END_PHASES = ('return_above',)


def injected_windows(meta: dict, t_end: float = float('inf')) -> list[tuple[float, float]]:
    out, open_t = [], None
    for ev in sorted(meta.get('events', []), key=lambda e: float(e['t'])):
        if ev['event'] in START and open_t is None:
            open_t = float(ev['t'])
        elif open_t is not None and (
            ev['event'] == END or (ev['event'] == 'phase' and ev.get('phase') in FALLBACK_END_PHASES)
        ):
            out.append((open_t, float(ev['t'])))
            open_t = None
    if open_t is not None:
        out.append((open_t, t_end))
    return out


def frame_mask(ep_index: np.ndarray, timestamp: np.ndarray, ep_meta: dict) -> np.ndarray:
    """(N,) bool over dataset rows: frame lies inside an injected window."""
    mask = np.zeros(len(ep_index), bool)
    for e in np.unique(ep_index):
        rows = ep_index == e
        t = timestamp[rows]
        m = np.zeros(rows.sum(), bool)
        for lo, hi in injected_windows(ep_meta[int(e)], float(t.max()) + 1.0):
            m |= (t >= lo - 1e-6) & (t < hi - 1e-6)
        mask[rows] = m
    return mask


def chunk_mask(full_mask: np.ndarray, full_ep: np.ndarray, index: np.ndarray, chunk: int) -> np.ndarray:
    """(B, chunk) bool: dataset row index+k masked and in the same episode as `index` (rows are contiguous per episode)."""
    index = np.asarray(index).reshape(-1)
    rows = np.minimum(index[:, None] + np.arange(chunk)[None], len(full_mask) - 1)
    return full_mask[rows] & (full_ep[rows] == full_ep[index][:, None])


def build_frame_masks(ds, ep_meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """(frame mask, episode id) indexed by the LeRobot dataset row `index`, from the sidecar events (train_policy and the e2e check)."""
    c = ds.hf_dataset.with_format('numpy', columns=['index', 'episode_index', 'timestamp'])
    idx, epi, ts = (np.asarray(c[k]).reshape(-1) for k in ('index', 'episode_index', 'timestamp'))
    fm = np.zeros(int(idx.max()) + 1, bool)
    fe = np.full(int(idx.max()) + 1, -1)
    fm[idx] = frame_mask(epi, ts, ep_meta)
    fe[idx] = epi
    return fm, fe


def apply_chunk_mask(batch: dict, inj: tuple[np.ndarray, np.ndarray], midx, chunk: int) -> dict:
    """OR the injected-error chunk mask into batch['action_is_pad'] (B, chunk)."""
    import torch

    cm = torch.as_tensor(
        chunk_mask(inj[0], inj[1], np.asarray(midx.numpy() if hasattr(midx, 'numpy') else midx), chunk),
        device=batch['action_is_pad'].device,
    )
    batch['action_is_pad'] = batch['action_is_pad'] | cm
    return batch
