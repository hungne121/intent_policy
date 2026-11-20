"""34/QĐ-HL item 1/7: per-cell table of a corrective collection (success, physics_valid, accepted/rejected, reject reasons,
injected-window length). Reads <root>/ds_<cell>/hrc_forecast/meta/hrc_episodes.jsonl (written with --record-rejected).
    ./run.sh -m tools.summarize_corrective_pilot --root outputs/diag/phase3_1120/corr_yield [--out table.md]
"""
import argparse, json
from collections import Counter
from pathlib import Path
from intent_policy.policies.inject_mask import injected_windows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', type=Path, required=True); ap.add_argument('--out', type=Path)
    a = ap.parse_args(); lines = ['| ô | n | success | physics_valid | accepted | rejected | lý do loại | seed loại | cửa sổ mask (s, trung vị/tối đa) |', '|---|---|---|---|---|---|---|---|---|']
    for d in sorted(a.root.glob('ds_*')):
        f = d / 'hrc_forecast/meta/hrc_episodes.jsonl'
        if not f.exists(): continue
        M = [json.loads(l) for l in f.open()]
        rej = [m for m in M if not m.get('accepted')]
        why = Counter(r for m in rej for r in (m.get('reject_reasons') or [m.get('failure_reason')]))
        W = sorted(sum(hi - lo for lo, hi in injected_windows(m, m['duration'])) for m in M)
        lines.append(f"| {d.name[3:]} | {len(M)} | {sum(bool(m['success']) for m in M)} | {sum(bool(m['physics_valid']) for m in M)} | {len(M) - len(rej)} | {len(rej)} | "
                     f"{'; '.join(f'{k} ×{v}' for k, v in why.items()) or '-'} | {', '.join(str(m['seed']) for m in rej) or '-'} | "
                     f"{W[len(W) // 2]:.2f} / {W[-1]:.2f} |")
    out = '\n'.join(lines); print(out)
    if a.out: a.out.write_text(out + '\n')


if __name__ == '__main__':
    main()
