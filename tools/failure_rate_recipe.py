"""39/40/QĐ-HL: how many corrective / takeover episodes to add per case = failure rate of the base policy on that case x the number of original
training episodes of the case (factor 1; --factor scales it). Failure rates from a paired eval folder (tools.eval_policy episodes of the base
checkpoint), original counts from the original train set manifest. Writes the recipe read by tools/build_merged_set.py.
    ./run.sh -m tools.failure_rate_recipe --eval outputs/gate_c_1122/gate_c_20261122c/eval --step 60000 --orig-manifest <manifest.jsonl> --out configs/hrc/merge_recipe.yaml"""
import argparse, glob, json
from collections import Counter, defaultdict
from pathlib import Path
import yaml

# case (task, variant) -> list of (source key, share of the case count)
SOURCES = {
    ('I2', 'nominal'): [('corr:i2_recover', 1.0)],
    ('I3', 'switch_after_commit'): [('corr:i3_s1_after', 1.0)],
    ('I3', 'switch_before_commit'): [('corr:i3_s1_before', .5), ('corr:i3_s2_before', .5)],
    ('I3', 'nominal'): [('corr:i3_fixed_before', 1.0)],
    ('W1', 'nominal'): [('dag:W1:nominal', 1.0)],
    ('W1', 'linger_in_tray'): [('dag:W1:linger_in_tray', 1.0)],
    ('W2', 'nominal'): [('dag:W2:nominal', 1.0)],
    ('C2', 'nominal'): [('dag:C2:nominal', 1.0)],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', type=Path, required=True); ap.add_argument('--step', type=int, default=60000)
    ap.add_argument('--orig-manifest', type=Path, required=True); ap.add_argument('--factor', type=float, default=1.0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    rows = {}
    for f in glob.glob(str(a.eval / '**/episodes.jsonl'), recursive=True):
        for l in open(f):
            r = json.loads(l)
            if r['step'] == a.step and r.get('forecast_condition', 'true') == 'true':
                rows[(r['task'], r['variant'], int(r['seed']))] = r
    man = [json.loads(l) for l in open(a.orig_manifest)]
    n_orig = Counter((r['task'], r['variant']) for r in man if r['dataset'] == 'D_forecast' and r['split'] == 'train')
    cases, sources = [], defaultdict(int)
    for case, srcs in SOURCES.items():
        ep = [r for k, r in rows.items() if (k[0], k[1]) == case]
        if not ep:
            continue
        rate = sum(not r['success'] for r in ep) / len(ep)
        n = int(round(a.factor * rate * n_orig[case]))
        cases.append(dict(task=case[0], variant=case[1], eval_n=len(ep), failure_rate=round(rate, 3), orig_episodes=n_orig[case], add_episodes=n))
        for key, share in srcs:
            sources[key] += int(round(n * share))
    out = dict(rule='add = factor x failure_rate x original episodes of the case', factor=a.factor, base_step=a.step, cases=cases, sources=dict(sources),
               total_add=sum(sources.values()), original_episodes=sum(n_orig.values()))
    a.out.write_text(yaml.safe_dump(out, sort_keys=False))
    print(yaml.safe_dump(out, sort_keys=False))


if __name__ == '__main__':
    main()
