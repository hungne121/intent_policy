"""Phase A5 (35/QĐ-HL): which part of the forecast does a trained checkpoint use? Fixed observation, only the forecast changes
(offline, the decisive validation windows of outputs/diag/m1_p1_1119/cache, as tools.eval_counterfactual). Perturbations of the
(10 horizons x 6 joints x 3) world forecast, all valid=1 unless said:
  true | time_reversed | endpoint_swap (horizon 10 of a partner window) | early_swap (horizons 1-5 of the partner, rest true)
  middle_interp (horizons 2-9 replaced by a straight line between horizons 1 and 10: same endpoints, other shape)
  joint_j_swap (one human joint j replaced by the partner's) | noise_{2,5}cm (white noise on every position) | shuffled | mask
Reported: normalised action change (mean |delta| vs true, median over windows) and TCP change over the first 10 chunk steps [mm].
Masking is out of the training distribution, so it shows sensitivity, not causal use.
    ./run.sh -m tools.audit_forecast_use --ckpt <.../pretrained_model> --label M-star@60000 --out <dir>"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CAMS = ['observation.images.front_oblique', 'observation.images.overhead_oblique', 'observation.images.wrist']
CACHE = ROOT / 'outputs/diag/m1_p1_1119/cache/windows_cache.pt'
JOINTS = ['l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist']      # = shared/sim_env.JOINTS (index j of joint_j_swap)


def perturb(F: torch.Tensor, P: torch.Tensor, name: str, gen) -> torch.Tensor:
    """F, P (N, 10, 6, 3) own / partner forecast -> perturbed (N, 10, 6, 3)."""
    G = F.clone()
    if name == 'true':
        pass
    elif name == 'time_reversed':
        G = F.flip(1)
    elif name == 'endpoint_swap':
        G[:, 9] = P[:, 9]
    elif name == 'early_swap':
        G[:, :5] = P[:, :5]
    elif name == 'middle_interp':
        G[:, 1:9] = F[:, :1] + (F[:, 9:] - F[:, :1]) * (torch.arange(1, 9).view(1, 8, 1, 1) / 9.0)
    elif name.startswith('joint_'):
        j = int(name.split('_')[1]); G[:, :, j] = P[:, :, j]
    elif name.startswith('noise_'):
        sd = float(name.split('_')[1].replace('cm', '')) / 100.0
        G = F + sd * torch.randn(F.shape, generator=gen)
    elif name == 'shuffled':
        G = P
    else:
        raise ValueError(name)
    return G


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', type=Path, required=True); p.add_argument('--label', required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=10); p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from intent_policy.policies.forecast_token import TcpFK
    from intent_policy.policies.hri_act import HRIACTPolicy
    dev = a.device
    cfg = PreTrainedConfig.from_pretrained(a.ckpt); cfg.device = dev
    pol = HRIACTPolicy.from_pretrained(a.ckpt, config=cfg).to(dev).eval()
    if not cfg.use_forecast:
        raise SystemExit('checkpoint has no forecast input')
    pre, _ = make_pre_post_processors(cfg, pretrained_path=str(a.ckpt), preprocessor_overrides={'device_processor': {'device': dev}})
    VA = torch.load(CACHE, weights_only=False)['val']
    W = VA['windows']; N = len(W)
    F = VA['observation.human_forecast'].float().reshape(N, 10, 6, 3)
    valid = VA['observation.forecast_valid'].float()
    P = F[[w['shuffle_src'] for w in W]]
    a_mean_std = None

    @torch.no_grad()
    def predict(fc, vl):
        out = []
        for k in range(0, N, a.batch):
            idx = list(range(k, min(k + a.batch, N)))
            b = {c: VA[c][idx].float() / 255.0 for c in CAMS}
            for key in ('observation.state', 'action', 'action_is_pad'):
                b[key] = VA[key][idx]
            b['observation.human_forecast'], b['observation.forecast_valid'] = fc[idx].reshape(len(idx), 180), vl[idx]
            b['task'] = [VA['task_str'][i] for i in idx]
            b = pre(b); bb = dict(b); bb['observation.images'] = [b[c] for c in cfg.image_features]
            out.append(pol.model(bb)[0])
        return torch.cat(out)

    fk = TcpFK(cfg.forecast_fk_chain).to(dev)
    st = json.loads((ROOT / 'outputs/diag/m1_collapse_p0_1119/data/hf_dataset_repo/train_sets/train_set_w2fixed/D_forecast/train/meta/stats.json').read_text())
    am, asd = (torch.tensor(st['action'][k], dtype=torch.float32, device=dev) for k in ('mean', 'std'))

    def tcp(pred):
        q = pred * (asd + 1e-8) + am; b, t = q.shape[:2]
        return fk(q[..., :6].reshape(-1, 6)).reshape(b, t, 3) * 1000.0
    base = predict(F, valid)
    tb = tcp(base)
    tasks = np.array([w['task'] for w in W])
    gen = torch.Generator().manual_seed(0)
    res = dict(label=a.label, ckpt=str(a.ckpt), n_windows=N, perturbations={})
    names = ['time_reversed', 'endpoint_swap', 'early_swap', 'middle_interp'] + [f'joint_{j}_swap' for j in range(6)] + \
            ['noise_2cm', 'noise_5cm', 'shuffled']
    for n in names + ['mask']:
        if n == 'mask':
            q = predict(torch.zeros_like(F), torch.zeros_like(valid))
        else:
            nm = n.replace('_swap', '') if n.startswith('joint_') else n
            q = predict(perturb(F, P, nm, gen), valid)
        d = (q - base).abs().mean((1, 2)).cpu().numpy()
        m = (tcp(q) - tb).norm(dim=-1)[:, :10].mean(1).cpu().numpy()
        mag = 0.0 if n == 'mask' else float((perturb(F, P, n.replace('_swap', '') if n.startswith('joint_') else n, torch.Generator().manual_seed(0)) - F).abs().mean()) * 100
        res['perturbations'][n] = dict(perturb_mean_abs_cm=mag, tcp10_mm_per_cm=(float(np.median(m)) / mag if mag > 0 else None), norm_median=float(np.median(d)), norm_mean=float(d.mean()), tcp10_mm_median=float(np.median(m)),
                                       tcp10_mm_p90=float(np.percentile(m, 90)),
                                       by_task={t: float(np.median(m[tasks == t])) for t in sorted(set(tasks))})
    # reference scale: how much the forecast itself differs between a window and its partner (m), per joint
    res['forecast_spread_m'] = dict(partner_vs_true_mean_abs=float((F - P).abs().mean()), endpoint_partner_vs_true=float((F[:, 9] - P[:, 9]).abs().mean()),
                                    middle_interp_vs_true=float((F - perturb(F, P, 'middle_interp', gen)).abs().mean()))
    res['forecast_std_by_joint_m'] = {JOINTS[j]: float(F[:, :, j].reshape(-1, 3).std(0).mean()) for j in range(6)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f'{a.label.replace("@", "_")}.json').write_text(json.dumps(res, indent=1))
    for n, v in res['perturbations'].items():
        print(f"{n:16s} norm {v['norm_median']:.4f}  tcp10 {v['tcp10_mm_median']:6.2f} mm (p90 {v['tcp10_mm_p90']:6.2f})  perturb {v['perturb_mean_abs_cm']:.2f} cm  -> {v['tcp10_mm_per_cm'] or 0:.2f} mm/cm")
    print(res['forecast_spread_m']); print(res['forecast_std_by_joint_m'])


if __name__ == '__main__':
    main()
