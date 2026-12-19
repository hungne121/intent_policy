"""LeRobot ACT policy with a selectable action head and optional intention input.

The ACT network (`self.model`, class `lerobot...ACT`) is used unmodified. The policy latent
h is the ACT decoder output (B, chunk, D) — exactly the tensor LeRobot feeds to its
continuous `action_head`. A forward pre-hook on that head captures h (and, with intent fusion,
replaces it by the fused latent h'), so both heads share one backbone and one forward pass:

    observation -> LeRobot ACT (backbone + transformer) -> h -> [IntentFusion(h, oracle branches)] -> h'
                                                                  h' -+-> action_head (continuous chunk)
                                                                      +-> restricted head (9 logits / step)

With intent tokens (`intent_arch: tokens`, INTENT_ACT_GUIDE_v2.md [removed, git e29ed0d]) the network is `IntentACT`, LeRobot's ACT with the
intent tokens in its transformer / CVAE encoders (policies/intent_act.py); the batch carries the labels intent.obj,
intent.act, intent.phase, intent.tte, intent.xi (raw xi, normalised here with the training-split statistics).

With `use_forecast` (M1, 07/QĐ-HL D) the network is `IntentACT` with the forecast token z_H only (no task / intent token);
M0 / M1-noH are plain LeRobot ACT. `per_sample_l1` gives the masked L1 of each sample of the last forward (the
action head output is captured by a forward hook), for the per-task / per-variant loss logs (07/QĐ-HL H); the training
loss itself stays LeRobot's ACTPolicy.forward (masked L1 + kl_weight x KL).
"""

from collections import deque

import torch
import torch.nn.functional as F
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.utils.constants import ACTION, OBS_IMAGES
from torch import Tensor

from intent_policy.policies.hri_act.configuration_hri_act import INTENT_GROUPS, TOKENS_V32, HRIACTConfig
from intent_policy.policies.intent_act import IntentACT
from intent_policy.policies.intent_fusion import IntentFusion
from intent_policy.policies.restricted_action_head import RestrictedActionHead


def _label(x: Tensor, n_cls: int, b: int, device) -> Tensor:
    """Intent class labels: hard (B,) long, or soft probabilities (B, n_cls) float (e.g. from a predictor)."""
    x = x.to(device)
    if x.is_floating_point() and x.dim() == 2 and x.shape[-1] == n_cls > 1:
        return x.float()
    return x.reshape(b).long()


class HRIACTPolicy(ACTPolicy):
    config_class = HRIACTConfig
    name = 'hri_act'

    def __init__(self, config: HRIACTConfig, **kwargs):
        super().__init__(config, **kwargs)
        if config.intent_token_cfg is not None or config.use_task_token or config.use_forecast:
            self.model = IntentACT(
                config, config.intent_token_cfg, config.n_tasks, config.instruction_sizes, config.forecast_token_cfg
            )
        self.restricted_head = RestrictedActionHead(
            config.dim_model, config.num_restricted_actions, config.restricted_head_hidden_dim
        )
        self.intent_fusion = (
            IntentFusion(
                config.dim_model, dict(config.intent_branch_dims), config.intent_hidden_dim, config.intent_embed_dim
            )
            if config.use_intent and config.intent_arch == 'fusion'
            else None
        )
        self._latent: Tensor | None = None
        self._intent_input: dict | None = None
        self._actions_hat: Tensor | None = None
        self.model.action_head.register_forward_pre_hook(self._capture_latent)
        self.model.action_head.register_forward_hook(self._capture_actions)

    def _capture_actions(self, module, args, output):
        self._actions_hat = output

    @property
    def forecast_encoder(self):
        return self.model.forecast_encoder if isinstance(self.model, IntentACT) and self.model.use_forecast else None

    def set_forecast_stats(self, pos_mean, pos_std, q_mean, q_std) -> None:
        self.forecast_encoder.set_stats(pos_mean, pos_std, q_mean, q_std)

    def per_sample_l1(self, batch: dict[str, Tensor]) -> Tensor:
        """(B,) masked L1 of the last forward pass, LeRobot's formula per sample: sum |a - â| over valid steps and
        action dims / (valid steps x dims)."""
        err = (batch[ACTION] - self._actions_hat).abs()
        valid = (~batch['action_is_pad']).unsqueeze(-1).to(err.dtype)
        return (err * valid).sum((1, 2)) / (valid.sum((1, 2)) * err.shape[-1]).clamp_min(1)

    def _capture_latent(self, module, args):
        h = args[0]
        if self.intent_fusion is not None:
            if self._intent_input is None:
                raise RuntimeError('intent features were not set for this forward pass')
            h = self.intent_fusion(h, self._intent_input, mask=self.config.intent_mask)
        self._latent = h
        return (h,)

    def _set_intent(self, batch: dict[str, Tensor]) -> None:
        if self.intent_fusion is None:
            return
        b = batch['observation.state'].shape[0]
        dev = batch['observation.state'].device
        if self.config.intent_mask:
            self._intent_input = {k: torch.zeros(b, d, device=dev) for k, d in self.config.intent_branch_dims.items()}
        else:
            self._intent_input = {
                k: torch.cat([batch[f].reshape(b, -1).float() for f in keys], dim=-1)
                for k, keys in self.config.intent_branches.items()
            }

    @property
    def intent_encoder(self):
        return self.model.intent_encoder if isinstance(self.model, IntentACT) and self.model.use_intent else None

    def _with_intent(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Task / intent tokens: batch['task_id'] from hri.task_id, batch['intent'] from the contract fields intent.*
        (xi normalised; unless given) and batch['intent_keep']: group dropout in training mode, the configured
        `intent_keep` groups in evaluation mode (unless given)."""
        cfg = self.config
        if not isinstance(self.model, IntentACT) or not (self.model.use_intent or self.model.use_task):
            return batch
        batch = dict(batch)
        b, dev = batch['observation.state'].shape[0], batch['observation.state'].device
        if self.model.use_task and 'task_id' not in batch:
            batch['task_id'] = batch['hri.task_id'].to(dev).reshape(b).long()
        if self.model.use_instruction and 'instr_object' not in batch:
            batch['instr_object'] = batch['hri.instr_object'].to(dev).reshape(b).long()
            batch['instr_dest'] = batch['hri.instr_dest'].to(dev).reshape(b).long()
        enc = self.intent_encoder
        if enc is None:
            return batch
        if cfg.intent_version == 'v32':
            return self._with_intent_v32(batch, b, dev)
        if 'intent' not in batch:
            g = lambda k, n: batch[f'intent.{k}'].to(dev).float().reshape(b, n)
            S = cfg.intent_schema
            K, W, P = len(S['targets']), len(S['who']), len(S['phases'])
            batch['intent'] = dict(
                p_who=g('p_who', W),
                c_who=g('c_who', W),
                p_target=g('p_target', K),
                c_target=g('c_target', K),
                occupancy=g('occupancy', 7),
                tte=g('tte', 1),
                tte_std=g('tte_std', 1),
                phase=g('phase', P),
                confidence=g('confidence', 2),
                xi=enc.normalize_xi(batch['intent.xi'].to(dev).float()),
            )
        if batch.get('intent_keep') is None:
            if self.training and (cfg.intent_p_drop_group > 0 or cfg.intent_p_drop_all > 0):
                batch['intent_keep'] = enc.sample_keep(b, dev, cfg.intent_p_drop_group, cfg.intent_p_drop_all)
            elif not self.training and set(cfg.intent_keep) != set(INTENT_GROUPS):
                batch['intent_keep'] = {
                    gr: torch.full((b,), gr in cfg.intent_keep, dtype=torch.bool, device=dev) for gr in INTENT_GROUPS
                }
        return batch

    def _with_intent_v32(self, batch: dict, b: int, dev) -> dict:
        """Contract v3.2 fields intent.* -> batch['intent'] (raw: IntentEncoderV32 normalises xi / hand_hist) and
        batch['intent_keep']: token dropout in training, the configured `intent_keep` tokens in evaluation."""
        from intent_policy.intent.contract import field_shapes_v32

        cfg, enc = self.config, self.intent_encoder
        if 'intent' not in batch:
            batch['intent'] = {
                k: batch[f'intent.{k}'].to(dev).float().reshape((b,) + tuple(shape))
                for k, shape in field_shapes_v32(cfg.intent_schema).items()
            }
        if batch.get('intent_keep') is None:
            if self.training and (cfg.intent_p_drop_group > 0 or cfg.intent_p_drop_all > 0):
                batch['intent_keep'] = enc.sample_keep(b, dev, cfg.intent_p_drop_group, cfg.intent_p_drop_all)
            elif not self.training and set(cfg.intent_keep) != set(TOKENS_V32):
                batch['intent_keep'] = {
                    t: torch.full((b,), t in cfg.intent_keep, dtype=torch.bool, device=dev) for t in TOKENS_V32
                }
        return batch

    def set_ensemble_reset(self, star: float | None) -> None:
        """Intent v3.2, evaluation only (research_collab.md [removed, git e29ed0d] K9): clear the temporal-ensembling buffer when the decision
        reconstructed from the given belief switches from one valid target to another - per target kind
        (intent_schema target_kinds), the target whose share of its kind's belief is >= `star` (the condition's rule,
        early 0.7). The first decision does not reset. None: off."""
        self._reset_star = star

    def _maybe_reset_on_decision(self, batch: dict, ens) -> None:
        intent = batch.get('intent')
        if getattr(self, '_reset_star', None) is None or intent is None or 'p_target' not in intent:
            return
        S = self.config.intent_schema
        p = intent['p_target'][0].detach().float().cpu()
        T = S['targets']
        reset = False
        for kind, keys in S['target_kinds'].items():
            idx = [T.index(k) for k in keys if k in T]
            tot = float(p[idx].sum())
            if tot <= 0:
                continue
            j = max(idx, key=lambda i: float(p[i]))
            if float(p[j]) / tot >= self._reset_star:
                prev = self._decisions.get(kind)
                if prev is not None and prev != j:
                    reset = True
                self._decisions[kind] = j
        if reset:
            ens.reset()
            self.ensembler_resets += 1

    def _maybe_reset_ensembler(self, batch: dict) -> None:
        """§4.3: with temporal ensembling, clear the chunk buffer when the committed target or who changes, or when
        the target confidence first exceeds 0.8 after having been below it. v3.2: the decision rule of
        `set_ensemble_reset` when it is on."""
        intent = batch.get('intent')
        ens = (
            self._restricted_ensembler
            if self.config.action_mode == 'restricted'
            else getattr(self, 'temporal_ensembler', None)
        )
        if self.config.temporal_ensemble_coeff is not None and ens is not None:
            self._maybe_reset_on_decision(batch, ens)
        if intent is None or self.config.temporal_ensemble_coeff is None or ens is None or 'confidence' not in intent:
            return
        key = (int(intent['c_target'][0].argmax()), int(intent['c_who'][0].argmax()))
        conf = float(intent['confidence'][0, 0])
        reset = self._intent_key is not None and key != self._intent_key
        if conf >= 0.8 and self._conf_armed:
            reset, self._conf_armed = True, False
        elif conf < 0.8:
            self._conf_armed = True
        if reset:
            ens.reset()
            self.ensembler_resets += 1
        self._intent_key = key

    def reset(self):
        super().reset()
        self._restricted_queue = deque([], maxlen=self.config.n_action_steps)
        coeff = self.config.temporal_ensemble_coeff
        self._restricted_ensembler = ACTTemporalEnsembler(coeff, self.config.chunk_size) if coeff is not None else None
        self._intent_key, self._conf_armed, self.ensembler_resets = None, True, 0
        self._decisions = {}

    def set_temporal_ensemble(self, coeff: float | None) -> None:
        """Inference-time temporal ensembling (ACT, Zhao et al. 2023, Alg. 2); needs n_action_steps == 1."""
        if coeff is not None and self.config.n_action_steps != 1:
            raise ValueError('temporal ensembling needs n_action_steps == 1')
        self.config.temporal_ensemble_coeff = coeff
        if coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(coeff, self.config.chunk_size)
        self.reset()

    # ------------------------------------------------------------------ shared forward
    def _run_act(self, batch: dict[str, Tensor]):
        """One LeRobot ACT forward. Returns continuous chunk, (mu, log_sigma_x2) and latent h (fused h')."""
        self._set_intent(batch)
        batch = self._with_intent(batch)
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions, dist = self.model(batch)
        return actions, dist, self._latent

    def restricted_logits(self, batch: dict[str, Tensor]) -> Tensor:
        _, _, latent = self._run_act(batch)
        return self.restricted_head(latent)

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if self.config.action_mode == 'continuous':
            self._set_intent(batch)
            batch = self._with_intent(batch)
            dl = self.config.decision_loss
            if dl and dl.get('enabled') and 'decision_mask' in batch and self.training:
                return self._forward_decision(batch, float(dl['alpha']))
            return super().forward(batch)
        actions_hat, (mu, log_sigma_x2), latent = self._run_act(batch)
        logits = self.restricted_head(latent)  # (B, S, 9)
        key = self.config.restricted_label_key
        labels = batch[key].long().reshape(logits.shape[:2])  # (B, S)
        valid = ~batch[f'{key}_is_pad']
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction='none')
        ce = (ce * valid.reshape(-1)).sum() / valid.sum().clamp_min(1)
        with torch.no_grad():
            acc = ((logits.argmax(-1) == labels) & valid).sum() / valid.sum().clamp_min(1)
            acc0 = ((logits[:, 0].argmax(-1) == labels[:, 0]) & valid[:, 0]).sum() / valid[:, 0].sum().clamp_min(1)
        loss = ce
        info = {'ce_loss': ce.item(), 'chunk_accuracy': acc.item(), 'step0_accuracy': acc0.item()}
        if self.config.continuous_aux_weight > 0 and ACTION in batch:
            l1 = (
                F.l1_loss(batch[ACTION], actions_hat, reduction='none') * ~batch['action_is_pad'].unsqueeze(-1)
            ).mean()
            loss = loss + self.config.continuous_aux_weight * l1
            info['aux_l1_loss'] = l1.item()
        if self.config.use_vae and log_sigma_x2 is not None:
            kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
            loss = loss + kld * self.config.kl_weight
            info['kld_loss'] = kld.item()
        return loss, info

    def _forward_decision(self, batch: dict, alpha: float) -> tuple[Tensor, dict]:
        """M* decision-aware action loss (19/QĐ-HL III.3): L = sum_t w_t a_t / sum_t w_t / (chunk x dims) + kl_weight x KL
        with w_t = 1 + alpha m_t and a_t = the masked L1 sum of sample t (batch['decision_mask'] (B,) in {0, 1}).
        alpha = 0 gives exactly LeRobot's masked L1 (same normaliser: valid steps x action dims of the whole batch)."""
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions_hat, (mu, log_sigma_x2) = self.model(batch)
        err = (batch[ACTION] - actions_hat).abs()
        valid = (~batch['action_is_pad']).unsqueeze(-1).to(err.dtype)
        a = (err * valid).sum((1, 2))  # (B,)
        w = 1.0 + alpha * batch['decision_mask'].reshape(-1).to(err.dtype)
        has = (valid.sum((1, 2)) > 0).to(err.dtype)  # 35/QĐ-HL A4: a sample whose every step is masked (injected-error
        w = w * has  # mask) carries no loss, so it must not weigh in the normaliser either
        n_valid = (valid.sum() * err.shape[-1]).clamp_min(1)
        l1 = (w * a).sum() / w.sum().clamp_min(1e-8) * (has.sum().clamp_min(1) / n_valid)
        plain = a.sum() / n_valid
        info = {
            'l1_loss': plain.item(),
            'weighted_l1_loss': l1.item(),
            'decision_frac': batch['decision_mask'].float().mean().item(),
        }
        loss = l1
        if self.config.use_vae and log_sigma_x2 is not None:
            kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
            info['kld_loss'] = kld.item()
            loss = loss + kld * self.config.kl_weight
        return loss, info

    @torch.no_grad()
    def forecast_diagnostics(self, batch: dict, shuffle_perm: Tensor) -> dict:
        """Forecast-branch diagnostics on one preprocessed batch (19/QĐ-HL item 7), eval mode, z = 0 (ACT inference):
        z_H variance (over the batch, mean over tokens x dims) and its mean |value|, dead-unit ratio of the encoder FFN,
        decoder cross-attention mass on the forecast tokens vs their uniform share, and the action change (mean |delta| of
        the normalised chunk) when the forecast is replaced by another sample's (`shuffle_perm`, true-vs-shuffled) or
        masked (valid = 0). Sensitivity > 0 shows the output depends on the forecast; it does not show it is right."""
        fe = self.forecast_encoder
        was = self.training
        self.eval()
        out = {}
        b = dict(batch)
        if self.config.image_features:
            b[OBS_IMAGES] = [b[k] for k in self.config.image_features]
        attn = {}

        def pre(mod, args, kwargs):
            kwargs = dict(kwargs, need_weights=True)
            return args, kwargs

        def post(mod, args, kwargs, output):
            attn['w'] = output[1]

        layer = self.model.decoder.layers[-1].multihead_attn
        h1, h2 = (
            layer.register_forward_pre_hook(pre, with_kwargs=True),
            layer.register_forward_hook(post, with_kwargs=True),
        )
        try:
            act_true, _ = self.model(b)
        finally:
            h1.remove(), h2.remove()
        z = fe(b)
        out['zh_var'] = float(z.var(0, unbiased=False).mean())
        out['zh_abs_mean'] = float(z.abs().mean())
        if hasattr(fe, 'dead_unit_ratio'):
            out['dead_unit_ratio'] = fe.dead_unit_ratio()
        else:  # M1 MLP: ReLU after the first Linear
            x, valid = fe.features(b)
            pre_act = fe.mlp[0](torch.cat([x.flatten(1), (valid > 0.5).to(x.dtype)[:, None]], 1))
            out['dead_unit_ratio'] = float((pre_act.max(0).values <= 0).float().mean())
        w = attn['w']  # (B, chunk, S)
        n_1d = 1 + bool(self.config.robot_state_feature) + bool(self.config.env_state_feature)
        n_f = fe.n_tokens
        out['attn_mass_forecast'] = float(w[..., n_1d : n_1d + n_f].sum(-1).mean())
        out['attn_uniform_share'] = n_f / w.shape[-1]
        fk, vk = self.config.forecast_key, self.config.forecast_valid_key
        for name, alt in (
            ('shuffled', dict(b, **{fk: b[fk][shuffle_perm], vk: b[vk][shuffle_perm]})),
            ('masked', dict(b, **{fk: torch.zeros_like(b[fk]), vk: torch.zeros_like(b[vk])})),
        ):
            act, _ = self.model(alt)
            ok = (~b['action_is_pad']).unsqueeze(-1).to(act.dtype)
            out[f'sens_{name}'] = float(((act - act_true).abs() * ok).sum() / (ok.sum() * act.shape[-1]).clamp_min(1))
        self.train(was)
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_restricted_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Restricted logits for the whole chunk: (B, chunk_size, 9)."""
        self.eval()
        return self.restricted_logits(batch)

    @torch.no_grad()
    def select_restricted_action(self, batch: dict[str, Tensor]) -> dict:
        """Chunk execution with the same schemes as ACT's `select_action`: temporal ensembling of the
        predicted chunks (log-probabilities averaged with ACT's weights) when `temporal_ensemble_coeff` is
        set, otherwise a queue of `n_action_steps` predicted steps.

        Returns action_logits / action_probabilities (B, 9) and selected_action (B,).
        """
        self.eval()
        if self._restricted_ensembler is not None:
            batch = self._with_intent(batch)
            self._maybe_reset_ensembler(batch)
            logits = self._restricted_ensembler.update(self.predict_restricted_chunk(batch).log_softmax(-1))
            probs = logits.softmax(-1)
            return {'action_logits': logits, 'action_probabilities': probs, 'selected_action': probs.argmax(-1)}
        if len(self._restricted_queue) == 0:
            logits = self.predict_restricted_chunk(batch)[:, : self.config.n_action_steps]
            self._restricted_queue.extend(logits.transpose(0, 1))
        logits = self._restricted_queue.popleft()
        probs = logits.softmax(-1)
        return {'action_logits': logits, 'action_probabilities': probs, 'selected_action': probs.argmax(-1)}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        self._set_intent(batch)
        return super().predict_action_chunk(self._with_intent(batch))

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        if self.config.action_mode != 'continuous':
            raise RuntimeError(
                'select_action returns continuous actions; use select_restricted_action in restricted mode'
            )
        if self.config.temporal_ensemble_coeff is not None:
            self.eval()
            batch = self._with_intent(batch)
            self._maybe_reset_ensembler(batch)
        return super().select_action(batch)
