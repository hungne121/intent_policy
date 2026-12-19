"""LeRobot ACT with task and intent tokens (INTENT_ACT_GUIDE_v2.md [removed, git e29ed0d] §4.1, §4.5).

Changes to LeRobot's `ACT` (the original ACT's detr_vae.py / transformer.py changes of the guide):
  * transformer encoder input  [latent, robot_state, (env_state), TASK, WHO, TARGET, C_TARGET, OCC, TIME, XI_1..M,
    image tokens...] (`encoder_1d_feature_pos_embed` grows by the number of extra tokens),
  * CVAE encoder input         [cls, robot_state, extra tokens, action_sequence] when `in_cvae` and the VAE is used
    (the restricted head trains without the VAE: the CVAE part is then unused, logged by train_policy),
  * optional FiLM of every camera's backbone feature map by the intent tokens (`film`).
  * intent v3.2 (`intent_cfg['version'] == 'v32'`, docs/intent_act/INTENT_ACT_v3.2.md §5): 6 tokens from
    IntentEncoderV32 with a key padding mask applied in the encoder self-attention and in the decoder cross-attention
    (`decode_masked`, LeRobot's ACTDecoder with the mask); never in the CVAE encoder. v3.2 conditioning study (§5.3):
    `film` modulates every ResNet stage by the intent tokens (IntentFiLMV32), `config.image_p_drop` drops all image
    tokens of a training sample (modality dropout) through the same key padding mask.
With neither task nor intent tokens the module is exactly LeRobot's ACT (same modules, initialisation, RNG use) and
`forward` is LeRobot's own `ACT.forward`.

Inputs through the batch: `batch['task_id']` (B,) long, `batch['intent']` = contract fields (xi normalised) and
optionally `batch['intent_keep']` = {group: BoolTensor (B,)}.

M1 forecast token (07/QĐ-HL D, `forecast_cfg`): one more extra token z_H from policies/forecast_token.ForecastEncoder,
read from the raw batch keys observation.human_forecast / observation.forecast_valid (+ observation.state for the TCP);
it goes through the same path as the intent tokens: transformer encoder input after the state token (its own learned
1-D position embedding) and, with `in_cvae`, the CVAE encoder.
"""

import einops
import torch
from lerobot.policies.act.modeling_act import ACT, create_sinusoidal_pos_embedding
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
from torch import Tensor, nn

from intent_policy.policies.forecast_token import make_forecast_encoder
from intent_policy.policies.intent_encoder import IntentEncoder, IntentFiLM
from intent_policy.policies.intent_encoder_v32 import IntentEncoderUnified, IntentEncoderV32, IntentFiLMV32


def decode_masked(
    decoder,
    x: Tensor,
    encoder_out: Tensor,
    decoder_pos_embed: Tensor,
    encoder_pos_embed: Tensor,
    memory_mask: Tensor | None,
) -> Tensor:
    """LeRobot's ACTDecoder.forward with a key padding mask (B, S) on the encoder output in the cross-attention."""
    for layer in decoder.layers:
        skip = x
        if layer.pre_norm:
            x = layer.norm1(x)
        q = k = layer.maybe_add_pos_embed(x, decoder_pos_embed)
        x = layer.self_attn(q, k, value=x)[0]
        x = skip + layer.dropout1(x)
        if layer.pre_norm:
            skip = x
            x = layer.norm2(x)
        else:
            x = layer.norm1(x)
            skip = x
        x = layer.multihead_attn(
            query=layer.maybe_add_pos_embed(x, decoder_pos_embed),
            key=layer.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            value=encoder_out,
            key_padding_mask=memory_mask,
        )[0]
        x = skip + layer.dropout2(x)
        if layer.pre_norm:
            skip = x
            x = layer.norm3(x)
        else:
            x = layer.norm2(x)
            skip = x
        x = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
        x = skip + layer.dropout3(x)
        if not layer.pre_norm:
            x = layer.norm3(x)
    return decoder.norm(x) if decoder.norm is not None else x


class IntentACT(ACT):
    def __init__(
        self,
        config,
        intent_cfg: dict | None = None,
        n_tasks: int = 0,
        instruction: tuple[int, int] | None = None,
        forecast_cfg: dict | None = None,
    ):
        super().__init__(config)
        self.use_intent = intent_cfg is not None
        self.use_task = n_tasks > 0
        self.use_forecast = forecast_cfg is not None
        self.n_extra = 0
        if not (self.use_intent or self.use_task or self.use_forecast):
            return
        d = config.dim_model
        if self.use_task:
            self.task_emb = nn.Embedding(n_tasks, d)
            self.n_extra += 1
        self.use_instruction = self.use_task and instruction is not None
        if self.use_instruction:  # object / destination kind of the command, summed into the task token
            self.instr_object_emb, self.instr_dest_emb = (
                nn.Embedding(instruction[0], d),
                nn.Embedding(instruction[1], d),
            )
        cfg = intent_cfg or {}
        self.intent_v32 = self.use_intent and cfg.get('version', 'v2') == 'v32'
        if self.intent_v32 and cfg.get('repr', 'tokens') == 'unified':  # one token u_t (trial 2026-10-18)
            self.intent_encoder = IntentEncoderUnified(d, cfg['n_targets'], cfg['n_gestures'])
            self.n_extra += self.intent_encoder.n_tokens
        elif self.intent_v32:
            self.intent_encoder = IntentEncoderV32(
                d,
                cfg['n_targets'],
                cfg['n_who'],
                cfg['n_phases'],
                cfg['n_gestures'],
                cfg['n_waypoints'],
                cfg['n_joints'],
                cfg['hand_hist'],
                cfg.get('kp_dim', 3),
                n_fourier=cfg.get('n_fourier', 6),
                tte_max=cfg.get('tte_max', 3.0),
                target_init_std=cfg.get('target_init_std', 0.02),
            )
            self.n_extra += self.intent_encoder.n_tokens
        elif self.use_intent:
            self.intent_encoder = IntentEncoder(
                d,
                cfg['n_targets'],
                cfg['n_who'],
                cfg['n_phases'],
                cfg['n_waypoints'],
                cfg['n_joints'],
                cfg.get('kp_dim', 3),
                n_fourier=cfg.get('n_fourier', 6),
                tte_max=cfg.get('tte_max', 3.0),
            )
            self.n_extra += self.intent_encoder.n_tokens
        if self.use_forecast:
            if self.use_intent:
                raise ValueError('forecast token and intent tokens together are not supported')
            self.forecast_encoder = make_forecast_encoder(d, forecast_cfg)
            self.n_extra += self.forecast_encoder.n_tokens
            cfg = {'in_cvae': forecast_cfg.get('in_cvae', True)}
        # v3.2: intent never enters the CVAE encoder (the latent keeps the motion style, intent goes through the tokens)
        self.intent_in_cvae = bool(cfg.get('in_cvae', True)) and config.use_vae and not self.intent_v32
        n_1d = 1 + bool(config.robot_state_feature) + bool(config.env_state_feature)
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d + self.n_extra, d)  # LeRobot: Embedding(n_1d, d)
        if self.intent_in_cvae:
            n_vae = 1 + bool(config.robot_state_feature) + self.n_extra + config.chunk_size
            self.register_buffer('vae_encoder_pos_enc', create_sinusoidal_pos_embedding(n_vae, d).unsqueeze(0))
        film = self.use_intent and cfg.get('film') and config.image_features
        stages = self.intent_v32 or bool(cfg.get('film_stages'))  # v2 tokens may use the per-stage FiLM too
        self.intent_film = IntentFiLM(d, self.encoder_img_feat_input_proj.in_channels) if film and not stages else None
        self.intent_film_v32 = (
            IntentFiLMV32(
                d,
                self.intent_encoder.n_tokens,
                {
                    name: getattr(m[-1], 'conv3', m[-1].conv2).out_channels
                    for name, m in self.backbone.items()
                    if name.startswith('layer')
                },
            )
            if film and stages
            else None
        )
        self.image_p_drop = float(getattr(config, 'image_p_drop', 0.0))

    def extra_tokens(self, batch: dict) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """(B, n_extra, D) task + intent tokens, the intent tokens alone (for FiLM) and, for intent v3.2, the key
        padding mask of the extra tokens (B, n_extra), True = ignored (the task token never is)."""
        parts, intent_tok, masks = [], None, []
        if self.use_task:
            if 'task_id' not in batch:
                raise KeyError("task tokens are enabled but batch['task_id'] is missing")
            task = self.task_emb(batch['task_id'].long().reshape(-1))
            if self.use_instruction:
                task = (
                    task
                    + self.instr_object_emb(batch['instr_object'].long().reshape(-1))
                    + self.instr_dest_emb(batch['instr_dest'].long().reshape(-1))
                )
            parts.append(task[:, None])
            masks.append(torch.zeros(task.shape[0], 1, dtype=torch.bool, device=task.device))
        if self.use_intent:
            if 'intent' not in batch:
                raise KeyError("intent tokens are enabled but batch['intent'] is missing")
            if self.intent_v32:
                intent_tok, imask = self.intent_encoder(batch['intent'], batch.get('intent_keep'))
                masks.append(imask)
            else:
                intent_tok = self.intent_encoder(batch['intent'], batch.get('intent_keep'))
            parts.append(intent_tok)
        if self.use_forecast:
            parts.append(self.forecast_encoder(batch))
        mask = torch.cat(masks, dim=1) if self.intent_v32 else None
        return torch.cat(parts, dim=1), intent_tok, mask

    def backbone_features(self, img: Tensor, film: dict | None) -> Tensor:
        """LeRobot's backbone(img)['feature_map'], with each ResNet stage FiLM-ed by the intent when `film` is given."""
        if film is None:
            return self.backbone(img)['feature_map']
        x = img
        for name, module in self.backbone.items():  # IntermediateLayerGetter: conv1 ... layer4, in order
            x = module(x)
            if name in film:
                x = IntentFiLMV32.modulate(x, film[name])
        return x

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        if not (self.use_intent or self.use_task or self.use_forecast):
            return super().forward(batch)
        if self.config.use_vae and self.training:
            assert ACTION in batch, 'actions must be provided when using the variational objective in training mode.'

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        extra_tok, intent_tok, extra_mask = self.extra_tokens(batch)  # (B, N, D)
        if extra_mask is None and (self.intent_film_v32 is not None or (self.training and self.image_p_drop > 0)):
            extra_mask = torch.zeros(batch_size, extra_tok.shape[1], dtype=torch.bool, device=extra_tok.device)

        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, '1 d -> b 1 d', b=batch_size)
            parts = [cls_embed]
            if self.config.robot_state_feature:
                parts.append(self.vae_encoder_robot_state_input_proj(batch[OBS_STATE]).unsqueeze(1))
            if self.intent_in_cvae:
                parts.append(extra_tok)
            parts.append(self.vae_encoder_action_input_proj(batch[ACTION]))
            vae_encoder_input = torch.cat(parts, axis=1)
            pos_embed = self.vae_encoder_pos_enc.clone().detach()
            n_prefix = 1 + bool(self.config.robot_state_feature) + (self.n_extra if self.intent_in_cvae else 0)
            prefix_is_pad = torch.full((batch_size, n_prefix), False, device=batch[OBS_STATE].device)
            key_padding_mask = torch.cat([prefix_is_pad, batch['action_is_pad']], axis=1)
            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),
                pos_embed=pos_embed.permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)
            mu = latent_pdf_params[:, : self.config.latent_dim]
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
                batch[OBS_STATE].device
            )

        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        encoder_in_tokens.extend(list(extra_tok.permute(1, 0, 2)))  # N x (B, D)

        film = (
            self.intent_film_v32(intent_tok, extra_mask[:, -intent_tok.shape[1] :])
            if self.intent_film_v32 is not None
            else None
        )
        if self.config.image_features:
            for img in batch[OBS_IMAGES]:
                cam_features = self.backbone_features(img, film)
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
                if self.intent_film is not None:
                    cam_features = self.intent_film(cam_features, intent_tok)
                cam_features = self.encoder_img_feat_input_proj(cam_features)
                cam_features = einops.rearrange(cam_features, 'b c h w -> (h w) b c')
                cam_pos_embed = einops.rearrange(cam_pos_embed, 'b c h w -> (h w) b c')
                encoder_in_tokens.extend(list(cam_features))
                encoder_in_pos_embed.extend(list(cam_pos_embed))

        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)
        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),
            dtype=encoder_in_pos_embed.dtype,
            device=encoder_in_pos_embed.device,
        )
        if extra_mask is None:
            encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
            decoder_out = self.decoder(
                decoder_in,
                encoder_out,
                encoder_pos_embed=encoder_in_pos_embed,
                decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
            )
        else:  # v3.2: [latent, state, (env), extra..., images], only extras masked
            n_1d = 1 + bool(self.config.robot_state_feature) + bool(self.config.env_state_feature)
            n_img = encoder_in_tokens.shape[0] - n_1d - extra_mask.shape[1]
            img_mask = torch.zeros(batch_size, n_img, dtype=torch.bool, device=extra_mask.device)
            if self.training and self.image_p_drop > 0:  # modality dropout of the cameras (§5.3)
                img_mask |= (torch.rand(batch_size, device=extra_mask.device) < self.image_p_drop)[:, None]
            kpm = torch.cat(
                [torch.zeros(batch_size, n_1d, dtype=torch.bool, device=extra_mask.device), extra_mask, img_mask], dim=1
            )
            encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed, key_padding_mask=kpm)
            decoder_out = decode_masked(
                self.decoder,
                decoder_in,
                encoder_out,
                self.decoder_pos_embed.weight.unsqueeze(1),
                encoder_in_pos_embed,
                kpm,
            )
        decoder_out = decoder_out.transpose(0, 1)
        actions = self.action_head(decoder_out)
        return actions, (mu, log_sigma_x2)
