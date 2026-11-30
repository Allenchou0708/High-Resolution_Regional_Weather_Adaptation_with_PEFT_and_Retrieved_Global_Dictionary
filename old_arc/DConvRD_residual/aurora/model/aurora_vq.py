"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import contextlib
import dataclasses
import warnings
from datetime import timedelta
from functools import partial
from typing import Optional

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
)

from aurora.batch import Batch
from aurora.model.decoder import Perceiver3DDecoder
from aurora.model.encoder import Perceiver3DEncoder
from aurora.model.dora import DoRAMode
from aurora.model.swin3d import BasicLayer3D, Swin3DTransformerBackbone

# Import the AuroraVQ from CodeFormer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../CodeFormer/basicsr/archs'))
from vqgan_arch import AuroraVQ

# Import the original Aurora classes
from aurora.model.aurora import Aurora, AuroraSmall

from .dconv_vq import VQDConv
from einops import rearrange

__all__ = ["AuroraWithVQ", "AuroraSmallWithVQ"]


class AuroraWithVQ(Aurora):
    """The Aurora model with integrated Vector Quantization.

    This version inherits from the original Aurora class and adds VQ layers
    between the encoder and backbone.
    """

    def __init__(
        self,
        # VQ-specific parameters
        codebook_size: int = 512,
        vq_sigma: float = 0.25,
        # VQDConv parameters
        use_vq_dconv: bool = False,
        vq_dconv_atoms: int = 128,
        # RD-module alignment: RD weighted mixing coefficient
        lambda_rd: float = 0.8,  # RD weight for baseline X, default 0.5 (fair initialization for balanced start)
        # Pass all other parameters to parent Aurora class
        **kwargs
    ) -> None:
        """Construct an instance of the Aurora model with VQ.

        RD-module alignment: F = λ_RD·X + (1-λ_RD)·Z_VQ
        where X is encoder output (baseline) and Z_VQ is dictionary feature (D_out).
        """
        # Initialize parent Aurora class first
        super().__init__(**kwargs)

        # Store VQ parameters
        self.codebook_size = codebook_size
        self.vq_sigma = vq_sigma
        self.use_vq_dconv = use_vq_dconv
        self.vq_dconv_atoms = vq_dconv_atoms

        # Learnable scaling factor for RD mixing (parameter renamed to lambda_rd)
        # Initialize with s_init = logit(lambda_rd) so that sigmoid(s_init) == lambda_rd
        _lambda_rd = float(lambda_rd)
        _lambda_rd = max(1e-6, min(1.0 - 1e-6, _lambda_rd))
        s_init = torch.logit(torch.tensor(_lambda_rd, dtype=torch.float32))
        self.lambda_rd = nn.Parameter(s_init.reshape(1))

        # Initialize the 3D Vector Quantizer
        self.aurora_vq = AuroraVQ(
            codebook_size=codebook_size,
            emb_dim=self.encoder.embed_dim,  # Use encoder's embed_dim
            sigma=vq_sigma
        )

        # Add normalization layer only
        # Pre-VQ normalization
        self.pre_vq_norm = torch.nn.LayerNorm(self.encoder.embed_dim, eps=1e-6)

        # NOTE: legacy comment. The learnable fusion weight parameter is now named lambda_rd
        # Fixed lambda_rd provides consistent domain balancing, while learnable scaling
        # could introduce instability. The RD weighted mixing F = λ_RD·X + (1-λ_RD)·Z_VQ
        # already provides strong supervision through reconstruction loss.
        # (kept for reference)

        # 於 Encoder 與 Backbone 之間掛載 VQDConv（預設總是啟用）
        self.vq_dconv = VQDConv(
            in_channels=self.backbone.embed_dim * 4,
            atoms=vq_dconv_atoms,
        )

    def forward_baseline(self, batch: Batch, leadtime: int = 24) -> Batch:
        """Baseline forward pass without VQDConv and RD module.

        Path: [t-1, t] -> Encoder -> Backbone (merged LoRA only) -> Decoder -> baseline_pred_t+leadtime
        """
        # Get the first parameter. We'll derive the data type and device from this parameter.
        p = next(self.parameters())
        batch = batch.type(p.dtype)
        batch = batch.normalise(surf_stats=self.surf_stats)
        batch = batch.crop(patch_size=self.patch_size)
        batch = batch.to(p.device)

        H, W = batch.spatial_shape
        patch_res = (
            self.encoder.latent_levels,
            H // self.encoder.patch_size,
            W // self.encoder.patch_size,
        )

        # Insert batch and history dimension for static variables.
        B, T = next(iter(batch.surf_vars.values())).shape[:2]
        batch = dataclasses.replace(
            batch,
            static_vars={k: v[None, None].repeat(B, T, 1, 1) for k, v in batch.static_vars.items()},
        )

        lead_time_td = timedelta(hours=leadtime)

        # 1. Encoder output
        latent_feat = self.encoder(
            batch,
            lead_time=lead_time_td,
        )  # Shape: (B, L, D)

        # 2. Backbone (without VQDConv and RD, only merged LoRA)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext():
            x = self.backbone(
                latent_feat,  # Direct encoder output, no VQDConv/RD
                lead_time=lead_time_td,
                patch_res=patch_res,
                rollout_step=batch.metadata.rollout_step,
            )

        # 3. Decoder
        pred = self.decoder(
            x,
            batch,
            lead_time=lead_time_td,
            patch_res=patch_res,
        )

        # Remove batch and history dimension from static variables.
        pred = dataclasses.replace(
            pred,
            static_vars={k: v[0, 0] for k, v in batch.static_vars.items()},
        )

        # Insert history dimension in prediction.
        pred = dataclasses.replace(
            pred,
            surf_vars={k: v[:, None] for k, v in pred.surf_vars.items()},
            atmos_vars={k: v[:, None] for k, v in pred.atmos_vars.items()},
        )

        return pred

    def forward(self, batch: Batch, leadtime: int = 24, return_baseline: bool = False) -> tuple[Batch, torch.Tensor, dict] | tuple[tuple[Batch, Batch], torch.Tensor, dict]:
        """Forward pass with VQ integration.

        Args:
            batch: Input batch
            leadtime: Lead time in hours
            return_baseline: If True, also return baseline prediction (without VQDConv/RD)

        Returns:
            If return_baseline=False: (pred, vq_loss, vq_stats)
            If return_baseline=True: ((pred, baseline_pred), vq_loss, vq_stats)
        """
        # Get the first parameter. We'll derive the data type and device from this parameter.
        p = next(self.parameters())
        batch = batch.type(p.dtype)
        batch = batch.normalise(surf_stats=self.surf_stats)
        batch = batch.crop(patch_size=self.patch_size)
        batch = batch.to(p.device)

        H, W = batch.spatial_shape
        patch_res = (
            self.encoder.latent_levels,
            H // self.encoder.patch_size,
            W // self.encoder.patch_size,
        )

        # Insert batch and history dimension for static variables.
        B, T = next(iter(batch.surf_vars.values())).shape[:2]
        batch = dataclasses.replace(
            batch,
            static_vars={k: v[None, None].repeat(B, T, 1, 1) for k, v in batch.static_vars.items()},
        )

        lead_time_td = timedelta(hours=leadtime)

        # 1. Aurora Perceiver3DEncoder output (inherited from parent)
        # X: baseline feature from encoder
        latent_feat = self.encoder(
            batch,
            lead_time=lead_time_td,
        )  # Shape: (B, L, D) - This is X (baseline)

        # Compute baseline prediction if requested
        baseline_pred = None
        if return_baseline:
            # Baseline path: Encoder -> Backbone (no VQDConv/RD) -> Decoder
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext():
                baseline_backbone_out = self.backbone(
                    latent_feat,
                    lead_time=lead_time_td,
                    patch_res=patch_res,
                    rollout_step=batch.metadata.rollout_step,
                )
            baseline_pred = self.decoder(
                baseline_backbone_out,
                batch,
                lead_time=lead_time_td,
                patch_res=patch_res,
            )
            # Format baseline_pred same as pred
            baseline_pred = dataclasses.replace(
                baseline_pred,
                static_vars={k: v[0, 0] for k, v in batch.static_vars.items()},
            )
            baseline_pred = dataclasses.replace(
                baseline_pred,
                surf_vars={k: v[:, None] for k, v in baseline_pred.surf_vars.items()},
                atmos_vars={k: v[:, None] for k, v in baseline_pred.atmos_vars.items()},
            )

        # 2.（可選）SoftVQ 正規化（保留但不參與融合）
        latent_feat_norm = self.pre_vq_norm(latent_feat).contiguous()

        # 3. VQDConv：Encoder → VQDConv（區域增強、字典檢索）
        H, W = batch.spatial_shape
        patch_res = (
            self.encoder.latent_levels,
            H // self.encoder.patch_size,
            W // self.encoder.patch_size,
        )
        c1, h, w = patch_res
        x_reshaped = rearrange(latent_feat, 'b (h w c1) c2 -> b (c1 c2) h w', c1=c1, h=h, w=w)

        vq_out = self.vq_dconv(x_reshaped)
        if isinstance(vq_out, (tuple, list)) and len(vq_out) >= 2:
            prior, r_cg = vq_out[0], vq_out[1]
            dconv_stats = vq_out[2] if len(vq_out) >= 3 and isinstance(vq_out[2], dict) else None
        else:
            prior, r_cg, dconv_stats = vq_out, None, None
        z_vq = rearrange(prior, 'b (c1 c2) h w -> b (h w c1) c2', c1=c1)

        # 4. RD 模組：可學縮放（Sigmoid (0,1)）
        scale_x = torch.sigmoid(self.lambda_rd).to(latent_feat.device)
        scale_z = 1.0 - scale_x
        fused_latent = scale_x * latent_feat + scale_z * z_vq

        # 記錄中間張量
        self.last_encoder_output = latent_feat
        self.last_dict_output = z_vq

        # 關閉 VQ 損失（避免懲罰 Z_VQ 能力）並補齊 vq_stats.indices 供使用度/困惑度統計
        vq_loss = torch.tensor(0.0, device=latent_feat.device)
        vq_stats = None
        try:
            if isinstance(dconv_stats, dict) and ('indices_hw' in dconv_stats):
                idx_hw = dconv_stats['indices_hw']  # (B, h, w)
                # 將每個空間位置的索引複製到 c1 個層級，對齊 [B, 1, L]
                idx_expand = idx_hw[:, None, :, :].repeat(1, c1, 1, 1)   # (B, c1, h, w)
                indices_tokens = rearrange(idx_expand, 'b c1 h w -> b 1 (h w c1)')  # (B, 1, L)
                vq_stats = {
                    'indices': indices_tokens.to(torch.int32),
                    'avg_probs': dconv_stats.get('avg_probs', torch.tensor(0.0, device=latent_feat.device)),
                    'max_probs': dconv_stats.get('max_probs', torch.tensor(0.0, device=latent_feat.device)),
                }
        except Exception:
            vq_stats = None

        # 5. Pass fused latent features to Swin3DTransformerBackbone (inherited from parent)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext():
            x = self.backbone(
                fused_latent,
                lead_time=lead_time_td,
                patch_res=patch_res,
                rollout_step=batch.metadata.rollout_step,
            )

        # 6. Aurora Perceiver3DDecoder receives backbone output for reconstruction (inherited from parent)
        pred = self.decoder(
            x,
            batch,
            lead_time=lead_time_td,
            patch_res=patch_res,
        )

        # Remove batch and history dimension from static variables.
        pred = dataclasses.replace(
            pred,
            static_vars={k: v[0, 0] for k, v in batch.static_vars.items()},
        )

        # Insert history dimension in prediction. The time should already be right.
        pred = dataclasses.replace(
            pred,
            surf_vars={k: v[:, None] for k, v in pred.surf_vars.items()},
            atmos_vars={k: v[:, None] for k, v in pred.atmos_vars.items()},
        )

        if return_baseline:
            return (pred, baseline_pred), vq_loss, vq_stats
        else:
            return pred, vq_loss, vq_stats

    def load_vq_codebook(self, codebook_path: str):
        """載入預訓練的 VQ codebook 到外掛的 VQDConv"""
        if not hasattr(self, 'vq_dconv'):
            raise ValueError("VQDConv is not enabled/initialized. Set use_vq_dconv=True.")

        codebook = torch.load(codebook_path, map_location='cpu')
        if isinstance(codebook, dict):
            if 'aurora_vq.embedding.weight' in codebook:
                codebook_tensor = codebook['aurora_vq.embedding.weight']
            elif 'model_state_dict' in codebook:
                state_dict = codebook['model_state_dict']
                if 'aurora_vq.embedding.weight' in state_dict:
                    codebook_tensor = state_dict['aurora_vq.embedding.weight']
                else:
                    raise KeyError("VQ codebook not found in checkpoint")
            else:
                raise KeyError("Invalid checkpoint format")
        else:
            codebook_tensor = codebook

        emb = codebook_tensor
        shape = tuple(emb.shape)

        if len(shape) == 3 and shape[0] == 1:
            emb = emb.reshape(shape[1], shape[2])
        elif len(shape) == 2:
            if shape[1] == self.codebook_size and shape[0] != self.codebook_size:
                emb = emb.t().contiguous()
        else:
            raise ValueError(f"Unsupported codebook tensor shape: {shape}")

        if emb.shape[0] != self.codebook_size:
            raise ValueError(
                f"Codebook size mismatch: expected {self.codebook_size}, got {emb.shape[0]}"
            )

        self.vq_dconv.load_codebook_weights(emb)
        print(f"Successfully loaded VQ codebook from {codebook_path}")

    def load_checkpoint_local(self, path: str, strict: bool = True) -> None:
        """Load a checkpoint directly from a file."""
        # Assume that all parameters are either on the CPU or on the GPU.
        device = next(self.parameters()).device

        d = torch.load(path, map_location=device, weights_only=True)

        # You can safely ignore all cumbersome processing below. We modified the model after we
        # trained it. The code below manually adapts the checkpoints, so the checkpoints are
        # compatible with the new model.

        # Remove possibly prefix from the keys.
        for k, v in list(d.items()):
            if k.startswith("net."):
                del d[k]
                d[k[4:]] = v

        # Convert the ID-based parametrization to a name-based parametrization.
        if "encoder.surf_token_embeds.weight" in d:
            weight = d["encoder.surf_token_embeds.weight"]
            del d["encoder.surf_token_embeds.weight"]

            assert weight.shape[1] == 4 + 3
            for i, name in enumerate(("2t", "10u", "10v", "msl", "lsm", "z", "slt")):
                d[f"encoder.surf_token_embeds.weights.{name}"] = weight[:, [i]]

        if "encoder.atmos_token_embeds.weight" in d:
            weight = d["encoder.atmos_token_embeds.weight"]
            del d["encoder.atmos_token_embeds.weight"]

            assert weight.shape[1] == 5
            for i, name in enumerate(("z", "u", "v", "t", "q")):
                d[f"encoder.atmos_token_embeds.weights.{name}"] = weight[:, [i]]

        if "decoder.atmos_head.weight" in d:
            weight = d["decoder.atmos_head.weight"]
            bias = d["decoder.atmos_head.bias"]
            del d["decoder.atmos_head.weight"]
            del d["decoder.atmos_head.bias"]

            assert weight.shape[0] == 5 * self.patch_size**2
            assert bias.shape[0] == 5 * self.patch_size**2
            weight = weight.reshape(self.patch_size**2, 5, -1)
            bias = bias.reshape(self.patch_size**2, 5)

            for i, name in enumerate(("z", "u", "v", "t", "q")):
                d[f"decoder.atmos_heads.{name}.weight"] = weight[:, i]
                d[f"decoder.atmos_heads.{name}.bias"] = bias[:, i]

        # Check if the history size is compatible and adjust weights if necessary.
        current_history_size = d["encoder.surf_token_embeds.weights.2t"].shape[2]
        if self.max_history_size > current_history_size:
            self.adapt_checkpoint_max_history_size(d)
        elif self.max_history_size < current_history_size:
            raise AssertionError(
                f"Cannot load checkpoint with `max_history_size` {current_history_size} "
                f"into model with `max_history_size` {self.max_history_size}."
            )

        # Load state dict, but ignore VQ parameters if they don't exist in checkpoint
        if strict:
            self.load_state_dict(d, strict=False)
            # Check if VQ parameters were loaded
            vq_params_loaded = any(k.startswith('aurora_vq.') for k in d.keys())
            if not vq_params_loaded:
                print("[Warning] VQ params not found in checkpoint, will be initialized randomly.")
        else:
            self.load_state_dict(d, strict=False)

    def adapt_checkpoint_max_history_size(self, checkpoint: dict[str, torch.Tensor]) -> None:
        """Adapt a checkpoint with smaller `max_history_size` to a model with a larger
        `max_history_size` than the current model."""
        for name, weight in list(checkpoint.items()):
            # We only need to adapt the patch embedding in the encoder.
            enc_surf_embedding = name.startswith("encoder.surf_token_embeds.weights.")
            enc_atmos_embedding = name.startswith("encoder.atmos_token_embeds.weights.")
            if enc_surf_embedding or enc_atmos_embedding:
                # This shouldn't get called with current logic but leaving here for future proofing
                # and in cases where its called outside current context.
                if not (weight.shape[2] <= self.max_history_size):
                    raise AssertionError(
                        f"Cannot load checkpoint with `max_history_size` {weight.shape[2]} "
                        f"into model with `max_history_size` {self.max_history_size}."
                    )

                # Initialize the new weight tensor.
                new_weight = torch.zeros(
                    (weight.shape[0], 1, self.max_history_size, weight.shape[3], weight.shape[4]),
                    device=weight.device,
                    dtype=weight.dtype,
                )
                # Copy the existing weights to the new tensor by duplicating the histories provided
                # into any new history dimensions. The rest remains at zero.
                new_weight[:, :, : weight.shape[2]] = weight

                checkpoint[name] = new_weight

    def configure_activation_checkpointing(self):
        """Configure activation checkpointing."""
        apply_activation_checkpointing(self, check_fn=lambda x: isinstance(x, BasicLayer3D))


# Pre-configured variants
AuroraSmallWithVQ = partial(
    AuroraWithVQ,
    # 繼承 AuroraSmall
    encoder_depths=(2, 6, 2),
    encoder_num_heads=(4, 8, 16),
    decoder_depths=(2, 6, 2),
    decoder_num_heads=(16, 8, 4),
    embed_dim=256,
    num_heads=8,
    use_lora=False,
    codebook_size=512,
    vq_sigma=0.25,
    lambda_rd=0.8,  # RD-module alignment: default weighted mixing coefficient (fair initialization)
)