"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import contextlib
import dataclasses
import warnings
from datetime import timedelta
from functools import partial
from typing import Optional

import torch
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
        # Pass all other parameters to parent Aurora class
        **kwargs
    ) -> None:
        """Construct an instance of the Aurora model with VQ."""
        # Initialize parent Aurora class first
        super().__init__(**kwargs)

        # Store VQ parameters
        self.codebook_size = codebook_size
        self.vq_sigma = vq_sigma
        self.use_vq_dconv = use_vq_dconv
        self.vq_dconv_atoms = vq_dconv_atoms

        # Initialize the 3D Vector Quantizer
        self.aurora_vq = AuroraVQ(
            codebook_size=codebook_size,
            emb_dim=self.encoder.embed_dim,  # Use encoder's embed_dim
            sigma=vq_sigma
        )

        # Add normalization layer only
        # Pre-VQ normalization
        self.pre_vq_norm = torch.nn.LayerNorm(self.encoder.embed_dim, eps=1e-6)

        # self.pre_vq_proj = torch.nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim, bias=False)
        # self.post_vq_proj = torch.nn.Linear(self.encoder.embed_dim, self.encoder.embed_dim, bias=False)
        self.vq_scale = torch.nn.Parameter(torch.ones(1) * 0.5)  # Learnable scaling factor

        # 如果使用VQDConv，替換backbone為VQ版本
        if self.use_vq_dconv:
            # 動態導入以避免循環導入問題
            from .swin3d_vq import Swin3DTransformerBackboneWithVQ

            # 保存原始backbone的參數 - 只傳遞Swin3DTransformerBackbone支持的參數
            backbone_kwargs = {
                'embed_dim': self.backbone.embed_dim,
                'window_size': self.backbone.window_size,
                'mlp_ratio': self.backbone.mlp_ratio,
                'drop_path_rate': getattr(self.backbone, 'drop_path_rate', 0.1),
                'encoder_depths': getattr(self.backbone, 'encoder_depths', (2, 6, 2)),
                'decoder_depths': getattr(self.backbone, 'decoder_depths', (2, 6, 2)),
                'encoder_num_heads': getattr(self.backbone, 'encoder_num_heads', (4, 8, 16)),
                'decoder_num_heads': getattr(self.backbone, 'decoder_num_heads', (16, 8, 4)),
            }

            # 創建VQ版本的backbone
            self.backbone = Swin3DTransformerBackboneWithVQ(
                use_vq_dconv=True,
                vq_dconv_atoms=vq_dconv_atoms,
                **backbone_kwargs
            )

    def forward(self, batch: Batch, leadtime: int = 24) -> tuple[Batch, torch.Tensor, dict]:
        """Forward pass with VQ integration."""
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
        latent_feat = self.encoder(
            batch,
            lead_time=lead_time_td,
        )  # Shape: (B, L, D)

        # 2. Pre-VQ normalization only
        latent_feat_norm = self.pre_vq_norm(latent_feat)
        # latent_feat_proj = self.pre_vq_proj(latent_feat_norm)
        # Ensure contiguous memory layout before VQ to avoid view-related errors
        latent_feat_norm = latent_feat_norm.contiguous()

        # 3. Apply AuroraVQ module (norm)
        ###########################
        # quantized_latent, vq_loss, vq_stats = self.aurora_vq(latent_feat)
        quantized_latent, vq_loss, vq_stats = self.aurora_vq(latent_feat_norm)
        ###########################

        # quantized_latent_proj = self.post_vq_proj(quantized_latent)

        # Residual connection with learnable scaling
        ###########################
        # quantized_latent = latent_feat + self.vq_scale * quantized_latent_proj
        quantized_latent = latent_feat + self.vq_scale * quantized_latent
        ###########################

        # 4. Pass quantized latent features to Swin3DTransformerBackbone (inherited from parent)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext():
            x = self.backbone(
                quantized_latent,
                lead_time=lead_time_td,
                patch_res=patch_res,
                rollout_step=batch.metadata.rollout_step,
            )

        # 5. Aurora Perceiver3DDecoder receives backbone output for reconstruction (inherited from parent)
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

        return pred, vq_loss, vq_stats

    def load_vq_codebook(self, codebook_path: str):
        """載入預訓練的VQ codebook到VQDConv模組"""
        if not self.use_vq_dconv:
            raise ValueError("VQDConv is not enabled. Set use_vq_dconv=True to use this function.")

        # 載入codebook
        codebook = torch.load(codebook_path, map_location='cpu')

        # 如果是checkpoint格式，提取codebook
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

        # 載入到VQDConv
        self.backbone.vq_dconv.load_codebook_weights(codebook_tensor)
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
)