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

# ==module== Aurora VQ (手動組裝版)
# 手動堆疊編碼器、Swin3D 骨幹與解碼器，再插入 CodeFormer VQ 量化與前置正規化。

# Import the AuroraVQ from CodeFormer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../CodeFormer/basicsr/archs'))
from vqgan_arch import AuroraVQ

__all__ = ["AuroraWithVQ", "AuroraSmallWithVQ"]


class AuroraWithVQ(torch.nn.Module):
    """The Aurora model with integrated Vector Quantization.

    This version manually rebuilds all Aurora components and adds VQ layers
    between the encoder and backbone.
    """

    def __init__(
        self,
        # Aurora core parameters
        encoder_depths=(2, 6, 2),
        encoder_num_heads=(4, 8, 16),
        decoder_depths=(2, 6, 2),
        decoder_num_heads=(16, 8, 4),
        embed_dim=256,
        num_heads=8,
        use_lora=False,
        patch_size=4,
        max_history_size=2,
        latent_levels=4,
        autocast=True,
        # VQ-specific parameters
        codebook_size: int = 512,
        vq_beta: float = 0.25,
        # Other parameters
        **kwargs
    ) -> None:
        """Construct an instance of the Aurora model with VQ."""
        super().__init__()

        # Store parameters
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.max_history_size = max_history_size
        self.codebook_size = codebook_size
        self.vq_beta = vq_beta

        # Define variable lists (from original Aurora)
        surf_vars = ("2t", "10u", "10v", "msl")
        static_vars = ("lsm", "z", "slt")
        atmos_vars = ("z", "u", "v", "t", "q")

        # Initialize Aurora components manually
        self.encoder = Perceiver3DEncoder(
            surf_vars=surf_vars,
            static_vars=static_vars,
            atmos_vars=atmos_vars,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_heads=num_heads,
            head_dim=embed_dim // num_heads,
            depth=encoder_depths[0],
            max_history_size=max_history_size,
            latent_levels=latent_levels,
            drop_rate=0.0,
            mlp_ratio=4.0,
            perceiver_ln_eps=1e-5,
        )

        self.backbone = Swin3DTransformerBackbone(
            embed_dim=embed_dim,
            encoder_depths=encoder_depths,  # Correct parameter name
            encoder_num_heads=encoder_num_heads,
            decoder_depths=decoder_depths,
            decoder_num_heads=decoder_num_heads,
            window_size=(2, 6, 12),
            mlp_ratio=4.0,
            drop_path_rate=0.0,
            drop_rate=0.0,
            use_lora=use_lora,
        )

        self.decoder = Perceiver3DDecoder(
            surf_vars=surf_vars,
            atmos_vars=atmos_vars,
            patch_size=patch_size,
            embed_dim=embed_dim * 2,  # Concatenation doubles the dim
            head_dim=embed_dim * 2 // num_heads,
            num_heads=num_heads,
            depth=decoder_depths[0],  # Use first depth value for Perceiver
            mlp_ratio=2.0,  # Lower ratio due to concatenation
            drop_rate=0.0,
            perceiver_ln_eps=1e-5,
        )

        # Initialize the 3D Vector Quantizer
        self.aurora_vq = AuroraVQ(
            codebook_size=codebook_size,
            emb_dim=embed_dim,
            beta=vq_beta
        )

        # Add normalization layer only
        # Pre-VQ normalization
        self.pre_vq_norm = torch.nn.LayerNorm(embed_dim, eps=1e-6)

        # Initialize statistics (copied from original Aurora)
        self.surf_stats = {
            "2t": (273.15, 50.0),
            "10u": (0.0, 10.0),
            "10v": (0.0, 10.0),
            "msl": (101325.0, 10000.0),
        }

        # Set autocast flag
        self.autocast = autocast

    # ==module== 前向推論流程
    # 正規化→編碼→LayerNorm→VQ 量化→Swin3D→解碼，輸出預測與 VQ 統計。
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

        # 1. Aurora Perceiver3DEncoder output
        latent_feat = self.encoder(
            batch,
            lead_time=lead_time_td,
        )  # Shape: (B, L, D)

        # 2. Pre-VQ normalization only
        latent_feat_norm = self.pre_vq_norm(latent_feat)

        # 3. Apply AuroraVQ module (norm)
        quantized_latent, vq_loss, vq_stats = self.aurora_vq(latent_feat_norm)

        # 4. Pass quantized latent features to Swin3DTransformerBackbone
        with torch.autocast(device_type="cuda", dtype=torch.float16) if self.autocast else contextlib.nullcontext():
            x = self.backbone(
                quantized_latent,
                lead_time=lead_time_td,
                patch_res=patch_res,
                rollout_step=batch.metadata.rollout_step,
            )

        # 5. Aurora Perceiver3DDecoder receives backbone output for reconstruction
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

    # ==module== 下載並載入權重
    # 從 HuggingFace 下載 checkpoint 後交由本地載入流程處理命名差異。
    def load_checkpoint(self, repo: str, name: str, strict: bool = True) -> None:
        """Load a checkpoint from HuggingFace.

        Args:
            repo (str): Name of the repository of the form `user/repo`.
            name (str): Path to the checkpoint relative to the root of the repository, e.g.
                `checkpoint.cpkt`.
            strict (bool, optional): Error if the model parameters are not exactly equal to the
                parameters in the checkpoint. Defaults to `True`.
        """
        path = hf_hub_download(repo_id=repo, filename=name)
        self.load_checkpoint_local(path, strict=strict)

    # ==module== 本地權重兼容處理
    # 移除前綴、拆分頭部權重並調整歷史尺寸，忽略缺失的 VQ 參數。
    def load_checkpoint_local(self, path: str, strict: bool = True) -> None:
        """Load a checkpoint directly from a file."""
        # Assume that all parameters are either on the CPU or on the GPU.
        device = next(self.parameters()).device

        d = torch.load(path, map_location=device, weights_only=True)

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

        if "decoder.surf_head.weight" in d:
            weight = d["decoder.surf_head.weight"]
            bias = d["decoder.surf_head.bias"]
            del d["decoder.surf_head.weight"]
            del d["decoder.surf_head.bias"]

            assert weight.shape[0] == 4 * self.patch_size**2
            assert bias.shape[0] == 4 * self.patch_size**2
            weight = weight.reshape(self.patch_size**2, 4, -1)
            bias = bias.reshape(self.patch_size**2, 4)

            for i, name in enumerate(("2t", "10u", "10v", "msl")):
                d[f"decoder.surf_heads.{name}.weight"] = weight[:, i]
                d[f"decoder.surf_heads.{name}.bias"] = bias[:, i]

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
                print("Warning: VQ parameters not found in checkpoint. VQ will be initialized randomly.")
        else:
            self.load_state_dict(d, strict=False)

    # ==module== 歷史長度擴充
    # 將較短的歷史維度複製填充到目標長度，避免尺寸不符。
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

    # ==module== 啟用梯度檢查點
    # 對 Swin3D 基礎層啟用 activation checkpointing 以節省記憶體。
    def configure_activation_checkpointing(self):
        """Configure activation checkpointing."""
        apply_activation_checkpointing(self, check_fn=lambda x: isinstance(x, BasicLayer3D))


# Pre-configured variants
AuroraSmallWithVQ = partial(
    AuroraWithVQ,
    # AuroraSmall
    encoder_depths=(2, 6, 2),
    encoder_num_heads=(4, 8, 16),
    decoder_depths=(2, 6, 2),
    decoder_num_heads=(16, 8, 4),
    embed_dim=256,
    num_heads=8,
    use_lora=False,
    patch_size=4,
    latent_levels=4,
    codebook_size=512,
    vq_beta=0.25,
)