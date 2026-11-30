"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

# ============================================================
# Module: AuroraWithVQ
# - Wraps original Aurora with a VQ codebook in the latent space
# - Optionally adds semantic alignment loss (L_align) to a teacher encoder
# - Keeps the rest of the Aurora encoder/backbone/decoder pipeline unchanged
# ============================================================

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
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../../CodeFormer/basicsr/archs'))
from vqgan_arch import AuroraVQ
from aurora.model.aurora import Aurora, AuroraSmall

__all__ = ["AuroraWithVQ", "AuroraSmallWithVQ"]


class AuroraWithVQ(Aurora):
    """The Aurora model with integrated Vector Quantization.

    This version inherits from the original Aurora class and adds VQ layers
    at the Swin3D backbone bottleneck (after backbone encoder_layers, before
    backbone decoder_layers). VQ operates directly on bottleneck_dim (1024-dim)
    without projection layers to avoid information loss and gradient propagation issues.
    Architecture: encoder -> backbone(enc) -> VQ(1024-dim) -> backbone(dec) -> decoder.
    """

    # ----------------------------------------
    # Constructor: configure VQ + L_align head
    # ----------------------------------------
    def __init__(
        self,
        # VQ-specific parameters
        codebook_size: int = 512,
        vq_sigma: float = 0.25,
        # L_align parameters
        enable_align_loss: bool = False,
        align_proj_dim: int = None,  # If None, use embed_dim
        align_teacher_model: Optional[torch.nn.Module] = None,
        align_target_dim: Optional[int] = None,
        # Pass all other parameters to parent Aurora class
        **kwargs
    ) -> None:
        """Construct an instance of the Aurora model with VQ."""
        # Initialize parent Aurora class first (encoder/backbone/decoder)
        super().__init__(**kwargs)

        # Store VQ hyper-parameters
        self.codebook_size = codebook_size
        self.vq_sigma = vq_sigma
        self.enable_align_loss = enable_align_loss

        # Backbone encoder_layers output dimension: last layer has dim = embed_dim * 2^(num_encoder_layers-1)
        # For AuroraSmall: embed_dim=256, num_encoder_layers=3, so bottleneck_dim = 256 * 2^2 = 1024
        num_encoder_layers = len(self.backbone.encoder_layers)
        bottleneck_dim = self.backbone.embed_dim * (2 ** (num_encoder_layers - 1))
        encoder_dim = self.encoder.embed_dim

        # Removed projection layers: VQ now operates directly on bottleneck_dim (1024-dim)
        # This avoids information loss and gradient propagation issues from dimension reduction/expansion
        # Architecture: bottleneck (1024-dim) -> VQ (1024-dim) -> decoder

        # Initialize the 3D Vector Quantizer operating directly on bottleneck-dimension features
        # SoftVQAdapter will apply pre_ln and pre_proj (both input/output are bottleneck_dim)
        self.aurora_vq = AuroraVQ(
            codebook_size=codebook_size,
            emb_dim=bottleneck_dim,  # Use bottleneck dimension directly (no projection)
            sigma=vq_sigma
        )

        # Optional teacher encoder (e.g., Aurora 13B) for alignment target
        self.align_teacher_model = align_teacher_model
        self.align_target_dim = align_target_dim
        if self.align_teacher_model is not None:
            self.align_teacher_model.eval()
            for param in self.align_teacher_model.parameters():
                param.requires_grad = False
            teacher_embed_dim = getattr(self.align_teacher_model.encoder, "embed_dim", None)
            if teacher_embed_dim is not None:
                self.align_target_dim = teacher_embed_dim

        # If no teacher is provided, align to student encoder features
        if self.align_target_dim is None:
            self.align_target_dim = self.encoder.embed_dim

        # L_align: Projection MLP for semantic alignment
        # Projects quantized latent to match encoder/teacher feature dimension
        if self.enable_align_loss:
            proj_dim = align_proj_dim if align_proj_dim is not None else self.align_target_dim
            # Build MLP: bottleneck_dim -> proj_dim -> target_dim
            # Using a simple 2-layer MLP with ReLU activation
            # Note: Now quantized_feat is in bottleneck_dim (1024), not encoder_dim (256)
            self.align_projection = torch.nn.Sequential(
                torch.nn.Linear(bottleneck_dim, proj_dim, bias=False),
                torch.nn.ReLU(),
                torch.nn.Linear(proj_dim, self.align_target_dim, bias=False)
            )
        else:
            self.align_projection = None

    # ----------------------------------------
    # Forward: encoder -> backbone(enc) -> VQ(bottleneck) -> backbone(dec+concat) -> decoder
    # ----------------------------------------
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
        #    For debugging quantization quality, you can compare latent_feat
        #    (pre-quantization) with quantized_latent (post-quantization).
        #    Both tensors have shape [B, L, D]; the "2t" variable is one of the
        #    channels embedded into these latent tokens via surf token embeddings.
        latent_feat = self.encoder(
            batch,
            lead_time=lead_time_td,
        )  # Shape: (B, L, D)

        # 2. Run Swin3D backbone encoder to reach the bottleneck feature (mid-layer)
        #    Bottleneck is defined as: after backbone.encoder_layers, before backbone.decoder_layers
        #    Feature shape at bottleneck: (B, L, bottleneck_dim) where bottleneck_dim = backbone.embed_dim * 2^(num_encoder_layers-1)
        #    For AuroraSmall: bottleneck_dim = 256 * 2^2 = 1024
        with torch.autocast(device_type="cuda", dtype=torch.float16) if self.autocast else contextlib.nullcontext():
            from aurora.model.swin3d import lead_time_expansion

            _msg = "Input shape does not match patch size."
            assert latent_feat.shape[1] == patch_res[0] * patch_res[1] * patch_res[2], _msg

            all_enc_res, padded_outs = self.backbone.get_encoder_specs(patch_res)

            lead_hours = lead_time_td / timedelta(hours=1)
            lead_times = lead_hours * torch.ones(latent_feat.shape[0], dtype=torch.float32, device=latent_feat.device)
            c = self.backbone.time_mlp(lead_time_expansion(lead_times, self.backbone.embed_dim).to(dtype=latent_feat.dtype))

            skips = []
            x = latent_feat
            for i, layer in enumerate(self.backbone.encoder_layers):
                x, x_unscaled = layer(x, c, all_enc_res[i], rollout_step=batch.metadata.rollout_step)
                skips.append(x_unscaled)

            # 3. Extract bottleneck feature (no projection needed)
            #    Bottleneck dimension: backbone.embed_dim * 2^(num_encoder_layers-1) = 1024
            bottleneck_feat = x  # Shape: (B, L, bottleneck_dim) where bottleneck_dim = 1024

            # 4. Apply AuroraVQ (or SoftVQAdapter) directly on bottleneck feature
            #    SoftVQAdapter will apply pre_ln + pre_proj (both input/output are bottleneck_dim)
            ###########################
            # Codebook learns directly from Aurora backbone bottleneck (mid-layer)
            # No dimension reduction/expansion, avoiding information loss and gradient issues
            quantized_bottleneck, vq_loss, vq_stats = self.aurora_vq(bottleneck_feat)  # Shape: (B, L, bottleneck_dim)
            ###########################

            # 5. Continue backbone decoder from quantized bottleneck, then concat at the end
            x = quantized_bottleneck
            for i, layer in enumerate(self.backbone.decoder_layers):
                index = self.backbone.num_decoder_layers - i - 1
                x, _ = layer(
                    x,
                    c,
                    all_enc_res[index],
                    padded_outs[index - 1],
                    rollout_step=batch.metadata.rollout_step,
                )

                if 0 < i < self.backbone.num_decoder_layers - 1:
                    # For the intermediate stages, we use additive skip connections.
                    x = x + skips[index - 1]
                elif i == self.backbone.num_decoder_layers - 1:
                    # Final concat like in Pangu: output dim becomes (B, L, D*2)
                    x = torch.cat([x, skips[0]], dim=-1)

        # Optional debug statistic: global L2 difference between bottleneck latent (z_proj)
        # and quantized latent (z_q). This measures quantization error in the bottleneck space.
        try:
            with torch.no_grad():
                # 使用 vq_stats 中的 z_proj 和 z_q
                if vq_stats is not None and 'z_proj' in vq_stats and 'z_q' in vq_stats:
                    z_proj = vq_stats['z_proj']
                    z_q = vq_stats['z_q']
                    l2_diff = (z_proj - z_q).pow(2).mean().sqrt()
                else:
                    # Fallback: 比較 bottleneck 原始輸出 vs quantized bottleneck
                    l2_diff = (bottleneck_feat - quantized_bottleneck).pow(2).mean().sqrt()
                if vq_stats is None:
                    vq_stats = {}
                vq_stats["latent_l2_diff"] = l2_diff.detach()
        except Exception:
            # Never break forward due to debug instrumentation
            pass

        # 6. Determine alignment target (teacher encoder if supplied, otherwise student encoder features)
        #    Note: For alignment, we still use encoder features (not bottleneck) as target
        #    We'll project quantized bottleneck features to encoder dimension for alignment
        align_target_features = None
        if self.enable_align_loss:
            # Get encoder features for alignment target
            if self.align_teacher_model is not None:
                with torch.no_grad():
                    self.align_teacher_model.eval()
                    align_target_features = self.align_teacher_model.encoder(
                        batch,
                        lead_time=lead_time_td,
                    )
            else:
                # Use student encoder features as alignment target
                align_target_features = latent_feat  # Shape: (B, L, encoder_dim)
        align_target_detached = align_target_features.detach() if (self.enable_align_loss and align_target_features is not None) else None

        # 7. L_align: Compute semantic alignment loss
        #    Z_quant (bottleneck_dim) -> Projection -> Z_hat, align with Y* (teacher or encoder features)
        align_loss = None
        if self.enable_align_loss and self.align_projection is not None and align_target_detached is not None:
            # quantized_bottleneck is Z_quant from SoftVQ (pure quantized output in bottleneck_dim)
            # Project quantized latent to match encoder/teacher output dimension
            z_hat = self.align_projection(quantized_bottleneck)  # [B, L, target_dim]

            # L2 normalize both for cosine similarity
            z_hat_norm = torch.nn.functional.normalize(z_hat, p=2, dim=-1)
            y_star_norm = torch.nn.functional.normalize(align_target_detached, p=2, dim=-1)

            # Compute cosine similarity loss (maximize similarity = minimize negative similarity)
            # Mean over all dimensions except batch
            cosine_sim = (z_hat_norm * y_star_norm).sum(dim=-1)  # [B, L]
            align_loss = -cosine_sim.mean()  # Negative cosine similarity (minimize = maximize similarity)

            # Store align_loss in vq_stats for later use in loss computation
            if vq_stats is None:
                vq_stats = {}
            vq_stats['align_loss'] = align_loss

        # 8. Decoder reconstructs fields from quantized bottleneck features (directly in bottleneck dim)
        pred = self.decoder(
            x,
            batch,
            lead_time=lead_time_td,
            patch_res=patch_res,
        )

        # Post-process static variables: remove fake batch/history dims
        pred = dataclasses.replace(
            pred,
            static_vars={k: v[0, 0] for k, v in batch.static_vars.items()},
        )

        # Insert history dimension in prediction so it matches Aurora API
        pred = dataclasses.replace(
            pred,
            surf_vars={k: v[:, None] for k, v in pred.surf_vars.items()},
            atmos_vars={k: v[:, None] for k, v in pred.atmos_vars.items()},
        )

        return pred, vq_loss, vq_stats

    # ----------------------------------------
    # Checkpoint utilities with VQ-aware loading
    # ----------------------------------------
    def load_checkpoint_local(self, path: str, strict: bool = True) -> None:
        """Load a checkpoint directly from a file."""
        # Assume that all parameters are either on the CPU or on the GPU.
        device = next(self.parameters()).device

        d = torch.load(path, map_location=device, weights_only=True)

        # You can safely ignore all cumbersome processing below.
        # We modified the model after we trained it; the code below
        # manually adapts the checkpoints so they stay compatible.

        # Remove possibly prefix from the keys (old checkpoints had 'net.' prefix).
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
        """Adapt a checkpoint with smaller `max_history_size` to a model with a larger one."""
        for name, weight in list(checkpoint.items()):
            # We only need to adapt the patch embedding in the encoder.
            enc_surf_embedding = name.startswith("encoder.surf_token_embeds.weights.")
            enc_atmos_embedding = name.startswith("encoder.atmos_token_embeds.weights.")
            if enc_surf_embedding or enc_atmos_embedding:
                # This is mainly for future-proofing when history size changes.
                if not (weight.shape[2] <= self.max_history_size):
                    raise AssertionError(
                        f"Cannot load checkpoint with `max_history_size` {weight.shape[2]} "
                        f"into model with `max_history_size` {self.max_history_size}."
                    )

                # Initialize the new weight tensor with extra history dimension.
                new_weight = torch.zeros(
                    (weight.shape[0], 1, self.max_history_size, weight.shape[3], weight.shape[4]),
                    device=weight.device,
                    dtype=weight.dtype,
                )
                # Copy the existing weights to the new tensor by duplicating along history dim.
                new_weight[:, :, : weight.shape[2]] = weight

                checkpoint[name] = new_weight

    def configure_activation_checkpointing(self):
        """Configure activation checkpointing on Swin3D blocks only."""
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
    # VQ
    codebook_size=512,
    vq_sigma=0.25,
)