"""VQ版本的Swin3D模組，整合VQDConv加權組合"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from datetime import timedelta
from typing import Optional

from aurora.model.swin3d import Swin3DTransformerBackbone

def lead_time_expansion(lead_times, embed_dim):
    """Expand lead times to embedding dimension"""
    # 這是一個簡化的實現，您可能需要根據實際的 lead_time_expansion 函數進行調整
    return lead_times.unsqueeze(-1).expand(-1, embed_dim)

class Swin3DTransformerBackboneWithVQ(Swin3DTransformerBackbone):
    """VQ版本的Swin3D Transformer Backbone，整合VQDConv加權組合"""

    def __init__(self, use_vq_dconv=False, vq_dconv_atoms=128, **kwargs):
        super().__init__(**kwargs)
        self.use_vq_dconv = use_vq_dconv
        self.vq_dconv_atoms = vq_dconv_atoms

        # 與Dictionary系列完全一致：無條件初始化
        print("use_vq_dconv =", use_vq_dconv)
        print(f"VQ dictionary, atoms = {vq_dconv_atoms}")
        self.raw_alpha = nn.Parameter(torch.zeros(2), requires_grad=True)

        # 導入VQDConv
        from .dconv_vq import VQDConv
        self.vq_dconv = VQDConv(
            in_channels=self.embed_dim * 4,  # 1024 channels
            codebook_size=512,  # 可以從外部傳入
            atoms=vq_dconv_atoms
        )

    def forward(self, x, lead_time, patch_res, rollout_step=1):
        """前向傳播，整合VQDConv加權組合 - 與Dictionary系列完全一致"""
        # 與Dictionary系列完全一致的實現
        if self.use_vq_dconv:
            c1, h, w = patch_res
            x_reshaped = rearrange(x, 'b (h w c1) c2 -> b (c1 c2) h w', c1=c1, h=h, w=w)
            prior = self.vq_dconv(x_reshaped)
            alphas = F.softmax(self.raw_alpha, dim=0)
            # 與Dictionary系列完全一致：在這裡進行加權組合
            x_reshaped = sum(a * f for a, f in zip(alphas, (x_reshaped, prior)))
            x = rearrange(x_reshaped, 'b (c1 c2) h w -> b (h w c1) c2', c1=c1)
        else:
            print(f"self.use_vq_dconv = {self.use_vq_dconv}, no VQ dictionary used")

        # 原有的Swin3D處理流程
        all_enc_res, padded_outs = self.get_encoder_specs(patch_res)

        lead_hours = lead_time / timedelta(hours=1)
        lead_times = lead_hours * torch.ones(x.shape[0], dtype=torch.float32, device=x.device)
        c = self.time_mlp(lead_time_expansion(lead_times, self.embed_dim).to(dtype=x.dtype))

        skips = []
        for i, layer in enumerate(self.encoder_layers):
            x, x_unscaled = layer(x, c, all_enc_res[i], rollout_step=rollout_step)
            skips.append(x_unscaled)

        for i, layer in enumerate(self.decoder_layers):
            index = self.num_decoder_layers - i - 1
            x, _ = layer(
                x,
                c,
                all_enc_res[index],
                padded_outs[index - 1],
                rollout_step=rollout_step,
            )

            if 0 < i < self.num_decoder_layers - 1:
                # For the intermediate stages, we use additive skip connections.
                x = x + skips[index - 1]
            elif i == self.num_decoder_layers - 1:
                # For the last stage, we perform concatentation like in Pangu.
                x = torch.cat([x, skips[0]], dim=-1)

        return x

    def load_vq_codebook(self, codebook_path: str):
        """載入預訓練的VQ codebook到VQDConv模組"""
        if not self.use_vq_dconv:
            raise ValueError("VQDConv is not enabled. Set use_vq_dconv=True to use this function.")

        # codebook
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

        # 載入到VQDConv
        self.vq_dconv.load_codebook_weights(codebook_tensor)
        print(f"Successfully loaded VQ codebook from {codebook_path}")