import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class VQDConv(nn.Module):
    def __init__(self, in_channels, atoms=256):
        super().__init__()
        self.atoms = atoms
        self.in_channels = in_channels

        # 通道壓縮：1024 -> 256
        self.channel_compression = nn.Conv2d(in_channels, 256, 1)

        # Coefficient Generator (CG) - 壓縮到atoms維度
        self.CG = nn.Conv2d(256, atoms, 1)

        # Group-wise Information Extraction (GIE)
        self.GIE = nn.Conv2d(atoms, atoms, 5, groups=atoms, padding=2)

        # codebook (256)
        self.D = nn.Conv2d(atoms, 256, 1, bias=False)

        # 通道擴展：256 -> 1024 (恢復到原始輸入通道數)
        self.channel_expansion = nn.Conv2d(256, in_channels, 1)

        # 殘差預測頭：從 256 維特徵直接預測與輸入同維度的殘差 R_CG（與 prior 對齊的空間尺度）
        self.residual_head = nn.Conv2d(256, in_channels, 1)

    def PONO(self, x):
        """Position Normalization - 與Dictionary系列保持一致"""
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True)
        x = (x - mean) / (std + 1e-5)
        return x

    def load_codebook_weights(self, codebook_tensor):
        """載入預訓練的codebook權重到 D 卷積層。"""
        if codebook_tensor is None:
            raise ValueError("codebook_tensor is None")

        # 支援不同形狀 (n_e, e_dim) 或 (1, n_e, e_dim)
        if codebook_tensor.dim() == 3 and codebook_tensor.size(0) == 1:
            codebook_tensor = codebook_tensor.squeeze(0)

        if codebook_tensor.dim() != 2:
            raise ValueError(
                f"Unsupported codebook tensor shape: {tuple(codebook_tensor.shape)}."
            )

        n_codes, embed_dim = codebook_tensor.shape

        # 調整 atom 數量以對齊 self.atoms
        if n_codes != self.atoms:
            if n_codes > self.atoms:
                codebook_tensor = codebook_tensor[:self.atoms]
            else:
                repeat_times = self.atoms // n_codes
                remainder = self.atoms % n_codes
                repeated = codebook_tensor.repeat(repeat_times, 1)
                if remainder > 0:
                    repeated = torch.cat([repeated, codebook_tensor[:remainder]], dim=0)
                codebook_tensor = repeated

        # 確保 embedding_dim 與通道壓縮後的維度一致 (256)
        expected_embed_dim = self.channel_compression.out_channels
        if embed_dim != expected_embed_dim:
            raise ValueError(
                f"Codebook embedding dim {embed_dim} does not match expected {expected_embed_dim}."
            )

        # 轉置為 (out_channels=256, in_channels=self.atoms)
        conv_weight = codebook_tensor.t().contiguous().unsqueeze(-1).unsqueeze(-1)

        if conv_weight.shape[0] != self.D.out_channels or conv_weight.shape[1] != self.D.in_channels:
            raise ValueError(
                f"Prepared conv weight shape {tuple(conv_weight.shape)} does not match D weight {tuple(self.D.weight.shape)}."
            )

        with torch.no_grad():
            self.D.weight.copy_(conv_weight)

    def forward(self, x):
        """
        VQDConv前向傳播 - 與Dictionary系列保持一致
        輸入: (B, 1024, H, W)
        輸出: tuple(prior, r_cg)
          - prior: (B, 1024, H, W) 字典先驗 P
          - r_cg : (B, 1024, H, W) 由 CG/GIE 產生的殘差預測 R_CG
        """
        # 通道壓縮：1024 -> 256
        x_compressed = self.channel_compression(x)

        # 字典學習流程
        x = self.CG(x_compressed)        # 256 -> atoms
        x = self.GIE(x)                  # 分組卷積
        x = self.PONO(x)                 # 標準化

        # 產生 indices 統計（以 softmax 後的最大機率之通道作為選中 atom）
        with torch.no_grad():
            coeff = x                     # (B, atoms, H, W)
            probs = torch.softmax(coeff, dim=1)
            indices = probs.argmax(dim=1).to(torch.int32)  # (B, H, W)
            avg_probs = probs.mean()
            max_probs = probs.amax(dim=1).mean()

        x = self.D(x)                    # atoms -> 256

        # 通道擴展：256 -> 1024 (恢復到原始輸入通道數)
        prior = self.channel_expansion(x)

        # 殘差預測（與 prior 同維度，供 L_res 監督使用）
        r_cg = self.residual_head(x)

        stats = {
            'indices_hw': indices,       # (B, H, W)
            'avg_probs': avg_probs,      # scalar tensor
            'max_probs': max_probs,      # scalar tensor
        }
        return prior, r_cg, stats  # 加權融合在 swin3d_vq.py 中進行