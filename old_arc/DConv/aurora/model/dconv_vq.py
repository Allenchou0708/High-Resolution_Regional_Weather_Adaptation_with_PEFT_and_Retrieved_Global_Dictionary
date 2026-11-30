import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class VQDConv(nn.Module):
    def __init__(self, in_channels, codebook_size=64, atoms=256):
        super().__init__()
        self.atoms = atoms
        self.codebook_size = codebook_size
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

    def PONO(self, x):
        """Position Normalization - 與Dictionary系列保持一致"""
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True)
        x = (x - mean) / (std + 1e-5)
        return x

    def load_codebook_weights(self, codebook_tensor):
        """載入預訓練的codebook權重到D卷積層 - 支持任何維度的codebook"""
        # codebook_tensor shape: (codebook_size, embedding_dim)
        # 需要轉換為卷積權重格式: (out_channels, in_channels, kernel_h, kernel_w)

        if codebook_tensor.shape[0] != self.atoms:
            # 如果codebook大小不匹配，進行調整
            if codebook_tensor.shape[0] > self.atoms:
                codebook_tensor = codebook_tensor[:self.atoms]
            else:
                # 重複codebook以達到所需大小
                repeat_times = self.atoms // codebook_tensor.shape[0]
                remainder = self.atoms % codebook_tensor.shape[0]
                codebook_tensor = torch.cat([codebook_tensor.repeat(repeat_times, 1)])
                if remainder > 0:
                    codebook_tensor = torch.cat([codebook_tensor, codebook_tensor[:remainder]])

        # 轉換為卷積權重格式
        # codebook_tensor: (atoms, embedding_dim)
        # 需要映射到: (atoms, in_channels) = (atoms, 1024)
        embedding_dim = codebook_tensor.shape[1]  # 256
        in_channels = self.CG.in_channels  # 1024

        # 將256維的codebook擴展到1024維
        if embedding_dim != in_channels:
            # 重複codebook以匹配in_channels
            repeat_factor = in_channels // embedding_dim  # 1024 // 256 = 4
            remainder = in_channels % embedding_dim  # 0

            expanded_codebook = codebook_tensor.repeat(1, repeat_factor)  # (atoms, 1024)
            if remainder > 0:
                expanded_codebook = torch.cat([expanded_codebook, codebook_tensor[:, :remainder]], dim=1)

            conv_weight = expanded_codebook.unsqueeze(-1).unsqueeze(-1)  # (atoms, 1024, 1, 1)
        else:
            conv_weight = codebook_tensor.unsqueeze(-1).unsqueeze(-1)  # (atoms, embedding_dim, 1, 1)

        with torch.no_grad():
            self.D.weight.copy_(conv_weight)

    def forward(self, x):
        """
        VQDConv前向傳播 - 與Dictionary系列保持一致
        輸入: (B, 1024, H, W)
        輸出: (B, 1024, H, W) - 與輸入通道數相同
        """
        # 通道壓縮：1024 -> 256
        x_compressed = self.channel_compression(x)

        # 字典學習流程
        x = self.CG(x_compressed)        # 256 -> atoms
        x = self.GIE(x)                  # 分組卷積
        x = self.PONO(x)                 # 標準化
        x = self.D(x)                    # atoms -> 256 (使用您的codebook)

        # 通道擴展：256 -> 1024 (恢復到原始輸入通道數)
        prior = self.channel_expansion(x)

        return prior  # 返回prior，加權組合在swin3d_vq.py中進行