"""
SoftVQ Adapter Module
Provides SoftVQAdapter and _SoftVQEmbeddingView for integrating SoftVQ quantizer with Aurora models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import contextlib
from SoftVQ.continuous_tokenizer.modelling.quantizers.softvq import SoftVectorQuantizer, compute_entropy_loss


class _SoftVQEmbeddingView:
    """Lightweight view to expose .weight for analyzer compatibility.
    Flattens [num_codebooks, n_e, e_dim] -> [n_e, e_dim] when num_codebooks==1.
    For num_codebooks>1, flattens to [num_codebooks*n_e, e_dim].
    """
    def __init__(self, softvq_module: SoftVectorQuantizer) -> None:
        self._softvq = softvq_module

    @property
    def weight(self):  # returns Tensor
        emb = self._softvq.embedding
        if emb.dim() == 3:
            # [num_codebooks, n_e, e_dim] -> [num_codebooks*n_e, e_dim]
            return emb.reshape(-1, emb.shape[-1])
        return emb


class SoftVQAdapter(nn.Module):
    """Adapter to replace AuroraVQ with SoftVQ while keeping the same forward contract.

    Forward returns: (quantized_latent, vq_loss, vq_stats)
    - vq_loss: we map to entropy_loss for compatibility with existing loss plumbing
    - vq_stats: dict with keys including 'indices', 'avg_probs', 'max_probs', 'zq_z_cos'
    """
    def __init__(self,
                 n_e: int,
                 e_dim: int,
                 tau: float = 0.07,
                 num_codebooks: int = 1,
                 l2_norm: bool = True,
                 show_usage: bool = False,
                 chunk_size_tokens: int = 1024) -> None:
        super().__init__()
        # 控制是否啟用量化（方便在 testing 比較有/無 VQ）
        self.enabled = True
        # 典型 VQ-VAE 架構：在 quantizer 前加可學的投影與正規化
        # 將 encoder latent 映射到更適合量化的空間，但保持維度不變
        self.pre_ln = nn.LayerNorm(e_dim)
        self.pre_proj = nn.Linear(e_dim, e_dim)

        # Identity-like 初始化：讓 pre_proj 一開始接近「不做改變」
        # 這樣 k-means 初始化會更貼近 encoder 原始分佈
        with torch.no_grad():
            self.pre_proj.weight.copy_(torch.eye(e_dim) * 0.95)
            if self.pre_proj.bias is not None:
                self.pre_proj.bias.zero_()

        self.chunk_size_tokens = int(max(1024, chunk_size_tokens))
        # Internal entropy scaling factor (kept fixed to simplify CLI)
        default_entropy_ratio = 1
        self.softvq = SoftVectorQuantizer(
            n_e=n_e,
            e_dim=e_dim,
            entropy_loss_ratio=default_entropy_ratio,
            tau=tau,
            num_codebooks=num_codebooks,
            l2_norm=l2_norm,
            show_usage=show_usage,
        )

        with torch.no_grad():
            if hasattr(self.softvq, 'embedding'):
                if getattr(self.softvq, 'l2_norm', False):
                    torch.nn.init.xavier_uniform_(self.softvq.embedding, gain=1.0)
                    self.softvq.embedding.data = F.normalize(self.softvq.embedding.data, p=2, dim=-1)
                else:
                    torch.nn.init.xavier_uniform_(self.softvq.embedding, gain=10.0)

        # Expose analyzer-friendly attribute
        self.embedding = _SoftVQEmbeddingView(self.softvq)

        # Optional: per-level usage buckets for analysis.
        # AuroraSmall uses 4 latent levels (1 surface + 3 atmos).
        # 我們假設 num_buckets=4，並在 forward 依序將序列切成 4 個 level 段。
        # 這僅用於統計，不影響 forward 數值與 loss。
        self.num_usage_buckets = 4

    def forward(self, latent_feat_norm: torch.Tensor):
        # 若關閉量化，直接 passthrough latent，並回傳 0 的 vq_loss
        if not getattr(self, "enabled", True):
            # 公平比較：仍走 pre_ln + pre_proj，只不做 codebook lookup，
            # 讓 Backbone 收到「同一投影空間」的連續向量，而非 encoder 原始空間。
            z_proj = self.pre_ln(latent_feat_norm)
            z_proj = self.pre_proj(z_proj)
            if getattr(self.softvq, 'l2_norm', False):
                z = F.normalize(z_proj, p=2, dim=-1)
            else:
                z = z_proj
            device = z.device
            B, L, _ = z.shape
            vq_loss = torch.zeros((), device=device)
            # 建立最小的 vq_stats，避免下游程式報錯
            indices = torch.zeros((B, 1, L), dtype=torch.long, device=device)
            vq_stats = {
                "indices": indices,
                "used_indices": indices,
                "avg_probs": torch.tensor(1.0, device=device),
                "max_probs": torch.tensor(1.0, device=device),
                "zq_z_cos": torch.tensor(1.0, device=device),
                "codebook_usage": torch.tensor(0.0, device=device),
                "vq_enabled": torch.tensor(0, device=device),
            }
            return z, vq_loss, vq_stats

        # Manual chunked SoftVQ to reduce peak memory footprint
        device = latent_feat_norm.device
        # IMPORTANT: fp16 autocast here can silently underflow/zero-out gradients for
        # SoftVQ logits/probs/entropy. We force core quantization math to FP32.
        dtype_enabled = False
        tau = float(self.softvq.tau)
        entropy_ratio = float(self.softvq.entropy_loss_ratio)

        B, L, D = latent_feat_norm.shape
        num_codebooks = int(self.softvq.num_codebooks)
        assert num_codebooks == 1, "Chunked SoftVQAdapter currently supports num_codebooks=1"

        # Prepare embedding [n_e, e_dim]
        emb = self.softvq.embedding
        if emb.dim() == 3:
            emb = emb.reshape(-1, emb.shape[-1])  # [n_e, e_dim] for num_codebooks=1
        if getattr(self.softvq, 'l2_norm', False):
            emb = F.normalize(emb, p=2, dim=-1)

        # 先經過 LayerNorm + Linear 投影到量化友善空間
        z_proj = self.pre_ln(latent_feat_norm)
        z_proj = self.pre_proj(z_proj)
        if getattr(self.softvq, 'l2_norm', False):
            z = F.normalize(z_proj, p=2, dim=-1)
        else:
            z = z_proj

        if getattr(self.softvq, 'l2_norm', False):
            z = F.normalize(z, p=2, dim=-1)
            emb = F.normalize(emb, p=2, dim=-1)

        # Flatten tokens: [B*L, D]
        z_flat = z.reshape(B * L, D)
        n_codes = emb.shape[0]

        # Outputs to accumulate
        # 修正：使用 list 累積 z_q_chunk，保持梯度流動
        # 使用 torch.empty() 然後 in-place 賦值會切斷梯度，必須用 concat
        z_q_chunk_list = []  # 保存每個 chunk 的 z_q，保持梯度
        avg_prob_sum = 0.0
        max_prob_sum = 0.0
        count_chunks = 0
        entropy_loss_list = []  # 改為 list 保存 tensor，保持梯度
        # For indices we only need argmax per token
        indices_list = []

        with (torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dtype_enabled)
              if dtype_enabled else contextlib.nullcontext()):
            for start in range(0, B * L, self.chunk_size_tokens):
                end = min(start + self.chunk_size_tokens, B * L)
                # Force FP32 for stable gradients
                z_chunk = z_flat[start:end].to(torch.float32)  # [N, D]
                # logits: [N, n_e]
                logits = z_chunk @ emb.to(torch.float32).t()
                # probs with tau
                probs = F.softmax(logits / tau, dim=-1)
                # quantized: [N, D]
                z_q_chunk = probs @ emb.to(torch.float32)
                # 修正：保存到 list 中，保持梯度（不要用 in-place 賦值）
                z_q_chunk_list.append(z_q_chunk)

                # stats (這些可以 detach，因為只用於統計)
                avg_prob_sum += float(probs.mean().detach().cpu())
                max_prob_sum += float(probs.max(dim=-1).values.mean().detach().cpu())
                count_chunks += 1
                # indices
                indices_list.append(probs.argmax(dim=-1).to(torch.int32))
                # entropy loss (per chunk) - 保持梯度，不要 detach
                # 修正：必須使用與 softmax 相同的 tau 作為 temperature，確保一致性
                entropy_chunk = compute_entropy_loss(logits.reshape(-1, n_codes), temperature=tau)
                entropy_loss_list.append(entropy_chunk)  # 保存 tensor，保持梯度

        # Aggregate stats
        avg_probs = torch.tensor(avg_prob_sum / max(1, count_chunks), device=device)
        max_probs = torch.tensor(max_prob_sum / max(1, count_chunks), device=device)

        # 修正：concat z_q_chunk_list 以保持梯度
        if len(z_q_chunk_list) > 0:
            z_q_flat = torch.cat(z_q_chunk_list, dim=0)  # [B*L, D]，保持梯度
        else:
            # Fallback: 如果沒有 chunks，創建零張量（理論上不應該發生）
            z_q_flat = torch.zeros((B * L, D), device=device, dtype=z.dtype, requires_grad=True)

        # 累積 entropy loss 時保持梯度
        # 修正：確保 entropy_loss 使用與訓練一致的 dtype（FP32），避免 float16 精度問題
        if len(entropy_loss_list) > 0:
            # 先轉換每個 chunk 的 loss 為 float32，避免累積時的精度問題
            entropy_loss_list_fp32 = [loss.to(torch.float32) if loss.dtype != torch.float32 else loss
                                      for loss in entropy_loss_list]
            entropy_loss = torch.stack(entropy_loss_list_fp32).mean() * entropy_ratio
            # 確保最終結果是 float32
            if entropy_loss.dtype != torch.float32:
                entropy_loss = entropy_loss.to(torch.float32)
        else:
            entropy_loss = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True) * entropy_ratio

        # Indices tensor shape: [B, 1, L]
        indices = torch.cat(indices_list, dim=0).reshape(B, 1, L)

        # Maintain usage statistics for analyzer compatibility
        with torch.no_grad():
            # lazily create / resize usage_count buffer
            n_codes = int(emb.shape[0])
            if not hasattr(self, "usage_count") or self.usage_count.numel() != n_codes:
                # register on CPU to keep it lightweight; analyzer will move as needed
                self.register_buffer("usage_count", torch.zeros(n_codes, dtype=torch.long), persistent=False)
            flat_idx = indices.reshape(-1).to("cpu")
            if flat_idx.numel() > 0:
                counts = torch.bincount(flat_idx, minlength=n_codes)
                # Always work on a fresh (non-inference) tensor to avoid inplace errors
                usage = self.usage_count.detach().clone()
                usage[:n_codes] += counts  # accumulate usage counts
                # Replace buffer (not inplace) to keep it safe under inference/autocast
                self.usage_count = usage
            # codebook usage ratio (active codes / total)
            active_codes = (self.usage_count > 0).sum().item()
            usage_ratio = active_codes / float(max(1, n_codes))

            # Per-level usage buckets (Level-major ordering).
            # 我們假設序列是依照 level-major 排列，且總長度 L 可以
            # 近似切成 num_usage_buckets 個連續區段。
            if hasattr(self, "num_usage_buckets") and self.num_usage_buckets > 0:
                # lazy init usage_buckets buffer: [num_buckets, n_codes]
                if not hasattr(self, "usage_buckets") or self.usage_buckets.shape[0] != self.num_usage_buckets or self.usage_buckets.shape[1] != n_codes:
                    self.register_buffer(
                        "usage_buckets",
                        torch.zeros(self.num_usage_buckets, n_codes, dtype=torch.long),
                        persistent=False,
                    )

                B_local = int(indices.shape[0])
                L_local = int(indices.shape[-1])
                if L_local > 0 and B_local > 0:
                    patch_count = max(1, L_local // self.num_usage_buckets)
                    # token_position: [L_local] -> level_id 0..num_buckets-1
                    token_pos = torch.arange(L_local, device=flat_idx.device, dtype=torch.long)
                    level_ids = torch.clamp(token_pos // patch_count, max=self.num_usage_buckets - 1)
                    # 展開到 batch 維度: [B_local * L_local]
                    level_ids_flat = level_ids.repeat(B_local)

                    # Work on a clone to avoid "inplace update to inference tensor" when forward was first run under inference_mode (e.g. Init)
                    ub = self.usage_buckets.detach().clone()
                    for b_id in range(self.num_usage_buckets):
                        mask = (level_ids_flat == b_id)
                        if mask.any():
                            codes_b = flat_idx[mask]
                            counts_b = torch.bincount(codes_b, minlength=n_codes)
                            ub[b_id, :n_codes] += counts_b[:n_codes].to(ub.device)
                    self.usage_buckets = ub

        # Cosine similarity between z and z_q (approx)
        with torch.no_grad():
            zq_z_cos = F.cosine_similarity(z_flat, z_q_flat.to(z_flat.dtype), dim=-1).mean()

        # Reshape back to [B, L, D]
        z_q = z_q_flat.reshape(B, L, D).to(z.dtype)

        vq_stats = {
            'indices': indices,
            'used_indices': indices,  # analyzer expects used_indices/min_encoding_indices
            'avg_probs': avg_probs,
            'max_probs': max_probs,
            'zq_z_cos': zq_z_cos,
            'codebook_usage': torch.tensor(usage_ratio, device=device),
            # 提供給 commitment loss 使用的張量
            'z_proj': z_proj,  # 量化前（pre_ln+pre_proj）特徵，shape [B, L, D]
            'z_q': z_q,        # 量化後特徵，shape [B, L, D]
        }
        vq_loss = entropy_loss
        return z_q, vq_loss, vq_stats
