"""
Hierarchical SoftVQ Adapter Module
Provides HierarchicalSoftVQAdapter for 14-layer codebook (1 surface + 13 pressure levels).
針對不同變數（地表變數和高空變數）使用階層式 codebook 訓練
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from SoftVQ.continuous_tokenizer.modelling.quantizers.softvq import SoftVectorQuantizer, compute_entropy_loss


class HierarchicalSoftVQAdapter(nn.Module):
    """Hierarchical SoftVQ Adapter with 14 codebooks (1 surface + 13 pressure levels).

    Each codebook is specialized for a specific pressure level or surface variables.
    Forward returns: (quantized_latent, vq_loss, vq_stats)
    """
    def __init__(self,
                 n_e: int,
                 e_dim: int,
                 tau: float = 0.07,
                 l2_norm: bool = True,
                 show_usage: bool = False,
                 chunk_size_tokens: int = 1024,
                 codebook_configs: dict = None) -> None:
        """
        Args:
            n_e: Base codebook size (can be overridden per level)
            e_dim: Embedding dimension
            tau: Temperature for softmax
            l2_norm: Whether to use L2 normalization
            show_usage: Whether to track codebook usage
            chunk_size_tokens: Chunk size for processing
            codebook_configs: Dict mapping level names to codebook sizes
                            e.g., {'surface': 2048, '1000': 2048, ..., '50': 32768}
        """
        super().__init__()
        self.enabled = True
        self.e_dim = e_dim
        self.l2_norm = l2_norm
        self.chunk_size_tokens = int(max(1024, chunk_size_tokens))

        # Default codebook sizes: 統一使用相同的 n_e（由 codebook_configs 參數控制）
        # 如果未提供 codebook_configs，所有 level 都使用相同的 n_e
        if codebook_configs is None:
            codebook_configs = {
                'surface': n_e,
                '1000': n_e,
                '925': n_e,
                '850': n_e,
                '700': n_e,
                '600': n_e,
                '500': n_e,
                '400': n_e,
                '300': n_e,
                '250': n_e,
                '200': n_e,
                '150': n_e,
                '100': n_e,
                '50': n_e,
            }

        self.codebook_configs = codebook_configs
        self.level_names = ['surface', '1000', '925', '850', '700', '600', '500',
                           '400', '300', '250', '200', '150', '100', '50']

        # Shared pre-processing layers
        self.pre_ln = nn.LayerNorm(e_dim)
        self.pre_proj = nn.Linear(e_dim, e_dim)

        # Identity-like initialization
        with torch.no_grad():
            self.pre_proj.weight.copy_(torch.eye(e_dim) * 0.95)
            if self.pre_proj.bias is not None:
                self.pre_proj.bias.zero_()

        # Create 14 codebooks
        self.codebooks = nn.ModuleDict()
        for level_name in self.level_names:
            level_n_e = codebook_configs.get(level_name, n_e)
            self.codebooks[level_name] = SoftVectorQuantizer(
                n_e=level_n_e,
                e_dim=e_dim,
                entropy_loss_ratio=1.0,
                tau=tau,
                num_codebooks=1,
                l2_norm=l2_norm,
                show_usage=show_usage,
            )

            # Initialize codebook
            with torch.no_grad():
                if hasattr(self.codebooks[level_name], 'embedding'):
                    emb = self.codebooks[level_name].embedding
                    if l2_norm:
                        torch.nn.init.xavier_uniform_(emb, gain=1.0)
                        emb.data = F.normalize(emb.data, p=2, dim=-1)
                    else:
                        torch.nn.init.xavier_uniform_(emb, gain=10.0)

    def _separate_tokens_by_level(self, latent_feat, metadata):
        """
        Separate tokens by pressure level based on encoder structure.

        Encoder output structure:
        - (B, L', D) where L' = (C_A + 1) * L
        - C_A = number of atmos vars (5: t, u, v, q, z)
        - +1 for surface
        - Each atmos var has 13 pressure levels

        Token order:
        - First L tokens: surface
        - Next 13*L tokens: first atmos var (t) across 13 levels
        - Next 13*L tokens: second atmos var (u) across 13 levels
        - ... (5 atmos vars total)

        Returns:
            separated_tokens: dict mapping level_name to tokens (B, num_tokens_per_level, D)
            token_indices: dict mapping level_name to original indices in latent_feat
        """
        B, L_total, D = latent_feat.shape

        # Get atmos_levels from metadata
        if hasattr(metadata, 'atmos_levels') and metadata.atmos_levels is not None:
            atmos_levels = metadata.atmos_levels
            if isinstance(atmos_levels, (list, tuple)):
                atmos_levels = tuple(int(l) for l in atmos_levels)
            elif isinstance(atmos_levels, torch.Tensor):
                atmos_levels = tuple(int(l.item()) for l in atmos_levels.flatten())
        else:
            # Default: assume 13 levels
            atmos_levels = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)

        num_atmos_levels = len(atmos_levels)
        num_atmos_vars = 5  # t, u, v, q, z

        # Estimate L (tokens per level) from total tokens
        # L_total = (1 + num_atmos_vars * num_atmos_levels) * L
        # So L = L_total / (1 + num_atmos_vars * num_atmos_levels)
        L = L_total // (1 + num_atmos_vars * num_atmos_levels)

        separated_tokens = {}
        token_indices = {}

        # Surface tokens: first L tokens
        separated_tokens['surface'] = latent_feat[:, :L, :]
        token_indices['surface'] = torch.arange(L, device=latent_feat.device)

        # Atmospheric tokens: grouped by pressure level
        # For each pressure level, collect tokens from all 5 atmos vars
        for level_idx, level_pressure in enumerate(atmos_levels):
            level_name = str(level_pressure)
            if level_name not in self.level_names:
                # Map to closest level name
                level_name = self._map_pressure_to_level_name(level_pressure)

            # Calculate token indices for this level across all atmos vars
            # Start after surface tokens
            start_idx = L + level_idx * L
            level_tokens_list = []
            level_indices_list = []

            # Collect tokens from all 5 atmos vars for this level
            for var_idx in range(num_atmos_vars):
                token_start = L + var_idx * (num_atmos_levels * L) + level_idx * L
                token_end = token_start + L
                if token_end <= L_total:
                    level_tokens_list.append(latent_feat[:, token_start:token_end, :])
                    level_indices_list.append(torch.arange(token_start, token_end, device=latent_feat.device))

            if level_tokens_list:
                # Concatenate tokens from all vars for this level
                separated_tokens[level_name] = torch.cat(level_tokens_list, dim=1)  # (B, 5*L, D)
                token_indices[level_name] = torch.cat(level_indices_list)

        return separated_tokens, token_indices

    def _map_pressure_to_level_name(self, pressure):
        """Map pressure value to level name."""
        level_map = {
            1000: '1000', 925: '925', 850: '850', 700: '700',
            600: '600', 500: '500', 400: '400', 300: '300',
            250: '250', 200: '200', 150: '150', 100: '100', 50: '50'
        }
        # Find closest level
        available_levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
        closest = min(available_levels, key=lambda x: abs(x - pressure))
        return level_map[closest]

    def _merge_tokens(self, quantized_tokens, token_indices, original_shape):
        """Merge quantized tokens back to original order."""
        B, L_total, D = original_shape
        device = next(iter(quantized_tokens.values())).device
        dtype = next(iter(quantized_tokens.values())).dtype

        # Initialize output tensor
        merged = torch.zeros((B, L_total, D), device=device, dtype=dtype)

        # Place quantized tokens at their original positions
        for level_name, quantized in quantized_tokens.items():
            if level_name in token_indices:
                indices = token_indices[level_name]
                # Handle case where quantized has more tokens (from multiple vars)
                num_tokens = quantized.shape[1]
                num_indices = len(indices)
                if num_tokens == num_indices:
                    merged[:, indices, :] = quantized
                elif num_tokens > num_indices:
                    # Take first num_indices tokens
                    merged[:, indices, :] = quantized[:, :num_indices, :]
                else:
                    # Repeat tokens if needed
                    repeat_factor = (num_indices + num_tokens - 1) // num_tokens
                    quantized_repeated = quantized.repeat(1, repeat_factor, 1)
                    merged[:, indices, :] = quantized_repeated[:, :num_indices, :]

        return merged

    def forward(self, latent_feat_norm: torch.Tensor, metadata=None):
        """
        Forward pass with hierarchical codebooks.

        Args:
            latent_feat_norm: (B, L', D) encoder output
            metadata: Batch metadata containing atmos_levels information

        Returns:
            quantized_latent: (B, L', D)
            vq_loss: scalar tensor
            vq_stats: dict with statistics
        """
        if not getattr(self, "enabled", True):
            z = latent_feat_norm
            device = z.device
            B, L, _ = z.shape
            vq_loss = torch.zeros((), device=device)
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

        device = latent_feat_norm.device
        dtype_enabled = latent_feat_norm.is_cuda
        B, L_total, D = latent_feat_norm.shape

        # Pre-process: LayerNorm + Linear projection
        z_proj = self.pre_ln(latent_feat_norm)
        z_proj = self.pre_proj(z_proj)
        if self.l2_norm:
            z_proj = F.normalize(z_proj, p=2, dim=-1)

        # Separate tokens by pressure level
        separated_tokens, token_indices = self._separate_tokens_by_level(z_proj, metadata)

        # Quantize each level with its corresponding codebook
        quantized_tokens = {}
        total_vq_loss_list = []  # 改為 list 累積 tensor，保持梯度
        level_wise_indices_dict = {}  # 使用 dict 保存每個 level 的 indices，確保順序正確
        all_avg_probs = []
        all_max_probs = []
        total_usage = 0.0
        total_codes = 0

        for level_name, tokens in separated_tokens.items():
            if level_name not in self.codebooks:
                # Skip if level not in codebooks (shouldn't happen, but safe)
                quantized_tokens[level_name] = tokens
                continue

            codebook = self.codebooks[level_name]
            B_level, L_level, D_level = tokens.shape

            # Prepare embedding
            emb = codebook.embedding
            if emb.dim() == 3:
                emb = emb.reshape(-1, emb.shape[-1])
            if codebook.l2_norm:
                emb = F.normalize(emb, p=2, dim=-1)
                tokens = F.normalize(tokens, p=2, dim=-1)

            # Flatten for processing
            z_flat = tokens.reshape(B_level * L_level, D_level)
            n_codes = emb.shape[0]

            # Chunked processing
            z_q_chunk_list = []  # 使用 list 保存每個 chunk 的 z_q，保持梯度
            avg_prob_sum = 0.0
            max_prob_sum = 0.0
            count_chunks = 0
            entropy_loss_list = []  # 改為 list 保存 tensor，保持梯度
            indices_list = []

            tau = float(codebook.tau)
            entropy_ratio = float(codebook.entropy_loss_ratio)

            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dtype_enabled):
                for start in range(0, B_level * L_level, self.chunk_size_tokens):
                    end = min(start + self.chunk_size_tokens, B_level * L_level)
                    z_chunk = z_flat[start:end]

                    # Compute logits and probabilities
                    logits = z_chunk @ emb.t()
                    probs = F.softmax(logits / tau, dim=-1)
                    z_q_chunk = probs @ emb
                    z_q_chunk_list.append(z_q_chunk)  # 保存到 list，保持梯度

                    # Statistics (這些可以 detach，因為只用於統計)
                    avg_prob_sum += float(probs.mean().detach().cpu())
                    max_prob_sum += float(probs.max(dim=-1).values.mean().detach().cpu())
                    count_chunks += 1
                    # 使用 torch.long 以匹配 combined_indices 的 dtype
                    indices_list.append(probs.argmax(dim=-1).to(torch.long))

                    # Entropy loss - 保持梯度，不要 detach
                    entropy_chunk = compute_entropy_loss(logits.reshape(-1, n_codes), temperature=tau)
                    entropy_loss_list.append(entropy_chunk)  # 保存 tensor，保持梯度

            # Aggregate statistics for this level
            avg_probs = avg_prob_sum / max(1, count_chunks)
            max_probs = max_prob_sum / max(1, count_chunks)
            # 累積 entropy loss 時保持梯度
            if len(entropy_loss_list) > 0:
                entropy_loss = torch.stack(entropy_loss_list).mean() * entropy_ratio
            else:
                entropy_loss = torch.tensor(0.0, device=device, requires_grad=True) * entropy_ratio

            # Reshape back - 使用 concat 保持梯度
            if len(z_q_chunk_list) > 0:
                z_q_flat = torch.cat(z_q_chunk_list, dim=0)  # 保持梯度
            else:
                z_q_flat = torch.zeros((B_level * L_level, D_level), device=device, dtype=tokens.dtype, requires_grad=True)

            z_q_level = z_q_flat.reshape(B_level, L_level, D_level).to(tokens.dtype)
            quantized_tokens[level_name] = z_q_level

            # Accumulate losses and statistics (保持梯度)
            total_vq_loss_list.append(entropy_loss)
            all_avg_probs.append(avg_probs)
            all_max_probs.append(max_probs)

            # Indices (reshape to match original structure)
            # 確保 dtype 為 torch.long 以匹配 combined_indices
            indices_level = torch.cat(indices_list, dim=0).reshape(B_level, 1, L_level).to(torch.long)
            level_wise_indices_dict[level_name] = indices_level  # 使用 dict 保存，確保 level_name 對應正確

            # Usage statistics
            active_codes = (indices_level.unique().numel())
            total_usage += active_codes
            total_codes += n_codes

        # Merge quantized tokens back to original order
        quantized_latent = self._merge_tokens(quantized_tokens, token_indices, (B, L_total, D))

        # Aggregate VQ loss (保持梯度)
        if len(total_vq_loss_list) > 0:
            total_vq_loss = sum(total_vq_loss_list)  # 直接求和，保持梯度
        else:
            total_vq_loss = torch.tensor(0.0, device=device, requires_grad=True)

        # Aggregate statistics
        avg_probs_global = torch.tensor(sum(all_avg_probs) / max(1, len(all_avg_probs)), device=device)
        max_probs_global = torch.tensor(sum(all_max_probs) / max(1, len(all_max_probs)), device=device)
        usage_ratio = total_usage / max(1, total_codes)

        # Cosine similarity
        with torch.no_grad():
            zq_z_cos = F.cosine_similarity(
                z_proj.reshape(-1, D),
                quantized_latent.reshape(-1, D),
                dim=-1
            ).mean()

        # Create combined indices tensor and level-wise indices for proper tracking
        # 合併所有 levels 的 indices（用於兼容性）
        combined_indices = torch.zeros((B, 1, L_total), dtype=torch.long, device=device)

        # 將每個 level 的 indices 映射回原始位置
        for level_name, indices_level in level_wise_indices_dict.items():
            if level_name in token_indices:
                original_indices = token_indices[level_name]
                # 確保 original_indices 是 torch.long 類型的 tensor
                if isinstance(original_indices, torch.Tensor):
                    original_indices = original_indices.to(torch.long)
                else:
                    # 如果是 list 或 numpy array，轉換為 tensor
                    original_indices = torch.tensor(original_indices, dtype=torch.long, device=device)

                # 確保 indices_level 是 torch.long 類型
                indices_level = indices_level.to(torch.long)

                # indices_level shape: (B_level, 1, L_level)
                # 需要將它映射到 original_indices 對應的位置
                B_level, _, L_level = indices_level.shape
                num_original = len(original_indices)

                if num_original == L_level:
                    # 直接映射
                    combined_indices[:, :, original_indices] = indices_level
                elif num_original > L_level:
                    # 如果 original_indices 更多，重複 indices_level
                    repeat_factor = (num_original + L_level - 1) // L_level
                    indices_repeated = indices_level.repeat(1, 1, repeat_factor)
                    combined_indices[:, :, original_indices] = indices_repeated[:, :, :num_original]
                else:
                    # 如果 original_indices 更少，取前 num_original 個
                    combined_indices[:, :, original_indices] = indices_level[:, :, :num_original]

        # Store level-wise indices for proper per-codebook tracking
        level_wise_indices = level_wise_indices_dict  # 直接使用 dict

        vq_stats = {
            'indices': combined_indices,
            'used_indices': combined_indices,
            'avg_probs': avg_probs_global,
            'max_probs': max_probs_global,
            'zq_z_cos': zq_z_cos,
            'codebook_usage': torch.tensor(usage_ratio, device=device),
            'z_proj': z_proj,
            'z_q': quantized_latent,
            'hierarchical_levels': list(separated_tokens.keys()),  # For debugging
            'level_wise_indices': level_wise_indices,  # 新增：每個 level 的 indices，用於正確追蹤使用率
        }

        return quantized_latent, total_vq_loss, vq_stats

