"""
Pressure Level Product Quantization Adapter
單一 Codebook + PQ，根據 pressure level 選擇不同的子 codebook 組合
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
from SoftVQ.continuous_tokenizer.modelling.quantizers.softvq import SoftVectorQuantizer, compute_entropy_loss


class PressureLevelPQAdapter(nn.Module):
    """單一 Codebook + PQ，根據 pressure level 選擇不同的子 codebook 組合

    架構：
    - 單一 codebook (256 維)
    - 用 PQ 分解為多個子 codebook（例如 14 個子空間，每個 ~18 維）
    - 不同 pressure level 的 tokens 使用不同的子 codebook 組合

    Args:
        n_e: 每個子 codebook 的大小
        e_dim: 完整 embedding 維度（256）
        num_subspaces: 子空間數量（例如 14）
        tau: Temperature for softmax
        l2_norm: Whether to use L2 normalization
        show_usage: Whether to track codebook usage
        chunk_size_tokens: Chunk size for processing
        level_subcodebook_mapping: Dict mapping level names to subcodebook indices
                                  e.g., {'surface': [0,1,2,3,4,5,6,7,8,9,10,11,12,13],
                                         '1000': [0,1,2,3,4], ...}
    """
    def __init__(self,
                 n_e: int,
                 e_dim: int,
                 num_subspaces: int = 14,
                 tau: float = 0.07,
                 l2_norm: bool = True,
                 show_usage: bool = False,
                 chunk_size_tokens: int = 1024,
                 level_subcodebook_mapping: dict = None) -> None:
        super().__init__()
        self.enabled = True
        self.e_dim = e_dim
        self.num_subspaces = num_subspaces
        self.l2_norm = l2_norm
        self.chunk_size_tokens = int(max(1024, chunk_size_tokens))

        # 定義 level names（先定義，以便後續使用）
        self.level_names = ['surface', '1000', '925', '850', '700', '600', '500',
                           '400', '300', '250', '200', '150', '100', '50']

        # 定義每個 pressure level 使用的子 codebook 組合
        # 特殊情況：如果 num_subspaces=2，地表使用 sub codebook 0，高空使用 sub codebook 1
        if level_subcodebook_mapping is None:
            level_subcodebook_mapping = {}
            if num_subspaces == 2:
                # 2 個 sub codebooks：地表用 0，高空用 1
                level_subcodebook_mapping['surface'] = [0]
                # 所有高空層使用 sub codebook 1
                for level_name in self.level_names:
                    if level_name != 'surface':
                        level_subcodebook_mapping[level_name] = [1]
            else:
                # 預設：每個 level 使用全部子 codebook（可以後續調整）
                for level_name in self.level_names:
                    level_subcodebook_mapping[level_name] = list(range(num_subspaces))

        self.level_subcodebook_mapping = level_subcodebook_mapping

        # 計算每個子空間的維度（允許不均勻分割）
        # 特殊情況：如果 num_subspaces=2，地表和高空各分配一半維度（128 維）
        if num_subspaces == 2:
            # 2 個 sub codebooks：地表和高空各 128 維
            self.sub_dims = [e_dim // 2, e_dim // 2]
            # 如果有餘數，加到第一個（地表）
            if e_dim % 2 == 1:
                self.sub_dims[0] += 1
        else:
            # 原始邏輯：地表變數的子 codebook 使用 22 維，其他 13 個各 18 維
            # 總計：22 + 13 × 18 = 22 + 234 = 256

            # 確定地表變數使用的子 codebook（通常是第一個，index 0）
            surface_subcodebook_idx = 0
            if 'surface' in self.level_subcodebook_mapping:
                surface_subcodebook_list = self.level_subcodebook_mapping['surface']
                if len(surface_subcodebook_list) > 0:
                    # 使用地表變數的第一個子 codebook
                    surface_subcodebook_idx = surface_subcodebook_list[0]

            # 地表變數：22 維
            surface_dim = 22
            # 其他子空間：平均分配剩餘維度
            remaining_dim = e_dim - surface_dim
            other_subspaces = num_subspaces - 1
            other_dim = remaining_dim // other_subspaces if other_subspaces > 0 else 0
            remainder_other = remaining_dim % other_subspaces if other_subspaces > 0 else 0

            # 計算每個子空間的維度列表
            self.sub_dims = []
            for i in range(num_subspaces):
                if i == surface_subcodebook_idx:
                    # 地表變數的子 codebook：22 維
                    self.sub_dims.append(surface_dim)
                else:
                    # 其他子 codebook：18 維（如果有餘數，分配給第一個非地表子 codebook）
                    if i == surface_subcodebook_idx + 1 and remainder_other > 0:
                        self.sub_dims.append(other_dim + remainder_other)
                    else:
                        self.sub_dims.append(other_dim)

        # 驗證總維度是否正確
        total_allocated = sum(self.sub_dims)
        if total_allocated != e_dim:
            # 調整以確保總和正確（將差值加到地表變數的子 codebook）
            diff = e_dim - total_allocated
            self.sub_dims[surface_subcodebook_idx] += diff

        # 計算每個子空間的起始和結束位置
        self.sub_dim_starts = []
        self.sub_dim_ends = []
        current_start = 0
        for sub_dim in self.sub_dims:
            self.sub_dim_starts.append(current_start)
            current_start += sub_dim
            self.sub_dim_ends.append(current_start)

        # 為了向後兼容，保留 sub_dim（平均維度）
        self.sub_dim = e_dim // num_subspaces

        # Shared pre-processing layers
        self.pre_ln = nn.LayerNorm(e_dim)
        self.pre_proj = nn.Linear(e_dim, e_dim)

        # Identity-like initialization
        with torch.no_grad():
            self.pre_proj.weight.copy_(torch.eye(e_dim) * 0.95)
            if self.pre_proj.bias is not None:
                self.pre_proj.bias.zero_()

        # 創建 num_subspaces 個子 codebook（PQ）
        # 每個子 codebook 使用對應的維度（支持不均勻分割）
        self.sub_codebooks = nn.ModuleList([
            SoftVectorQuantizer(
                n_e=n_e,
                e_dim=self.sub_dims[i],  # 使用實際的子空間維度
                entropy_loss_ratio=1.0,
                tau=tau,
                num_codebooks=1,
                l2_norm=l2_norm,
                show_usage=show_usage,
            ) for i in range(num_subspaces)
        ])

        # Initialize each sub codebook
        with torch.no_grad():
            for sub_codebook in self.sub_codebooks:
                if hasattr(sub_codebook, 'embedding'):
                    emb = sub_codebook.embedding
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
            if level_name not in token_indices:
                continue

            indices = token_indices[level_name]
            quantized_dim = quantized.shape[2]

            # Determine dimension range based on level's sub codebook mapping
            if quantized_dim < D:
                # Partial dimension: need to determine which sub codebook range to use
                subcodebook_indices = self.level_subcodebook_mapping.get(level_name, list(range(self.num_subspaces)))

                # Calculate dimension start position
                dim_start = 0
                for i in range(len(self.sub_dims)):
                    if i in subcodebook_indices:
                        break
                    dim_start += self.sub_dims[i]
                dim_end = dim_start + quantized_dim
            else:
                # Full dimension: use entire range
                dim_start = 0
                dim_end = D

            # Handle case where quantized has more tokens (from multiple vars)
            num_tokens = quantized.shape[1]
            num_indices = len(indices)

            # Select the appropriate tokens
            if num_tokens == num_indices:
                quantized_selected = quantized
            elif num_tokens > num_indices:
                # Take first num_indices tokens
                quantized_selected = quantized[:, :num_indices, :]
            else:
                # Repeat tokens if needed
                repeat_factor = (num_indices + num_tokens - 1) // num_tokens
                quantized_repeated = quantized.repeat(1, repeat_factor, 1)
                quantized_selected = quantized_repeated[:, :num_indices, :]

            # Place quantized tokens in the correct dimension range
            if quantized_dim == D:
                # Full dimension: place directly
                merged[:, indices, :] = quantized_selected
            else:
                # Partial dimension: place in the corresponding range
                merged[:, indices, dim_start:dim_end] = quantized_selected

        return merged

    def forward(self, latent_feat_norm: torch.Tensor, metadata=None):
        """
        Forward pass with PQ codebooks based on pressure level.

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
        # Release z_proj if not needed later (will be used in cosine similarity, so keep it)
        # But we can release separated_tokens after processing

        # Quantize each level with its corresponding sub codebook combination
        quantized_tokens = {}
        total_vq_loss_list = []
        level_wise_indices_dict = {}
        all_avg_probs = []
        all_max_probs = []
        total_usage = 0.0
        total_codes = 0

        for level_name, tokens in separated_tokens.items():
            # Reduced memory management: only clear cache every few levels to reduce overhead
            # (removed per-level cache clearing to improve speed)

            # 獲取該 level 使用的子 codebook 組合
            subcodebook_indices = self.level_subcodebook_mapping.get(level_name, list(range(self.num_subspaces)))
            num_subcodebooks_used = len(subcodebook_indices)

            if num_subcodebooks_used == 0:
                # 如果沒有指定子 codebook，跳過
                quantized_tokens[level_name] = tokens
                continue

            B_level, L_level, D_level = tokens.shape

            # 將 tokens 分解為對應的子空間
            # 使用預先計算的子空間維度（支持不均勻分割）
            tokens_subs = []
            for i, sub_idx in enumerate(subcodebook_indices):
                # 使用該子 codebook 對應的維度範圍
                start_dim = self.sub_dim_starts[sub_idx]
                end_dim = self.sub_dim_ends[sub_idx]
                # 確保不超出實際維度
                end_dim = min(end_dim, D_level)
                if start_dim < D_level:
                    tokens_subs.append(tokens[:, :, start_dim:end_dim])
                else:
                    # 如果超出範圍，創建零張量
                    sub_dim = self.sub_dims[sub_idx]
                    tokens_subs.append(torch.zeros((B_level, L_level, sub_dim), device=tokens.device, dtype=tokens.dtype))

            # 使用對應的子 codebook 量化每個子空間
            quantized_subs = []
            level_entropy_loss_list = []
            level_indices_list = []
            avg_prob_sum = 0.0
            max_prob_sum = 0.0
            count_chunks = 0

            for idx, (tokens_sub, sub_idx) in enumerate(zip(tokens_subs, subcodebook_indices)):
                sub_codebook = self.sub_codebooks[sub_idx]
                B_sub, L_sub, D_sub = tokens_sub.shape

                # Prepare embedding (detach to avoid keeping gradients if not needed)
                emb = sub_codebook.embedding
                if emb.dim() == 3:
                    emb = emb.reshape(-1, emb.shape[-1])
                if sub_codebook.l2_norm:
                    # Normalize in-place when possible to save memory
                    emb = F.normalize(emb, p=2, dim=-1)
                    tokens_sub = F.normalize(tokens_sub, p=2, dim=-1)

                # Flatten for processing
                z_flat = tokens_sub.reshape(B_sub * L_sub, D_sub)
                n_codes = emb.shape[0]

                # Release tokens_sub reference (z_flat is a view, but we'll recreate if needed)
                del tokens_sub

                # Chunked processing with aggressive memory management
                z_q_chunk_list = []
                sub_entropy_loss_list = []
                sub_indices_list = []
                tau = float(sub_codebook.tau)
                entropy_ratio = float(sub_codebook.entropy_loss_ratio)

                # Process one chunk at a time and immediately aggregate
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=dtype_enabled):
                    for start in range(0, B_sub * L_sub, self.chunk_size_tokens):
                        end = min(start + self.chunk_size_tokens, B_sub * L_sub)
                        z_chunk = z_flat[start:end]

                        # Compute logits and probabilities
                        logits = z_chunk @ emb.t()
                        probs = F.softmax(logits / tau, dim=-1)
                        z_q_chunk = probs @ emb

                        # Store z_q_chunk (detach if not needed for gradients immediately)
                        z_q_chunk_list.append(z_q_chunk.detach() if not z_q_chunk.requires_grad else z_q_chunk)

                        # Statistics (move to CPU immediately to save GPU memory)
                        with torch.no_grad():
                            avg_prob_sum += float(probs.mean().cpu())
                            max_prob_sum += float(probs.max(dim=-1).values.mean().cpu())
                            count_chunks += 1
                            sub_indices_list.append(probs.argmax(dim=-1).cpu().to(torch.long))

                        # Entropy loss (compute and store scalar immediately)
                        entropy_chunk = compute_entropy_loss(logits.reshape(-1, n_codes), temperature=tau)
                        sub_entropy_loss_list.append(entropy_chunk.detach() if not entropy_chunk.requires_grad else entropy_chunk)

                        # Release chunk-specific tensors immediately
                        del z_chunk, logits, probs

                        # Reduced cache clearing: only every 5 chunks to reduce overhead
                        if torch.cuda.is_available() and start % (self.chunk_size_tokens * 5) == 0:
                            torch.cuda.empty_cache()

                # Release z_flat after processing all chunks
                del z_flat

                # Aggregate statistics for this sub codebook
                if len(z_q_chunk_list) > 0:
                    z_q_flat = torch.cat(z_q_chunk_list, dim=0)
                    # Release chunk list immediately after concatenation
                    del z_q_chunk_list
                else:
                    z_q_flat = torch.zeros((B_sub * L_sub, D_sub), device=device, dtype=torch.float32, requires_grad=True)

                z_q_sub = z_q_flat.reshape(B_sub, L_sub, D_sub)
                quantized_subs.append(z_q_sub)
                # Release z_q_flat after reshape
                del z_q_flat

                # Accumulate losses and indices for this level
                if len(sub_entropy_loss_list) > 0:
                    entropy_loss = torch.stack(sub_entropy_loss_list).mean() * entropy_ratio
                    level_entropy_loss_list.append(entropy_loss)
                    del sub_entropy_loss_list

                # Collect indices from this sub codebook (move to GPU only when needed)
                if len(sub_indices_list) > 0:
                    sub_indices_flat = torch.cat(sub_indices_list, dim=0).to(device)
                    level_indices_list.append(sub_indices_flat)
                    del sub_indices_list

                # Reduced cleanup: only clear cache after each sub codebook (no synchronize)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Aggregate losses for this level
            if len(level_entropy_loss_list) > 0:
                total_vq_loss_list.extend(level_entropy_loss_list)

            # 合併量化結果（將所有子空間的量化結果拼接）
            if len(quantized_subs) > 0:
                quantized_level = torch.cat(quantized_subs, dim=-1)  # (B, L, D)
                # Release quantized_subs after concatenation
                del quantized_subs
            else:
                quantized_level = tokens

            # Store quantized level (keep simple format for compatibility)
            quantized_tokens[level_name] = quantized_level

            # Release level-specific intermediate tensors
            del tokens, tokens_subs
            # Reduced cleanup: only clear cache after each level (no synchronize to reduce overhead)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Aggregate statistics
            if count_chunks > 0:
                all_avg_probs.append(avg_prob_sum / count_chunks)
                all_max_probs.append(max_prob_sum / count_chunks)

            # Store indices: properly combine indices from all sub codebooks with offset
            # For PQ, each sub codebook has its own indices (0 to n_e-1), we need to add offset
            # to distinguish them: sub_codebook 0: 0-4095, sub_codebook 1: 4096-8191, etc.
            if len(level_indices_list) > 0:
                # Combine indices from all sub codebooks with proper offset
                # IMPORTANT: offset should be based on the global sub-codebook index, not per-level
                combined_indices_list = []
                # Ensure level_indices_list and subcodebook_indices have the same length
                if len(level_indices_list) != len(subcodebook_indices):
                    # This should not happen, but handle it gracefully
                    import warnings
                    warnings.warn(f"level_indices_list length ({len(level_indices_list)}) != subcodebook_indices length ({len(subcodebook_indices)}) for level {level_name}")
                    # Use the minimum length to avoid index errors
                    min_len = min(len(level_indices_list), len(subcodebook_indices))
                    level_indices_list = level_indices_list[:min_len]
                    subcodebook_indices = subcodebook_indices[:min_len]

                for sub_idx, sub_indices in enumerate(level_indices_list):
                    # Get the actual sub-codebook index (0, 1, 2, ...)
                    actual_subcodebook_idx = subcodebook_indices[sub_idx]

                    # Calculate global offset based on all previous sub-codebooks
                    # This ensures sub-codebook 0 uses 0-4095, sub-codebook 1 uses 4096-8191, etc.
                    global_offset = 0
                    for i in range(actual_subcodebook_idx):
                        prev_sub_codebook = self.sub_codebooks[i]
                        if hasattr(prev_sub_codebook, 'embedding'):
                            prev_n_codes = prev_sub_codebook.embedding.shape[0] if prev_sub_codebook.embedding.dim() == 2 else prev_sub_codebook.embedding.shape[1]
                        else:
                            prev_n_codes = self.n_e
                        global_offset += prev_n_codes

                    # Verify: sub_indices should be in range [0, n_codes-1] before adding offset
                    # After adding offset, they should be in range [global_offset, global_offset + n_codes - 1]
                    sub_codebook = self.sub_codebooks[actual_subcodebook_idx]
                    if hasattr(sub_codebook, 'embedding'):
                        n_codes = sub_codebook.embedding.shape[0] if sub_codebook.embedding.dim() == 2 else sub_codebook.embedding.shape[1]
                    else:
                        n_codes = self.n_e

                    # Ensure sub_indices are in valid range [0, n_codes-1]
                    sub_indices = sub_indices.clamp(0, n_codes - 1)

                    # Add global offset to indices to make them unique across all sub-codebooks
                    offset_indices = sub_indices.to(device) + global_offset
                    combined_indices_list.append(offset_indices)

                    # Debug: Log offset calculation for first few levels (only in training mode)
                    if level_name in ['surface', '1000'] and sub_idx == 0:
                        min_before = int(sub_indices.min().item()) if sub_indices.numel() > 0 else -1
                        max_before = int(sub_indices.max().item()) if sub_indices.numel() > 0 else -1
                        min_after = int(offset_indices.min().item()) if offset_indices.numel() > 0 else -1
                        max_after = int(offset_indices.max().item()) if offset_indices.numel() > 0 else -1
                        # Only log once per level to avoid spam
                        if not hasattr(self, '_debug_logged_levels'):
                            self._debug_logged_levels = set()
                        if level_name not in self._debug_logged_levels:
                            self._debug_logged_levels.add(level_name)
                            import logging
                            logger = logging.getLogger()
                            logger.info(
                                f"[PQ Debug] Level={level_name}, Sub-codebook={actual_subcodebook_idx}, "
                                f"global_offset={global_offset}, n_codes={n_codes}, "
                                f"indices_before=[{min_before}, {max_before}], "
                                f"indices_after=[{min_after}, {max_after}]"
                            )

                # Concatenate all indices from all sub-codebooks
                # For PQ, we need to include ALL sub-codebook indices for proper coverage tracking
                if len(combined_indices_list) > 0:
                    all_indices = torch.cat(combined_indices_list, dim=0)  # Shape: (B_level * L_level * num_subcodebooks,)

                    # For compatibility with existing code, we use the first sub-codebook's indices
                    # as the representative indices for this level in combined_indices
                    # But we also store all_indices_flat for coverage tracking
                    if len(all_indices) >= B_level * L_level:
                        # Use first sub-codebook's indices (with offset) as representative
                        first_sub_indices = combined_indices_list[0]
                        if len(first_sub_indices) >= B_level * L_level:
                            indices_level = first_sub_indices[:B_level * L_level].reshape(B_level, 1, L_level).to(torch.long)
                        else:
                            padding = torch.zeros(B_level * L_level - len(first_sub_indices), dtype=torch.long, device=device)
                            indices_level = torch.cat([first_sub_indices, padding], dim=0).reshape(B_level, 1, L_level).to(torch.long)
                    else:
                        # Pad if needed
                        padding = torch.zeros(B_level * L_level - len(all_indices), dtype=torch.long, device=device)
                        indices_level = torch.cat([all_indices[:B_level * L_level], padding], dim=0).reshape(B_level, 1, L_level).to(torch.long)

                    # Store both the representative indices (for combined_indices) and all indices (for coverage)
                    level_wise_indices_dict[level_name] = {
                        'representative': indices_level,
                        'all_indices_flat': all_indices  # All sub-codebook indices flattened for coverage tracking
                    }

            # Usage statistics
            for sub_idx in subcodebook_indices:
                sub_codebook = self.sub_codebooks[sub_idx]
                if hasattr(sub_codebook, 'embedding'):
                    emb = sub_codebook.embedding
                    n_codes = emb.shape[0] if emb.dim() == 2 else emb.shape[1]
                    total_codes += n_codes

        # Merge quantized tokens back to original order
        quantized_latent = self._merge_tokens(quantized_tokens, token_indices, (B, L_total, D))

        # Release separated_tokens and quantized_tokens after merging (but keep token_indices for combined_indices)
        del separated_tokens, quantized_tokens

        # Aggregate VQ loss
        if len(total_vq_loss_list) > 0:
            total_vq_loss = sum(total_vq_loss_list)
            del total_vq_loss_list
        else:
            total_vq_loss = torch.tensor(0.0, device=device, requires_grad=True)

        # Aggregate statistics
        avg_probs_global = torch.tensor(sum(all_avg_probs) / max(1, len(all_avg_probs)), device=device)
        max_probs_global = torch.tensor(sum(all_max_probs) / max(1, len(all_max_probs)), device=device)
        usage_ratio = total_usage / max(1, total_codes) if total_codes > 0 else torch.tensor(0.0, device=device)

        # Cosine similarity
        with torch.no_grad():
            zq_z_cos = F.cosine_similarity(
                z_proj.reshape(-1, D),
                quantized_latent.reshape(-1, D),
                dim=-1
            ).mean()

        # Create combined indices tensor (need token_indices here, so don't delete it yet)
        # Also collect all sub-codebook indices for proper coverage tracking
        combined_indices = torch.zeros((B, 1, L_total), dtype=torch.long, device=device)
        all_subcodebook_indices_list = []  # Collect all indices from all sub-codebooks for coverage

        # First pass: collect all_indices_flat from all levels (even if not in token_indices)
        # This ensures we track all sub-codebooks for coverage calculation
        for level_name, indices_data in level_wise_indices_dict.items():
            # Collect all sub-codebook indices for coverage tracking (regardless of token_indices)
            if isinstance(indices_data, dict) and 'all_indices_flat' in indices_data:
                all_subcodebook_indices_list.append(indices_data['all_indices_flat'])

        # Second pass: create combined_indices using representative indices
        for level_name, indices_data in level_wise_indices_dict.items():
            if level_name in token_indices:
                original_indices = token_indices[level_name]
                if isinstance(original_indices, torch.Tensor):
                    original_indices = original_indices.to(torch.long)
                else:
                    original_indices = torch.tensor(original_indices, dtype=torch.long, device=device)

                # Handle both old format (tensor) and new format (dict with 'representative' and 'all_indices_flat')
                if isinstance(indices_data, dict):
                    indices_level = indices_data['representative'].to(torch.long)
                else:
                    # Old format: just a tensor
                    indices_level = indices_data.to(torch.long)

                B_level, _, L_level = indices_level.shape
                num_original = len(original_indices)

                if num_original == L_level:
                    combined_indices[:, :, original_indices] = indices_level
                elif num_original > L_level:
                    repeat_factor = (num_original + L_level - 1) // L_level
                    indices_repeated = indices_level.repeat(1, 1, repeat_factor)
                    combined_indices[:, :, original_indices] = indices_repeated[:, :, :num_original]
                else:
                    combined_indices[:, :, original_indices] = indices_level[:, :, :num_original]

        # Concatenate all sub-codebook indices for coverage tracking
        all_subcodebook_indices_flat = None
        if len(all_subcodebook_indices_list) > 0:
            all_subcodebook_indices_flat = torch.cat(all_subcodebook_indices_list, dim=0)
            # Debug: verify that we have indices from all sub-codebooks
            # For 2 sub-codebooks, we should see indices in both [0, 4095] and [4096, 8191] ranges
            if all_subcodebook_indices_flat.numel() > 0:
                min_idx = int(all_subcodebook_indices_flat.min().item())
                max_idx = int(all_subcodebook_indices_flat.max().item())
                # Debug: Log per-level contribution to help diagnose issues
                if not hasattr(self, '_debug_logged_all_indices'):
                    self._debug_logged_all_indices = True
                    import logging
                    logger = logging.getLogger()
                    logger.info(
                        f"[PQ Debug] all_subcodebook_indices_flat: "
                        f"min={min_idx}, max={max_idx}, "
                        f"num_levels={len(all_subcodebook_indices_list)}, "
                        f"level_names={list(level_wise_indices_dict.keys())}"
                    )
                    # Log per-level index ranges
                    for level_name, indices_data in level_wise_indices_dict.items():
                        if isinstance(indices_data, dict) and 'all_indices_flat' in indices_data:
                            level_indices = indices_data['all_indices_flat']
                            if level_indices.numel() > 0:
                                level_min = int(level_indices.min().item())
                                level_max = int(level_indices.max().item())
                                logger.info(
                                    f"[PQ Debug] Level {level_name}: "
                                    f"indices range=[{level_min}, {level_max}], "
                                    f"count={level_indices.numel()}"
                                )
                # This will help us verify that both sub-codebooks are being tracked

        # Release token_indices after creating combined_indices
        del token_indices
        # Final cleanup: clear cache once at the end (no synchronize to reduce overhead)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        vq_stats = {
            'indices': combined_indices,
            'used_indices': combined_indices,
            'avg_probs': avg_probs_global,
            'max_probs': max_probs_global,
            'zq_z_cos': zq_z_cos,
            'codebook_usage': usage_ratio,
            'z_proj': z_proj,
            'z_q': quantized_latent,
            'hierarchical_levels': list(level_wise_indices_dict.keys()),  # Use level_wise_indices_dict instead of separated_tokens
            'level_wise_indices': level_wise_indices_dict,
            'all_subcodebook_indices_flat': all_subcodebook_indices_flat,  # All sub-codebook indices for proper coverage tracking
        }

        return quantized_latent, total_vq_loss, vq_stats

