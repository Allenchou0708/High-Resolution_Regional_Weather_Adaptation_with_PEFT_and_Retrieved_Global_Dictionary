#!/usr/bin/env python3
"""
Independent analysis script for visualizing top-10 code physical patterns.

Usage:
    python code_pattern_analysis.py \
        --checkpoint_path <path_to_stage2_checkpoint.pth> \
        --codebook_path <path_to_stage1_codebook.pth or .npy> \
        --root_dir <dataset_root> \
        --leadtime <leadtime> \
        --rollout_step <rollout_step> \
        --codebook_size <codebook_size> \
        [--use_aurora_13b] \
        [--output_dir <output_directory>] \
        [--max_batches <max_batches_to_analyze>] \
        [--max_samples_per_code <max_samples_per_code>]
"""

import sys
import argparse
import os
import gc
from tqdm import tqdm
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Conditional import
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ, AuroraWithVQ
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    AuroraWithVQ = None
    VQ_AVAILABLE = False

from aurora.batch import Batch, Metadata
from dataset import Raw_ERA5

# Force reset CUDA environment
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ.pop("CUDA_DEVICE_ORDER", None)
os.environ.pop("CUDA_CACHE_DISABLE", None)
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if torch.cuda.is_available():
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
gc.collect()

if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

def find_codebook_tensor(checkpoint, codebook_size):
    """Recursively find codebook tensor in checkpoint dict."""
    if not isinstance(checkpoint, dict):
        return None

    candidate_keys = [
        'aurora_vq.embedding.weight',
        'model.aurora_vq.embedding.weight',
        'aurora_vq.softvq.embedding',
        'aurora_vq.softvq.embedding.weight',
        'model.aurora_vq.softvq.embedding',
        'model.aurora_vq.softvq.embedding.weight',
        'embedding.weight',
        'embedding',
        'codebook',
        'model.codebook',
    ]
    for k in candidate_keys:
        if k in checkpoint and isinstance(checkpoint[k], torch.Tensor):
            return checkpoint[k]

    wrapped = None
    for wrap_key in ['model_state_dict', 'state_dict']:
        if wrap_key in checkpoint and isinstance(checkpoint[wrap_key], dict):
            wrapped = checkpoint[wrap_key]
            break
    search_space = wrapped if wrapped is not None else checkpoint

    def iter_tensors(d, prefix=''):
        for key, val in d.items():
            full = f"{prefix}{key}"
            if isinstance(val, dict):
                yield from iter_tensors(val, full + '.')
            elif isinstance(val, torch.Tensor):
                yield full, val

    name_hint_candidates = []
    for full_k, t in iter_tensors(search_space):
        low = full_k.lower()
        if ('embedding' in low) or ('codebook' in low) or ('aurora_vq' in low):
            name_hint_candidates.append((full_k, t))

    def pick_best_by_shape(cands):
        best = None
        best_score = -1
        for _, ten in cands:
            if not isinstance(ten, torch.Tensor):
                continue
            shape = tuple(ten.shape)
            score = 0
            if len(shape) == 2:
                if shape[0] == codebook_size:
                    score = 3
                elif shape[1] == codebook_size:
                    score = 2
            elif len(shape) == 3:
                if shape[0] in (1,) and shape[1] == codebook_size:
                    score = 4
                else:
                    score = 1
            if score > best_score:
                best = ten
                best_score = score
        return best

    if name_hint_candidates:
        best = pick_best_by_shape(name_hint_candidates)
        if best is not None:
            return best

    all_tensors = list(iter_tensors(search_space))
    if all_tensors:
        best = pick_best_by_shape(all_tensors)
        if best is not None:
            return best

    return None


def load_codebook(model, codebook_path, codebook_size, log=True):
    """Load Stage 1 codebook into VQDConv D layer."""
    if not codebook_path:
        if log:
            print("No codebook path provided. Using random initialization.")
        return

    try:
        if log:
            print(f"Loading codebook from: {codebook_path}")

        file_ext = os.path.splitext(codebook_path)[1].lower()
        codebook_tensor = None

        if file_ext == '.npy':
            if log:
                print("Detected .npy file format (k-means codebook). Loading directly...")
            kmeans_array = np.load(codebook_path)
            codebook_tensor = torch.from_numpy(kmeans_array).float()
            if log:
                print(f"Loaded k-means codebook. Shape: {codebook_tensor.shape}")
        else:
            if log:
                print("Detected .pth checkpoint file format. Extracting codebook...")
            checkpoint = torch.load(codebook_path, map_location='cpu', weights_only=False)

            if isinstance(checkpoint, dict):
                for container in [checkpoint.get('model_state_dict', {}), checkpoint.get('state_dict', {}), checkpoint]:
                    if not isinstance(container, dict):
                        continue
                    if 'aurora_vq.softvq.embedding' in container and isinstance(container['aurora_vq.softvq.embedding'], torch.Tensor):
                        codebook_tensor = container['aurora_vq.softvq.embedding']
                        if log:
                            print("Found codebook at: aurora_vq.softvq.embedding")
                        break
                    if 'aurora_vq.embedding.weight' in container and isinstance(container['aurora_vq.embedding.weight'], torch.Tensor):
                        codebook_tensor = container['aurora_vq.embedding.weight']
                        if log:
                            print("Found codebook at: aurora_vq.embedding.weight")
                        break
            if codebook_tensor is None:
                codebook_tensor = find_codebook_tensor(checkpoint, codebook_size)

        if codebook_tensor is not None and hasattr(model, 'vq_dconv'):
            emb_2d = codebook_tensor
            shape = tuple(emb_2d.shape)

            if len(shape) == 3 and shape[0] == 1:
                emb_2d = emb_2d.reshape(shape[1], shape[2])
            elif len(shape) == 2:
                if shape[1] == codebook_size and shape[0] != codebook_size:
                    emb_2d = emb_2d.t().contiguous()
            else:
                raise ValueError(f"Unsupported codebook tensor shape: {shape}")

            if emb_2d.shape[0] != codebook_size:
                raise ValueError(
                    f"Codebook size mismatch: expected {codebook_size}, got {emb_2d.shape[0]}"
                )

            expected_e_dim = 256
            actual_e_dim = emb_2d.shape[1]

            if actual_e_dim == expected_e_dim:
                if log:
                    print(f"Detected AuroraSmall codebook (e_dim={actual_e_dim}). Loading directly.")
                model.vq_dconv.load_codebook_weights(emb_2d)
                if log:
                    print(f"Successfully loaded codebook to VQDConv D layer. Shape: {tuple(emb_2d.shape)}")
            elif actual_e_dim == 512:
                if log:
                    print(f"Detected Aurora 13B codebook (e_dim={actual_e_dim}). Using dynamic projection.")
                codebook_projection = torch.nn.Linear(512, 256, bias=False)
                torch.nn.init.xavier_uniform_(codebook_projection.weight, gain=1.0)
                model.codebook_projection = codebook_projection
                model.vq_dconv.load_codebook_weights(emb_2d, codebook_projection=codebook_projection)
                if log:
                    print(f"Loaded Aurora 13B codebook with dynamic projection.")
            else:
                raise ValueError(
                    f"Unsupported codebook embedding dimension: {actual_e_dim}. "
                    f"Expected 256 (AuroraSmall) or 512 (Aurora 13B)."
                )
        else:
            if log:
                print("Warning: Could not find codebook tensor or VQDConv not found")

    except Exception as e:
        if log:
            print(f"Failed to load codebook: {e}")
        raise


def forward_with_forced_code(model, input_batch, leadtime, forced_code_id, device):
    """
    Forward pass with forced code selection: all spatial positions use the specified code.

    This allows us to visualize the pure contribution of a single code.
    """
    model.eval()
    original_forward = model.vq_dconv.forward

    def forced_forward(x, spatial_size=None, time_steps=None):
        """Modified forward that forces all positions to use forced_code_id."""
        # Channel compression: 1024 -> 256
        x_compressed = model.vq_dconv.channel_compression(x)

        # Force lambda_rd to be very low (close to 0) so that Z_VQ dominates
        # This ensures we see the pure contribution of the forced code
        # sigmoid(lambda_rd) ≈ 0 means: F ≈ 0 * X + 1 * Z_VQ = Z_VQ
        # We use a large negative value to make sigmoid(lambda_rd) ≈ 0
        # Shape should match what lambda_generator would produce (B, 1) or (B, 1, H, W)
        B = x.shape[0]
        lambda_rd = torch.full((B, 1), -10.0, device=x.device, dtype=x.dtype)  # sigmoid(-10) ≈ 0.000045

        # Apply weight normalization first (before extracting codebook vector) if method exists
        if hasattr(model.vq_dconv, '_apply_weight_normalization'):
            model.vq_dconv._apply_weight_normalization()

        # Directly extract the codebook vector for forced_code_id
        # D.weight shape is (256, atoms, 1, 1)
        # D.weight[:, forced_code_id, 0, 0] is the 256-dim vector for this code
        codebook_vector = model.vq_dconv.D.weight[:, forced_code_id, 0, 0].clone()  # (256,)

        # Replicate this vector across all spatial positions and batch
        # Shape: (B, 256, H, W)
        # Use the shape after compression
        _, _, H, W = x_compressed.shape
        x_forced = codebook_vector.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)

        # Channel expansion: 256 -> 1024
        prior = model.vq_dconv.channel_expansion(x_forced)

        # Build indices stats (all positions use forced_code_id)
        indices = torch.full((B, H, W), forced_code_id, dtype=torch.int32, device=x.device)
        avg_probs = torch.tensor(1.0, device=x.device)  # One-hot, so probability is 1.0
        max_probs = torch.tensor(1.0, device=x.device)

        stats = {
            'indices_hw': indices,
            'avg_probs': avg_probs,
            'max_probs': max_probs,
        }
        r_cg = None
        return prior, r_cg, stats, lambda_rd

    # Temporarily replace forward method
    model.vq_dconv.forward = forced_forward

    try:
        if torch.cuda.is_available():
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                pred, vq_loss, vq_stats = model.forward(input_batch, leadtime=leadtime)
        else:
            pred, vq_loss, vq_stats = model.forward(input_batch, leadtime=leadtime)
    finally:
        # Restore original forward method
        model.vq_dconv.forward = original_forward

    return pred, vq_stats


def collect_code_usage_stats(model, test_loader, device, leadtime, max_batches=None, max_samples_per_code=1, log=True):
    """
    Collect code usage statistics from testing set.

    Returns:
        counts: torch.Tensor of shape (codebook_size,) with usage counts
        code_patterns: dict mapping code_id -> list of pattern data
    """
    model.eval()
    codebook_size = model.vq_dconv.atoms if hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, 'atoms') else 512
    counts = torch.zeros(codebook_size, dtype=torch.long)
    code_patterns = {i: [] for i in range(codebook_size)}
    collected_samples = {i: set() for i in range(codebook_size)}  # Track (batch_idx, sample_idx) to avoid duplicates

    vars_dict = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    with torch.no_grad():
        for batch_idx, (test_input, _) in enumerate(tqdm(test_loader, desc="Collecting code usage", leave=False)):
            if max_batches is not None and batch_idx >= max_batches:
                break

            current_times = []
            for current_time in test_input["time"]:
                current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))

            static_vars = {k: test_input["static_vars"][k][0] for k in vars_dict["static_vars"]}
            lat = test_input["lat"][0]
            lon = test_input["lon"][0]
            atmos_levels = tuple(int(level) for level in test_input["atmos_levels"][0])

            input_batch = Batch(
                surf_vars=test_input["surf_vars"],
                static_vars=static_vars,
                atmos_vars=test_input["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=current_times,
                    atmos_levels=atmos_levels,
                )
            ).to(device)

            if torch.cuda.is_available():
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    pred, _, vq_stats = model.forward(input_batch, leadtime=leadtime)
            else:
                pred, _, vq_stats = model.forward(input_batch, leadtime=leadtime)

            # Extract indices_hw from vq_stats
            indices_hw = None
            if isinstance(vq_stats, dict):
                for key in ['indices_hw', 'indices', 'min_encoding_indices']:
                    if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                        indices_hw = vq_stats[key]
                        break

            if indices_hw is None:
                continue

            # Update usage counts
            indices_flat = indices_hw.detach().cpu().reshape(-1)
            hist = torch.bincount(indices_flat, minlength=codebook_size)
            counts += hist.to(counts.dtype)

            # Collect patterns for each code (limit samples per code)
            indices_hw_cpu = indices_hw.detach().cpu()
            B, H, W = indices_hw_cpu.shape

            for code_id in range(codebook_size):
                if len(code_patterns[code_id]) >= max_samples_per_code:
                    continue

                mask = (indices_hw_cpu == code_id)
                if mask.any():
                    for sample_idx in range(B):
                        if len(code_patterns[code_id]) >= max_samples_per_code:
                            break
                        sample_mask = mask[sample_idx]
                        if sample_mask.any():
                            # Check if we've already collected this (batch_idx, sample_idx) pair
                            sample_key = (batch_idx, sample_idx)
                            if sample_key in collected_samples[code_id]:
                                continue

                            # Extract single sample prediction
                            sample_pred_surf = {k: v[sample_idx:sample_idx+1] for k, v in pred.surf_vars.items()}
                            sample_pred_atmos = {k: v[sample_idx:sample_idx+1] for k, v in pred.atmos_vars.items()}
                            sample_pred_static = {k: v for k, v in pred.static_vars.items()}

                            sample_pred = Batch(
                                surf_vars=sample_pred_surf,
                                atmos_vars=sample_pred_atmos,
                                static_vars=sample_pred_static,
                                metadata=pred.metadata
                            )

                            code_patterns[code_id].append({
                                'pred': sample_pred,
                                'indices': indices_hw_cpu[sample_idx],
                                'batch_idx': batch_idx,
                                'sample_idx': sample_idx,
                                'code_id': code_id
                            })
                            collected_samples[code_id].add(sample_key)

    return counts, code_patterns


def collect_single_code_patterns(model, test_loader, device, leadtime, top_code_ids, max_batches=10, log=True):
    """
    Collect patterns by forcing each code to be used exclusively.
    This shows the pure contribution of each code.
    """
    model.eval()
    code_patterns = {}

    vars_dict = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    with torch.no_grad():
        # Use first batch as representative sample
        for batch_idx, (test_input, _) in enumerate(test_loader):
            if batch_idx >= 1:  # Only use first batch
                break

            current_times = []
            for current_time in test_input["time"]:
                current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))

            static_vars = {k: test_input["static_vars"][k][0] for k in vars_dict["static_vars"]}
            lat = test_input["lat"][0]
            lon = test_input["lon"][0]
            atmos_levels = tuple(int(level) for level in test_input["atmos_levels"][0])

            input_batch = Batch(
                surf_vars=test_input["surf_vars"],
                static_vars=static_vars,
                atmos_vars=test_input["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=current_times,
                    atmos_levels=atmos_levels,
                )
            ).to(device)

            # For each top code, force it to be used and collect prediction
            for code_id in top_code_ids:
                pred, vq_stats = forward_with_forced_code(
                    model, input_batch, leadtime, code_id, device
                )

                # Denormalize predictions to physical units before visualization
                if hasattr(model, 'surf_stats'):
                    pred = pred.unnormalise(surf_stats=model.surf_stats)
                else:
                    if log:
                        print(f"[Warning] Model does not have surf_stats, predictions will remain normalized")

                # Extract first sample
                sample_pred_surf = {k: v[0:1] for k, v in pred.surf_vars.items()}
                sample_pred_atmos = {k: v[0:1] for k, v in pred.atmos_vars.items()}
                sample_pred_static = {k: v for k, v in pred.static_vars.items()}

                sample_pred = Batch(
                    surf_vars=sample_pred_surf,
                    atmos_vars=sample_pred_atmos,
                    static_vars=sample_pred_static,
                    metadata=pred.metadata
                )

                code_patterns[code_id] = [{
                    'pred': sample_pred,
                    'indices': torch.full((pred.spatial_shape[0], pred.spatial_shape[1]), code_id, dtype=torch.int32),
                    'batch_idx': 0,
                    'sample_idx': 0,
                    'code_id': code_id
                }]

    return code_patterns


def visualize_code_patterns(code_patterns, top_code_ids, vars_dict, atmos_levels, output_dir, log=True, code_usage_stats=None, codebook_size=None):
    """Visualize physical patterns for top codes.

    Only visualizes 4 specific variables: 2t, 10u, t850, z500.
    Each variable uses its own independent colorbar range.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Find indices for 850 and 500 hPa levels
    level_850_idx = None
    level_500_idx = None
    if atmos_levels and len(atmos_levels) > 0:
        try:
            atmos_levels_list = list(atmos_levels) if isinstance(atmos_levels, (tuple, list)) else [atmos_levels]
            if log:
                print(f"[Visualization] Available atmospheric levels: {atmos_levels_list}")
            if 850 in atmos_levels_list:
                level_850_idx = atmos_levels_list.index(850)
                if log:
                    print(f"[Visualization] Found 850 hPa at index {level_850_idx}")
            else:
                if log:
                    print(f"[Visualization] Warning: 850 hPa level not found in {atmos_levels_list}")
            if 500 in atmos_levels_list:
                level_500_idx = atmos_levels_list.index(500)
                if log:
                    print(f"[Visualization] Found 500 hPa at index {level_500_idx}")
            else:
                if log:
                    print(f"[Visualization] Warning: 500 hPa level not found in {atmos_levels_list}")

        except (ValueError, AttributeError, TypeError) as e:
            if log:
                print(f"[Visualization] Warning: Could not parse atmos_levels: {e}")

    # Define the 4 variables to visualize: (var_type, var_name, level_idx, level_label)
    target_vars = [
        ('surf', '2t', None, '2t'),
        ('surf', '10u', None, '10u'),
        ('atmos', 't', level_850_idx, 't850'),
        ('atmos', 'z', level_500_idx, 'z500'),
    ]

    # Step 1: Collect global min/max for each variable across all codes
    # This ensures all plots use the same colorbar range for fair comparison
    global_ranges = {}  # {(var_type, var_name, level_idx, level_label): (vmin, vmax)}
    global_diff_ranges = {}  # {(var_type, var_name, level_idx, level_label): (vmin, vmax)} for diff maps

    for var_type, var_name, level_idx, level_label in target_vars:
        all_values = []

        for code_id in top_code_ids:
            if code_id not in code_patterns or len(code_patterns[code_id]) == 0:
                continue

            patterns = code_patterns[code_id]
            for pattern_data in patterns:
                pred = pattern_data['pred']

                try:
                    if var_type == 'surf':
                        if var_name not in pred.surf_vars:
                            continue
                        var_data = pred.surf_vars[var_name]
                        if var_data.dim() >= 3:
                            var_2d = var_data[0, 0]  # (B, T, H, W) -> (H, W)
                        elif var_data.dim() == 2:
                            var_2d = var_data[0]      # (B, H, W) -> (H, W)
                        else:
                            var_2d = var_data

                        if var_2d.dim() == 2:
                            all_values.append(var_2d.detach().cpu().numpy())

                    elif var_type == 'atmos':
                        if var_name not in pred.atmos_vars:
                            continue
                        var_data = pred.atmos_vars[var_name]
                        level_to_use = level_idx if level_idx is not None else 0

                        if var_data.dim() == 5:
                            var_2d = var_data[0, 0, level_to_use]  # (B, T, L, H, W) -> (H, W)
                        elif var_data.dim() == 4:
                            if var_data.shape[1] == 1:
                                var_2d = var_data[0, 0, level_to_use]
                            else:
                                var_2d = var_data[0, level_to_use]
                        elif var_data.dim() == 3:
                            var_2d = var_data[0, level_to_use]
                        elif var_data.dim() == 2:
                            var_2d = var_data[0]
                        else:
                            continue

                        if var_2d.dim() == 2:
                            all_values.append(var_2d.detach().cpu().numpy())
                except Exception:
                    continue

        if len(all_values) > 0:
            # Concatenate all values and compute global min/max
            all_values_array = np.concatenate([v.flatten() for v in all_values])
            vmin = float(np.nanmin(all_values_array))
            vmax = float(np.nanmax(all_values_array))
            global_ranges[(var_type, var_name, level_idx, level_label)] = (vmin, vmax)
        else:
            if log:
                print(f"  {level_label}: No data found, skipping")

    # Step 1.6: Collect global min/max for diff maps across all codes
    if len(top_code_ids) > 1:
        # Use first code as reference
        ref_code_id = top_code_ids[0]
        if ref_code_id in code_patterns and len(code_patterns[ref_code_id]) > 0:
            ref_pattern = code_patterns[ref_code_id][0]
            ref_pred = ref_pattern['pred']

            for other_code_id in top_code_ids[1:]:  # Compare with reference
                if other_code_id not in code_patterns or len(code_patterns[other_code_id]) == 0:
                    continue

                other_pattern = code_patterns[other_code_id][0]
                other_pred = other_pattern['pred']

                for var_type, var_name, level_idx, level_label in target_vars:
                    try:
                        if var_type == 'surf':
                            if var_name not in ref_pred.surf_vars or var_name not in other_pred.surf_vars:
                                continue
                            ref_data = ref_pred.surf_vars[var_name]
                            other_data = other_pred.surf_vars[var_name]

                            if ref_data.dim() >= 3:
                                ref_2d = ref_data[0, 0]
                            elif ref_data.dim() == 2:
                                ref_2d = ref_data[0]
                            else:
                                ref_2d = ref_data

                            if other_data.dim() >= 3:
                                other_2d = other_data[0, 0]
                            elif other_data.dim() == 2:
                                other_2d = other_data[0]
                            else:
                                other_2d = other_data

                        elif var_type == 'atmos':
                            if var_name not in ref_pred.atmos_vars or var_name not in other_pred.atmos_vars:
                                continue
                            ref_data = ref_pred.atmos_vars[var_name]
                            other_data = other_pred.atmos_vars[var_name]
                            level_to_use = level_idx if level_idx is not None else 0

                            if ref_data.dim() == 5:
                                ref_2d = ref_data[0, 0, level_to_use]
                            elif ref_data.dim() == 4:
                                if ref_data.shape[1] == 1:
                                    ref_2d = ref_data[0, 0, level_to_use]
                                else:
                                    ref_2d = ref_data[0, level_to_use]
                            elif ref_data.dim() == 3:
                                ref_2d = ref_data[0, level_to_use]
                            elif ref_data.dim() == 2:
                                ref_2d = ref_data[0]
                            else:
                                continue

                            if other_data.dim() == 5:
                                other_2d = other_data[0, 0, level_to_use]
                            elif other_data.dim() == 4:
                                if other_data.shape[1] == 1:
                                    other_2d = other_data[0, 0, level_to_use]
                                else:
                                    other_2d = other_data[0, level_to_use]
                            elif other_data.dim() == 3:
                                other_2d = other_data[0, level_to_use]
                            elif other_data.dim() == 2:
                                other_2d = other_data[0]
                            else:
                                continue

                    except Exception as e:
                        if log:
                            print(f"{level_label}: Error computing difference - {e}")

    # Step 1.6: Collect global min/max for diff maps across all codes
    if len(top_code_ids) > 1:
        ref_code_id = top_code_ids[0]
        if ref_code_id in code_patterns and len(code_patterns[ref_code_id]) > 0:
            ref_pattern = code_patterns[ref_code_id][0]
            ref_pred = ref_pattern['pred']

            for var_type, var_name, level_idx, level_label in target_vars:
                all_diff_values = []

                for other_code_id in top_code_ids[1:]:
                    if other_code_id not in code_patterns or len(code_patterns[other_code_id]) == 0:
                        continue

                    other_pattern = code_patterns[other_code_id][0]
                    other_pred = other_pattern['pred']

                    try:
                        if var_type == 'surf':
                            if var_name not in ref_pred.surf_vars or var_name not in other_pred.surf_vars:
                                continue
                            ref_data = ref_pred.surf_vars[var_name]
                            other_data = other_pred.surf_vars[var_name]

                            if ref_data.dim() >= 3:
                                ref_2d = ref_data[0, 0]
                            elif ref_data.dim() == 2:
                                ref_2d = ref_data[0]
                            else:
                                ref_2d = ref_data

                            if other_data.dim() >= 3:
                                other_2d = other_data[0, 0]
                            elif other_data.dim() == 2:
                                other_2d = other_data[0]
                            else:
                                other_2d = other_data

                            if ref_2d.dim() == 2 and other_2d.dim() == 2:
                                diff_2d = (other_2d - ref_2d).detach().cpu().numpy()
                                all_diff_values.append(diff_2d)

                        elif var_type == 'atmos':
                            if var_name not in ref_pred.atmos_vars or var_name not in other_pred.atmos_vars:
                                continue
                            ref_data = ref_pred.atmos_vars[var_name]
                            other_data = other_pred.atmos_vars[var_name]
                            level_to_use = level_idx if level_idx is not None else 0

                            if ref_data.dim() == 5:
                                ref_2d = ref_data[0, 0, level_to_use]
                            elif ref_data.dim() == 4:
                                if ref_data.shape[1] == 1:
                                    ref_2d = ref_data[0, 0, level_to_use]
                                else:
                                    ref_2d = ref_data[0, level_to_use]
                            elif ref_data.dim() == 3:
                                ref_2d = ref_data[0, level_to_use]
                            elif ref_data.dim() == 2:
                                ref_2d = ref_data[0]
                            else:
                                continue

                            if other_data.dim() == 5:
                                other_2d = other_data[0, 0, level_to_use]
                            elif other_data.dim() == 4:
                                if other_data.shape[1] == 1:
                                    other_2d = other_data[0, 0, level_to_use]
                                else:
                                    other_2d = other_data[0, level_to_use]
                            elif other_data.dim() == 3:
                                other_2d = other_data[0, level_to_use]
                            elif other_data.dim() == 2:
                                other_2d = other_data[0]
                            else:
                                continue

                            if ref_2d.dim() == 2 and other_2d.dim() == 2:
                                diff_2d = (other_2d - ref_2d).detach().cpu().numpy()
                                all_diff_values.append(diff_2d)
                    except Exception:
                        continue

                if len(all_diff_values) > 0:
                    # Concatenate all diff values and compute global min/max
                    all_diff_array = np.concatenate([v.flatten() for v in all_diff_values])
                    diff_vmin = float(np.nanmin(all_diff_array))
                    diff_vmax = float(np.nanmax(all_diff_array))
                    # For diff maps, we want symmetric range centered at 0
                    abs_max = max(abs(diff_vmin), abs(diff_vmax))
                    global_diff_ranges[(var_type, var_name, level_idx, level_label)] = (-abs_max, abs_max)

    # Step 2: Visualize each code with pattern and diff in one figure
    ref_code_id = top_code_ids[0] if len(top_code_ids) > 1 else None
    ref_pattern = None
    ref_pred = None
    if ref_code_id and ref_code_id in code_patterns and len(code_patterns[ref_code_id]) > 0:
        ref_pattern = code_patterns[ref_code_id][0]
        ref_pred = ref_pattern['pred']

    for code_id in top_code_ids:
        if code_id not in code_patterns or len(code_patterns[code_id]) == 0:
            continue

        patterns = code_patterns[code_id]

        # Check which target variables are available
        first_pred = patterns[0]['pred']
        available_vars = []
        for var_type, var_name, level_idx, level_label in target_vars:
            if var_type == 'surf':
                if var_name in first_pred.surf_vars:
                    available_vars.append((var_type, var_name, level_idx, level_label))
            elif var_type == 'atmos':
                if var_name in first_pred.atmos_vars:
                    var_data = first_pred.atmos_vars[var_name]
                    # Check if the required level exists
                    if level_idx is not None:
                        # Determine level dimension based on tensor shape
                        # Shape could be: (B, T, L, H, W) or (B, L, H, W) or (B, H, W)
                        if var_data.dim() >= 5:
                            # Shape: (B, T, L, H, W) - level is at dim 2
                            level_dim_size = var_data.shape[2]
                        elif var_data.dim() == 4:
                            # Could be (B, T, L, H, W) with T=1, or (B, L, H, W)
                            # Check if second dim is 1 (time) or level
                            if var_data.shape[1] == 1:
                                # (B, 1, L, H, W) - level is at dim 2
                                level_dim_size = var_data.shape[2]
                            else:
                                # (B, L, H, W) - level is at dim 1
                                level_dim_size = var_data.shape[1]
                        elif var_data.dim() == 3:
                            # Shape: (B, L, H, W) - level is at dim 1
                            level_dim_size = var_data.shape[1]
                        else:
                            level_dim_size = 0

                        if level_dim_size > level_idx:
                            available_vars.append((var_type, var_name, level_idx, level_label))
                        elif log:
                            print(f"[Visualization] Warning: Level index {level_idx} out of range for {var_name} (shape: {var_data.shape}, level_dim_size: {level_dim_size})")
                    else:
                        # Fallback: use first level if specific level not found
                        available_vars.append((var_type, var_name, 0, level_label))

        n_vars = len(available_vars)
        if n_vars == 0:
            print(f"Warning: None of the target variables available for code {code_id}, skipping")
            continue

        # Create figure with 2 rows: pattern (row 0) and diff (row 1)
        # Only show diff if this is not the reference code
        show_diff = (code_id != ref_code_id) and (ref_pred is not None)
        n_rows = 2 if show_diff else 1

        fig = plt.figure(figsize=(n_vars * 3.5, n_rows * 3))
        # Adjust top margin to make room for subtitle
        if code_usage_stats and code_id in code_usage_stats:
            fig.subplots_adjust(top=0.90)

        # Get lat and lon from metadata for setting map extent
        pattern_data = patterns[0]
        pred = pattern_data['pred']
        if hasattr(pred, 'metadata') and pred.metadata is not None:
            lat = pred.metadata.lat
            lon = pred.metadata.lon
            # Convert to numpy if needed
            if isinstance(lat, torch.Tensor):
                lat = lat.detach().cpu().numpy()
            if isinstance(lon, torch.Tensor):
                lon = lon.detach().cpu().numpy()
            # Handle 2D lat/lon (take first row/column)
            if lat.ndim == 2:
                lat = lat[:, 0]
            if lon.ndim == 2:
                lon = lon[0, :]
            # Flatten if needed
            if lat.ndim > 1:
                lat = lat.flatten()
            if lon.ndim > 1:
                lon = lon.flatten()
            lon_min, lon_max = float(lon.min()), float(lon.max())
            lat_min, lat_max = float(lat.min()), float(lat.max())
        else:
            # Default global extent if metadata not available
            lon_min, lon_max = -180, 180
            lat_min, lat_max = -90, 90

        # Create axes with cartopy projection
        axes = []
        for row in range(n_rows):
            row_axes = []
            for col in range(n_vars):
                ax = fig.add_subplot(n_rows, n_vars, row * n_vars + col + 1, projection=ccrs.PlateCarree())
                ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
                row_axes.append(ax)
            axes.append(row_axes)
        axes = np.array(axes)

        # Build title with percentage information
        title = ''
        if codebook_size is not None:
            title += f'CodebookSize {codebook_size} Pattern Analysis: '
        title += f'Atom {code_id}'
        if code_usage_stats and code_id in code_usage_stats:
            stats = code_usage_stats[code_id]
            title += f' ({stats["percentage"]:.2f}%)'
        title += ' Patterns'

        if show_diff:
            title += ' (vs Atom'
            if code_usage_stats and ref_code_id in code_usage_stats:
                ref_stats = code_usage_stats[ref_code_id]
                title += f' {ref_code_id} ({ref_stats["percentage"]:.2f}%)'
            else:
                title += f' {ref_code_id}'
            title += ')'

        fig.suptitle(title, fontsize=14, fontweight='bold')

        # Row 0: Pattern visualization

        for col_idx, (var_type, var_name, level_idx, level_label) in enumerate(available_vars):
            try:
                if var_type == 'surf':
                    if var_name not in pred.surf_vars:
                        if log:
                            print(f"[Warning] Variable {var_name} not found in surf_vars for code {code_id}")
                        continue
                    var_data = pred.surf_vars[var_name]
                    if var_data.dim() >= 3:
                        var_2d = var_data[0, 0]  # (B, T, H, W) -> (H, W)
                    elif var_data.dim() == 2:
                        var_2d = var_data[0]      # (B, H, W) -> (H, W)
                    else:
                        var_2d = var_data

                    if var_2d.dim() == 2:
                        var_2d_np = var_2d.detach().cpu().numpy()
                        # Check for NaN or Inf values
                        if np.any(np.isnan(var_2d_np)) or np.any(np.isinf(var_2d_np)):
                            if log:
                                print(f"[Warning] Variable {level_label} contains NaN or Inf values for code {code_id}")
                        # Use global vmin/vmax for all codes (enables fair comparison)
                        var_key = (var_type, var_name, level_idx, level_label)
                        if var_key in global_ranges:
                            vmin, vmax = global_ranges[var_key]
                        else:
                            # Fallback: use local min/max if global range not available
                            vmin, vmax = float(np.nanmin(var_2d_np)), float(np.nanmax(var_2d_np))
                            if log:
                                print(f"[Warning] No global range for {level_label}, using local range: [{vmin:.2f}, {vmax:.2f}]")

                        # Use pcolormesh for cartopy compatibility
                        if hasattr(pred, 'metadata') and pred.metadata is not None:
                            lat_mesh = lat
                            lon_mesh = lon
                            # Create meshgrid if lat/lon are 1D
                            if lat_mesh.ndim == 1 and lon_mesh.ndim == 1:
                                lon_grid, lat_grid = np.meshgrid(lon_mesh, lat_mesh)
                            else:
                                lon_grid, lat_grid = lon_mesh, lat_mesh
                            # Ensure dimensions match
                            if var_2d_np.shape != lat_grid.shape:
                                if log:
                                    print(f"[Warning] Shape mismatch: var_2d_np={var_2d_np.shape}, lat_grid={lat_grid.shape}, adjusting...")
                                # Try to reshape or use imshow fallback
                                im = axes[0, col_idx].imshow(
                                    var_2d_np,
                                    cmap='viridis',
                                    aspect='auto',
                                    vmin=vmin,
                                    vmax=vmax,
                                    extent=[lon_min, lon_max, lat_min, lat_max],
                                    transform=ccrs.PlateCarree()
                                )
                            else:
                                im = axes[0, col_idx].pcolormesh(
                                    lon_grid, lat_grid, var_2d_np,
                                    cmap='viridis',
                                    vmin=vmin,
                                    vmax=vmax,
                                    transform=ccrs.PlateCarree()
                                )
                        else:
                            # Fallback to imshow if no metadata
                            im = axes[0, col_idx].imshow(
                                var_2d_np,
                                cmap='viridis',
                                aspect='auto',
                                vmin=vmin,
                                vmax=vmax
                            )
                        # Title: only variable name (no statistics)
                        axes[0, col_idx].set_title(f'{level_label}', fontsize=10, fontweight='bold')
                        axes[0, col_idx].axis('off')
                        plt.colorbar(im, ax=axes[0, col_idx], fraction=0.046)
                    else:
                        if log:
                            print(f"[Warning] Variable {level_label} is not 2D (shape: {var_2d.shape}) for code {code_id}")

                elif var_type == 'atmos':
                    if var_name not in pred.atmos_vars:
                        if log:
                            print(f"[Warning] Variable {var_name} not found in atmos_vars for code {code_id}")
                        continue
                    var_data = pred.atmos_vars[var_name]
                    level_to_use = level_idx if level_idx is not None else 0

                    # Handle different tensor shapes: (B, T, L, H, W) or (B, L, H, W) or (B, H, W)
                    # From dataset.py, atmos_vars have shape (B, T, L, H, W) where T=2 (two time steps)
                    if var_data.dim() == 5:
                        # Shape: (B, T, L, H, W) - take first time step (T=0), specified level
                        if level_to_use >= var_data.shape[2]:
                            if log:
                                print(f"[Warning] Level index {level_to_use} out of range for {var_name} (shape: {var_data.shape})")
                            continue
                        var_2d = var_data[0, 0, level_to_use]  # (B, T, L, H, W) -> (H, W)
                    elif var_data.dim() == 4:
                        # Could be (B, T, L, H, W) with T=1, or (B, L, H, W)
                        if var_data.shape[1] == 1:
                            # (B, 1, L, H, W) - take level from dim 2
                            if level_to_use >= var_data.shape[2]:
                                if log:
                                    print(f"[Warning] Level index {level_to_use} out of range for {var_name} (shape: {var_data.shape})")
                                continue
                            var_2d = var_data[0, 0, level_to_use]
                        else:
                            # (B, L, H, W) - take level from dim 1
                            if level_to_use >= var_data.shape[1]:
                                if log:
                                    print(f"[Warning] Level index {level_to_use} out of range for {var_name} (shape: {var_data.shape})")
                                continue
                            var_2d = var_data[0, level_to_use]
                    elif var_data.dim() == 3:
                        # Shape: (B, L, H, W) - take specified level
                        if level_to_use >= var_data.shape[1]:
                            if log:
                                print(f"[Warning] Level index {level_to_use} out of range for {var_name} (shape: {var_data.shape})")
                            continue
                        var_2d = var_data[0, level_to_use]      # (B, L, H, W) -> (H, W)
                    elif var_data.dim() == 2:
                        # Shape: (B, H, W) - no level dimension
                        var_2d = var_data[0]                     # (B, H, W) -> (H, W)
                    else:
                        if log:
                            print(f"[Warning] Unexpected atmos variable shape: {var_data.shape}, dim={var_data.dim()}")
                        continue

                    if var_2d.dim() == 2:
                        var_2d_np = var_2d.detach().cpu().numpy()
                        # Check for NaN or Inf values
                        if np.any(np.isnan(var_2d_np)) or np.any(np.isinf(var_2d_np)):
                            if log:
                                print(f"[Warning] Variable {level_label} contains NaN or Inf values for code {code_id}")
                        # Use global vmin/vmax for all codes (enables fair comparison)
                        var_key = (var_type, var_name, level_idx, level_label)
                        if var_key in global_ranges:
                            vmin, vmax = global_ranges[var_key]
                        else:
                            # Fallback: use local min/max if global range not available
                            vmin, vmax = float(np.nanmin(var_2d_np)), float(np.nanmax(var_2d_np))
                            if log:
                                print(f"[Warning] No global range for {level_label}, using local range: [{vmin:.2f}, {vmax:.2f}]")

                        # Use pcolormesh for cartopy compatibility
                        if hasattr(pred, 'metadata') and pred.metadata is not None:
                            lat_mesh = lat
                            lon_mesh = lon
                            # Create meshgrid if lat/lon are 1D
                            if lat_mesh.ndim == 1 and lon_mesh.ndim == 1:
                                lon_grid, lat_grid = np.meshgrid(lon_mesh, lat_mesh)
                            else:
                                lon_grid, lat_grid = lon_mesh, lat_mesh
                            # Ensure dimensions match
                            if var_2d_np.shape != lat_grid.shape:
                                if log:
                                    print(f"[Warning] Shape mismatch: var_2d_np={var_2d_np.shape}, lat_grid={lat_grid.shape}, adjusting...")
                                # Try to reshape or use imshow fallback
                                im = axes[0, col_idx].imshow(
                                    var_2d_np,
                                    cmap='viridis',
                                    aspect='auto',
                                    vmin=vmin,
                                    vmax=vmax,
                                    extent=[lon_min, lon_max, lat_min, lat_max],
                                    transform=ccrs.PlateCarree()
                                )
                            else:
                                im = axes[0, col_idx].pcolormesh(
                                    lon_grid, lat_grid, var_2d_np,
                                    cmap='viridis',
                                    vmin=vmin,
                                    vmax=vmax,
                                    transform=ccrs.PlateCarree()
                                )
                        else:
                            # Fallback to imshow if no metadata
                            im = axes[0, col_idx].imshow(
                                var_2d_np,
                                cmap='viridis',
                                aspect='auto',
                                vmin=vmin,
                                vmax=vmax
                            )
                        # Title: only variable name (no statistics)
                        axes[0, col_idx].set_title(f'{level_label}', fontsize=10, fontweight='bold')
                        axes[0, col_idx].axis('off')
                        plt.colorbar(im, ax=axes[0, col_idx], fraction=0.046)
                    else:
                        if log:
                            print(f"[Warning] Variable {level_label} is not 2D (shape: {var_2d.shape}) for code {code_id}")
            except Exception as e:
                axes[0, col_idx].text(0.5, 0.5, f'Error\n{level_label}\n{str(e)}',
                                      ha='center', va='center', transform=axes[0, col_idx].transAxes)
                axes[0, col_idx].axis('off')

        # Row 1: Difference map (if not reference code)
        if show_diff:
            for col_idx, (var_type, var_name, level_idx, level_label) in enumerate(available_vars):
                try:
                    if var_type == 'surf':
                        if var_name not in ref_pred.surf_vars or var_name not in pred.surf_vars:
                            continue
                        ref_data = ref_pred.surf_vars[var_name]
                        other_data = pred.surf_vars[var_name]

                        if ref_data.dim() >= 3:
                            ref_2d = ref_data[0, 0]
                        elif ref_data.dim() == 2:
                            ref_2d = ref_data[0]
                        else:
                            ref_2d = ref_data

                        if other_data.dim() >= 3:
                            other_2d = other_data[0, 0]
                        elif other_data.dim() == 2:
                            other_2d = other_data[0]
                        else:
                            other_2d = other_data

                        if ref_2d.dim() == 2 and other_2d.dim() == 2:
                            diff_2d = (other_2d - ref_2d).detach().cpu().numpy()
                            # Use global vmin/vmax for all diff maps (enables fair comparison)
                            var_key = (var_type, var_name, level_idx, level_label)
                            if var_key in global_diff_ranges:
                                diff_vmin, diff_vmax = global_diff_ranges[var_key]
                            else:
                                # Fallback: use local min/max if global range not available
                                abs_max = np.abs(diff_2d).max()
                                diff_vmin, diff_vmax = -abs_max if abs_max > 0 else -1, abs_max if abs_max > 0 else 1

                            # Use pcolormesh for cartopy compatibility
                            if hasattr(pred, 'metadata') and pred.metadata is not None:
                                lat_mesh = lat
                                lon_mesh = lon
                                # Create meshgrid if lat/lon are 1D
                                if lat_mesh.ndim == 1 and lon_mesh.ndim == 1:
                                    lon_grid, lat_grid = np.meshgrid(lon_mesh, lat_mesh)
                                else:
                                    lon_grid, lat_grid = lon_mesh, lat_mesh
                                im = axes[1, col_idx].pcolormesh(
                                    lon_grid, lat_grid, diff_2d,
                                    cmap='RdBu_r',
                                    vmin=diff_vmin,
                                    vmax=diff_vmax,
                                    transform=ccrs.PlateCarree()
                                )
                            else:
                                # Fallback to imshow if no metadata
                                im = axes[1, col_idx].imshow(
                                    diff_2d,
                                    cmap='RdBu_r',
                                    aspect='auto',
                                    vmin=diff_vmin,
                                    vmax=diff_vmax
                                )
                            axes[1, col_idx].set_title(f'{level_label} (Atom {code_id} - Atom {ref_code_id})', fontsize=10, fontweight='bold')
                            axes[1, col_idx].axis('off')
                            plt.colorbar(im, ax=axes[1, col_idx], fraction=0.046)

                    elif var_type == 'atmos':
                        if var_name not in ref_pred.atmos_vars or var_name not in pred.atmos_vars:
                            continue
                        ref_data = ref_pred.atmos_vars[var_name]
                        other_data = pred.atmos_vars[var_name]
                        level_to_use = level_idx if level_idx is not None else 0

                        if ref_data.dim() == 5:
                            ref_2d = ref_data[0, 0, level_to_use]
                        elif ref_data.dim() == 4:
                            if ref_data.shape[1] == 1:
                                ref_2d = ref_data[0, 0, level_to_use]
                            else:
                                ref_2d = ref_data[0, level_to_use]
                        elif ref_data.dim() == 3:
                            ref_2d = ref_data[0, level_to_use]
                        elif ref_data.dim() == 2:
                            ref_2d = ref_data[0]
                        else:
                            continue

                        if other_data.dim() == 5:
                            other_2d = other_data[0, 0, level_to_use]
                        elif other_data.dim() == 4:
                            if other_data.shape[1] == 1:
                                other_2d = other_data[0, 0, level_to_use]
                            else:
                                other_2d = other_data[0, level_to_use]
                        elif other_data.dim() == 3:
                            other_2d = other_data[0, level_to_use]
                        elif other_data.dim() == 2:
                            other_2d = other_data[0]
                        else:
                            continue

                        if ref_2d.dim() == 2 and other_2d.dim() == 2:
                            diff_2d = (other_2d - ref_2d).detach().cpu().numpy()
                            # Use global vmin/vmax for all diff maps (enables fair comparison)
                            var_key = (var_type, var_name, level_idx, level_label)
                            if var_key in global_diff_ranges:
                                diff_vmin, diff_vmax = global_diff_ranges[var_key]
                            else:
                                # Fallback: use local min/max if global range not available
                                abs_max = np.abs(diff_2d).max()
                                diff_vmin, diff_vmax = -abs_max if abs_max > 0 else -1, abs_max if abs_max > 0 else 1

                            # Use pcolormesh for cartopy compatibility
                            if hasattr(pred, 'metadata') and pred.metadata is not None:
                                lat_mesh = lat
                                lon_mesh = lon
                                # Create meshgrid if lat/lon are 1D
                                if lat_mesh.ndim == 1 and lon_mesh.ndim == 1:
                                    lon_grid, lat_grid = np.meshgrid(lon_mesh, lat_mesh)
                                else:
                                    lon_grid, lat_grid = lon_mesh, lat_mesh
                                im = axes[1, col_idx].pcolormesh(
                                    lon_grid, lat_grid, diff_2d,
                                    cmap='RdBu_r',
                                    vmin=diff_vmin,
                                    vmax=diff_vmax,
                                    transform=ccrs.PlateCarree()
                                )
                            else:
                                # Fallback to imshow if no metadata
                                im = axes[1, col_idx].imshow(
                                    diff_2d,
                                    cmap='RdBu_r',
                                    aspect='auto',
                                    vmin=diff_vmin,
                                    vmax=diff_vmax
                                )
                            axes[1, col_idx].set_title(f'{level_label} (Atom {code_id} - Atom {ref_code_id})', fontsize=10, fontweight='bold')
                            axes[1, col_idx].axis('off')
                            plt.colorbar(im, ax=axes[1, col_idx], fraction=0.046)
                except Exception as e:
                    if n_rows > 1:
                        axes[1, col_idx].text(0.5, 0.5, f'Error\n{level_label}\n{str(e)}',
                                              ha='center', va='center', transform=axes[1, col_idx].transAxes)
                        axes[1, col_idx].axis('off')

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"code{code_id}_patterns.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Analyze and visualize top-10 code physical patterns")
    parser.add_argument('--checkpoint_path', type=str, default="/scratch2/deb/S2-4096-Unfrozen-1mon/S2-Noalign-4096K-UnfrozenD-1mon_30.pth")
    parser.add_argument('--codebook_path', type=str, default=None)
    parser.add_argument('--root_dir', type=str, default="/scratch1/13level_local")
    parser.add_argument('--leadtime', type=int, default=6)
    parser.add_argument('--rollout_step', type=int, default=1)
    parser.add_argument('--codebook_size', type=int, default=4096)
    parser.add_argument('--use_aurora_13b', default=False)
    parser.add_argument('--output_dir', type=str, default="/scratch2/deb/CG-atoms")
    parser.add_argument('--max_batches', type=int, default=64, help='Maximum batches to analyze')
    parser.add_argument('--max_samples_per_code', type=int, default=1, help='Maximum samples per code for visualization (default: 1)')

    args = parser.parse_args()

    if not VQ_AVAILABLE:
        print("Error: Aurora VQ model is not available. Please install dependencies.")
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize model
    print("\n--- Initializing Model ---")
    if args.use_aurora_13b:
        if AuroraWithVQ is None:
            print("Error: AuroraWithVQ (13B) is not available.")
            sys.exit(1)
        model = AuroraWithVQ(
            codebook_size=args.codebook_size,
            vq_sigma=0.25,
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,
            vq_dconv_atoms=args.codebook_size,
        ).to('cpu')
        checkpoint_name = "aurora-0.25-pretrained.ckpt"
    else:
        if AuroraSmallWithVQ is None:
            print("Error: AuroraSmallWithVQ is not available.")
            sys.exit(1)
        model = AuroraSmallWithVQ(
            codebook_size=args.codebook_size,
            vq_sigma=0.25,
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,
            vq_dconv_atoms=args.codebook_size,
        ).to('cpu')
        checkpoint_name = "aurora-0.25-small-pretrained.ckpt"

    print(f"Loading official pretrained weights: {checkpoint_name}")
    model.load_checkpoint("microsoft/aurora", checkpoint_name)

    # Load Stage 1 codebook (optional - if not provided, will use codebook from Stage 2 checkpoint)
    stage1_codebook = None
    if args.codebook_path:
        load_codebook(model, args.codebook_path, args.codebook_size, log=True)
        # Protect Stage 1 codebook from being overwritten by Stage 2 checkpoint
        if hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, 'D'):
            stage1_codebook = model.vq_dconv.D.weight.clone().detach()
            print("[Analysis] Saved Stage 1 codebook (VQDConv D layer) before loading Stage 2 checkpoint")
    else:
        print("[Analysis] No codebook_path provided. Will use codebook from Stage 2 checkpoint.")

    # Load Stage 2 checkpoint
    print(f"\n--- Loading Stage 2 Checkpoint ---")
    print(f"Checkpoint path: {args.checkpoint_path}")
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    print("Checkpoint loaded successfully.")

    # Restore Stage 1 codebook if it was provided (to ensure we use the specified Stage 1 codebook)
    # If codebook_path was not provided, we use the codebook from Stage 2 checkpoint (which should be the Stage 1 codebook since it's frozen)
    if stage1_codebook is not None and hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, 'D'):
        with torch.no_grad():
            model.vq_dconv.D.weight.copy_(stage1_codebook)
        print("[Analysis] Restored Stage 1 codebook (VQDConv D layer) after loading Stage 2 checkpoint")
        print("[Analysis] Using the specified Stage 1 codebook from codebook_path")
    else:
        print("[Analysis] Using codebook from Stage 2 checkpoint (should be the Stage 1 codebook since it was frozen during training)")

    model = model.to(device)
    model.eval()

    # build test loader
    test_dataset = Raw_ERA5(split='test', root=args.root_dir, leadtime=args.leadtime, step=args.rollout_step)
    test_loader = DataLoader(
            test_dataset,
            batch_size=16,
            shuffle=False,
            pin_memory=True,
            num_workers=8,
            persistent_workers=True,
            prefetch_factor=4
    )

    # Collect code usage statistics
    counts, _ = collect_code_usage_stats(
        model, test_loader, device, args.leadtime,
        max_batches=args.max_batches, max_samples_per_code=args.max_samples_per_code, log=True
    )

    # Find top-10 codes
    codebook_size = counts.numel()
    k = min(10, codebook_size)
    top_vals, top_idx = torch.topk(counts, k=k)
    top_code_ids = top_idx.tolist()

    print(f"\n--- Top-10 Code Usage Summary ---")
    total_usage = float(counts.sum().item())
    used_codes = int((counts > 0).sum().item())
    usage_ratio = used_codes / max(1, codebook_size)
    print(f"Used codes: {used_codes}/{codebook_size} ({usage_ratio*100:.2f}%)")
    print(f"Total usage: {total_usage:.0f}")

    # Apply weight normalization to get accurate codebook vectors
    with torch.no_grad():
        if hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, '_apply_weight_normalization'):
            model.vq_dconv._apply_weight_normalization()

    # Collect code usage stats for visualization
    code_usage_stats = {}  # {code_id: {'count': count, 'percentage': pct, 'vec_mean': mean, 'vec_std': std, 'vec_norm': norm}}

    print(f"Top-{k} codes (id:count:vector_stats):")
    # First pass: collect all data and find max width for alignment
    code_data = []
    max_prefix_width = 0
    for code_id, count in zip(top_code_ids, top_vals.tolist()):
        # Calculate codebook vector statistics for this code
        vec_mean = None
        vec_std = None
        vec_norm = None
        if hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, 'D'):
            codebook_vec = model.vq_dconv.D.weight[:, code_id, 0, 0]
            vec_mean = codebook_vec.mean().item()
            vec_std = codebook_vec.std().item()
            vec_norm = codebook_vec.norm().item()
        pct = count/total_usage*100
        code_usage_stats[code_id] = {
            'count': count,
            'percentage': pct,
            'vec_mean': vec_mean,
            'vec_std': vec_std,
            'vec_norm': vec_norm
        }
        prefix = f"  Code {code_id}: {count} ({pct:.2f}%)"
        max_prefix_width = max(max_prefix_width, len(prefix))
        code_data.append((code_id, prefix, vec_mean, vec_std, vec_norm))

    # Second pass: print with aligned separator
    for code_id, prefix, vec_mean, vec_std, vec_norm in code_data:
        if vec_mean is not None:
            vector_stats_str = f"vec(mean={vec_mean:.4f}, std={vec_std:.4f}, norm={vec_norm:.4f})"
            # Add spaces before | to align
            padding = max_prefix_width - len(prefix)
            print(f"{prefix}{' ' * padding} | {vector_stats_str}")
        else:
            print(prefix)

    # Visualize top-10 code patterns
    vars_dict = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    # Get atmos_levels from first batch
    atmos_levels = []
    if len(test_dataset) > 0:
        sample = test_dataset[0]
        if 'atmos_levels' in sample[0]:
            # sample[0]['atmos_levels'] is already a 1D tensor, don't use [0] index
            atmos_levels = tuple(int(level) for level in sample[0]['atmos_levels'])

    if args.output_dir is None:
        checkpoint_basename = os.path.splitext(os.path.basename(args.checkpoint_path))[0]
        output_dir = os.path.join(args.root_dir, "code_patterns", checkpoint_basename)
    else:
        output_dir = args.output_dir


    # Force each code to be used exclusively (shows pure code contribution)
    single_code_patterns = collect_single_code_patterns(
        model, test_loader, device, args.leadtime, top_code_ids, max_batches=1, log=True
    )

    visualize_code_patterns(
        single_code_patterns, top_code_ids, vars_dict, atmos_levels,
        output_dir, log=True, code_usage_stats=code_usage_stats,
        codebook_size=codebook_size
    )
    print(f"Top-{k} code patterns visualized successfully.")

if __name__ == "__main__":
    main()

