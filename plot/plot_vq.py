import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta
import argparse
import os
import sys
import torch.nn as nn
import torch.nn.functional as F
from dataset import Raw_ERA5, Global_ERA5, Global_ERA5_month
sys.path.append('./aurora')
# Add BackboneOut aurora path to find aurora_vq module
backboneout_aurora_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'BackboneOut', 'aurora')
if os.path.exists(backboneout_aurora_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'BackboneOut'))
# Note: PEFT imports not needed as LoRA is already merged in Stage 2 checkpoint

# Conditional import to avoid basicsr dependency issues
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    VQ_AVAILABLE = False

# SoftVQ quantizer
from SoftVQ.continuous_tokenizer.modelling.quantizers.softvq import SoftVectorQuantizer, compute_entropy_loss
from aurora.batch import Batch, Metadata
from aurora import rollout

# Import SoftVQAdapter classes from BackboneOut_trainer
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
                 tau: float = 0.1,
                 entropy_loss_ratio: float = 0.01,
                 num_codebooks: int = 1,
                 l2_norm: bool = True,
                 show_usage: bool = False,
                 chunk_size_tokens: int = 1024) -> None:
        super().__init__()
        self.chunk_size_tokens = int(max(1024, chunk_size_tokens))
        self.softvq = SoftVectorQuantizer(
            n_e=n_e,
            e_dim=e_dim,
            entropy_loss_ratio=entropy_loss_ratio,
            tau=tau,
            num_codebooks=num_codebooks,
            l2_norm=l2_norm,
            show_usage=show_usage,
        )
        # Expose analyzer-friendly attribute
        self.embedding = _SoftVQEmbeddingView(self.softvq)

    def forward(self, latent_feat_norm: torch.Tensor):
        # Manual chunked SoftVQ to reduce peak memory footprint
        device = latent_feat_norm.device
        dtype_enabled = False  # force FP32 path; disable bf16 autocast on CUDA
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

        # Use input directly (already normalized upstream by backbone LayerNorm)
        z = latent_feat_norm

        # Flatten tokens: [B*L, D]
        z_flat = z.reshape(B * L, D)
        n_codes = emb.shape[0]

        # Outputs to accumulate
        z_q_flat = torch.empty((B * L, D), device=device, dtype=z.dtype)
        avg_prob_sum = 0.0
        max_prob_sum = 0.0
        count_chunks = 0
        entropy_loss_total = 0.0
        # For indices we only need argmax per token
        indices_list = []

        for start in range(0, B * L, self.chunk_size_tokens):
            end = min(start + self.chunk_size_tokens, B * L)
            z_chunk = z_flat[start:end]  # [N, D]
            # logits: [N, n_e]
            logits = z_chunk @ emb.t()
            # probs with tau
            probs = F.softmax(logits / tau, dim=-1)
            # quantized: [N, D]
            z_q_chunk = probs @ emb
            z_q_flat[start:end] = z_q_chunk.to(z_q_flat.dtype)

            # stats
            avg_prob_sum += float(probs.mean().detach().cpu())
            max_prob_sum += float(probs.max(dim=-1).values.mean().detach().cpu())
            count_chunks += 1
            # indices
            indices_list.append(probs.argmax(dim=-1).to(torch.int32))
            # entropy loss (per chunk)
            entropy_chunk = compute_entropy_loss(logits.reshape(-1, n_codes))
            entropy_loss_total += float(entropy_chunk.detach().cpu())

        # Aggregate stats
        avg_probs = torch.tensor(avg_prob_sum / max(1, count_chunks), device=device)
        max_probs = torch.tensor(max_prob_sum / max(1, count_chunks), device=device)
        entropy_loss = torch.tensor(entropy_loss_total / max(1, count_chunks), device=device) * entropy_ratio

        # Indices tensor shape: [B, 1, L]
        indices = torch.cat(indices_list, dim=0).reshape(B, 1, L)

        # Cosine similarity between z and z_q (approx)
        with torch.no_grad():
            zq_z_cos = F.cosine_similarity(z_flat, z_q_flat.to(z_flat.dtype), dim=-1).mean()

        # Reshape back to [B, L, D]
        z_q = z_q_flat.reshape(B, L, D).to(z.dtype)

        vq_stats = {
            'indices': indices,
            'avg_probs': avg_probs,
            'max_probs': max_probs,
            'zq_z_cos': zq_z_cos,
            'codebook_usage': torch.tensor(0.0, device=device),
        }
        vq_loss = entropy_loss
        return z_q, vq_loss, vq_stats

def kelvin_to_celsius(temp_k):
    return temp_k - 273.15

def geopotential_to_height(z):
    return z / 9.80665

def get_batch(dataset, date, leadtime):
    start_time = dataset.start_time
    input_time = datetime.strptime(date, "%Y%m%d%H")
    target_time = input_time + timedelta(hours=leadtime)

    # index
    hours_diff = int((input_time - start_time).total_seconds() / 3600)
    dataset_index = hours_diff
    input_data, labels = dataset[dataset_index]

    for var_type in ['surf_vars', 'atmos_vars']:
        for var_name in input_data[var_type]:
            if var_type == 'surf_vars':
                input_data[var_type][var_name] = input_data[var_type][var_name].unsqueeze(0)
            else:  # atmos_vars
                input_data[var_type][var_name] = input_data[var_type][var_name].unsqueeze(0)

    return input_data, labels

def find_codebook_tensor(checkpoint, codebook_size):
    """Helper: recursively find codebook tensor in a checkpoint dict."""
    if not isinstance(checkpoint, dict):
        return None

    # (1) direct/common keys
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

    # unwrap common wrappers
    wrapped = None
    for wrap_key in ['model_state_dict', 'state_dict']:
        if wrap_key in checkpoint and isinstance(checkpoint[wrap_key], dict):
            wrapped = checkpoint[wrap_key]
            break
    search_space = wrapped if wrapped is not None else checkpoint

    # (2) recursive scan by name hints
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

    # (3) shape-based selection
    def pick_best_by_shape(cands):
        best = None
        best_score = -1
        for _, ten in cands:
            if not isinstance(ten, torch.Tensor):
                continue
            shape = tuple(ten.shape)
            score = 0
            # Rank by how well the shape matches expected patterns
            if len(shape) == 2:
                if shape[0] == codebook_size:
                    score = 3  # [n_e, e_dim]
                elif shape[1] == codebook_size:
                    score = 2  # [e_dim, n_e] (needs transpose)
            elif len(shape) == 3:
                # [num_codebooks, n_e, e_dim]
                if shape[0] in (1,):
                    if shape[1] == codebook_size:
                        score = 4  # ideal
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

    # final fallback: consider all tensors
    all_tensors = list(iter_tensors(search_space))
    if all_tensors:
        best = pick_best_by_shape(all_tensors)
        if best is not None:
            return best

    return None

def load_codebook(model, codebook_path, codebook_size, log_flag=True):
    """Load first stage codebook into SoftVQAdapter."""
    if not codebook_path:
        if log_flag: print("No external codebook provided. Using random initialization for VQ codebook.")
        return

    try:
        if log_flag: print(f"Loading first stage codebook from: {codebook_path}")

        # Check if file exists
        if not os.path.exists(codebook_path):
            raise FileNotFoundError(f"Codebook file not found: {codebook_path}")

        checkpoint = torch.load(codebook_path, weights_only=False, map_location='cpu')

        # Find codebook tensor in checkpoint
        codebook_key = 'aurora_vq.embedding.weight'
        codebook_tensor = None

        if 'model_state_dict' in checkpoint:
            model_state = checkpoint['model_state_dict']
            if codebook_key in model_state:
                codebook_tensor = model_state[codebook_key]
                if log_flag: print(f"Found codebook at: {codebook_key}")
            else:
                if codebook_key in checkpoint:
                    codebook_tensor = checkpoint[codebook_key]
                    if log_flag: print(f"Found codebook at root level: {codebook_key}")
                else:
                    codebook_tensor = find_codebook_tensor(checkpoint, codebook_size)
        else:
            codebook_tensor = find_codebook_tensor(checkpoint, codebook_size)

        # Inject codebook into SoftVQAdapter
        if codebook_tensor is not None and hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'softvq'):
            # Handle shape conversion
            emb_2d = codebook_tensor
            shape = tuple(emb_2d.shape)

            if len(shape) == 3 and shape[0] == 1:
                emb_2d = emb_2d.reshape(shape[1], shape[2])
            elif len(shape) == 2:
                if shape[1] == codebook_size and shape[0] != codebook_size:
                    emb_2d = emb_2d.t().contiguous()

            if emb_2d.shape[0] != codebook_size:
                raise ValueError(
                    f"Codebook size mismatch: expected {codebook_size}, got {emb_2d.shape[0]}"
                )

            # SoftVQ embedding shape may be [1, n_e, e_dim]
            softvq_emb = model.aurora_vq.softvq.embedding
            if softvq_emb.dim() == 3 and softvq_emb.size(0) == 1:
                emb_for_softvq = emb_2d.reshape(1, *emb_2d.shape)
            elif softvq_emb.dim() == 2:
                emb_for_softvq = emb_2d
            else:
                raise ValueError(
                    f"Unsupported SoftVQ embedding shape: {tuple(softvq_emb.shape)}"
                )

            with torch.no_grad():
                softvq_emb.copy_(emb_for_softvq)

            # Also load into VQDConv dictionary D if available
            if hasattr(model, 'vq_dconv') and model.vq_dconv is not None:
                model.vq_dconv.load_codebook_weights(emb_2d)

            if log_flag:
                final_emb = model.aurora_vq.softvq.embedding
                print(f"Successfully loaded first stage codebook.")
                print(f"  Raw shape: {tuple(codebook_tensor.shape)}")
                print(f"  Loaded shape: {tuple(final_emb.shape)}")
                print(f"  Codebook statistics: mean={final_emb.mean():.4f}, std={final_emb.std():.4f}, min={final_emb.min():.4f}, max={final_emb.max():.4f}")
                print(f"  Codebook size: {final_emb.shape[0] if final_emb.dim() >= 2 else 'N/A'} (expected: {codebook_size})")

                # Verify codebook size matches
                if final_emb.dim() == 3:
                    actual_size = final_emb.shape[1]  # [1, n_e, e_dim]
                elif final_emb.dim() == 2:
                    actual_size = final_emb.shape[0]  # [n_e, e_dim]
                else:
                    actual_size = None

                if actual_size is not None and actual_size != codebook_size:
                    print(f"  [Warning] Codebook size mismatch! Expected {codebook_size}, got {actual_size}")
                else:
                    print(f"  [OK] Codebook size matches expected value")
        else:
            if log_flag:
                print("[Warning] Could not find codebook tensor in checkpoint")
                print("  Searched for keys containing: 'aurora_vq.embedding.weight', 'embedding', 'codebook'")
                print("  Checkpoint structure:")
                if isinstance(checkpoint, dict):
                    print(f"    Top-level keys: {list(checkpoint.keys())[:10]}")
                    if 'model_state_dict' in checkpoint:
                        print(f"    model_state_dict keys (first 10): {list(checkpoint['model_state_dict'].keys())[:10]}")

    except Exception as e:
        if log_flag: print(f"Failed to load first stage codebook: {e}")
        raise

def init_model_vq(checkpoint_path, codebook_path=None,
                  codebook_size=512,
                  device='cpu', log_flag=True):
    """Initialize AuroraSmallWithVQ model for inference, following BackboneOut_trainer._init_model_for_testing logic.

    Note: LoRA weights are already merged into the Stage 2 checkpoint during training,
    so no separate LoRA checkpoint loading is needed.
    lambda_rd_init is not needed as it will be overwritten by checkpoint values.
    """
    if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
        raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")

    # Default SoftVQ parameters (matching BackboneOut_trainer defaults)
    vq_sigma = 0.25
    softvq_tau = 0.1
    softvq_entropy_ratio = 0.01
    # lambda_rd_init is only used for initial model creation, will be overwritten by checkpoint
    lambda_rd_init = 0.8

    # 1) Load base model on CPU first
    if log_flag: print("Initializing AuroraSmallWithVQ model...")
    model = AuroraSmallWithVQ(
        codebook_size=codebook_size,
        vq_sigma=vq_sigma,
        use_lora=False,
        autocast=False,
        use_vq_dconv=True,  # Enable VQDConv for raw_alpha training
        vq_dconv_atoms=codebook_size,  # Match first stage codebook_size
        lambda_rd=lambda_rd_init,  # Initial value, will be overwritten by checkpoint
    ).to(device)

    # Replace internal VQ by SoftVQAdapter
    e_dim = model.encoder.embed_dim
    model.aurora_vq = SoftVQAdapter(
        n_e=codebook_size,
        e_dim=e_dim,
        tau=softvq_tau,
        entropy_loss_ratio=softvq_entropy_ratio,
        num_codebooks=1,
        l2_norm=True,
        show_usage=True,
    )

    # 2) Load official pretrained weights to Encoder, Backbone, and Decoder
    if log_flag: print("Loading official AuroraSmall pretrained weights...")
    model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

    # 3) Load codebook if provided
    if codebook_path:
        load_codebook(model, codebook_path, codebook_size, log_flag)

    # Note: LoRA is already merged into Stage 2 checkpoint during training,
    # so no separate LoRA checkpoint loading is needed here.

    # 4) Load final checkpoint weights (Stage 2 trained weights, includes merged LoRA)
    if checkpoint_path:
        if log_flag: print(f"Loading final trained checkpoint: {checkpoint_path}")

        # Protect first stage codebook (if already loaded) from being overwritten
        stage1_codebook = None
        if codebook_path and hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'softvq'):
            stage1_codebook = model.aurora_vq.softvq.embedding.clone().detach()
            if log_flag: print("Saved first stage codebook before loading checkpoint")

        # Load checkpoint with error handling
        try:
            checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
        except Exception as e:
            if log_flag: print(f"[Error] Failed to load checkpoint: {e}")
            raise

        # Extract model_state_dict if it's a full checkpoint
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            checkpoint_state_dict = checkpoint['model_state_dict']
            if log_flag: print("[Info] Extracted model_state_dict from full checkpoint")
        else:
            checkpoint_state_dict = checkpoint
            if log_flag: print("[Info] Checkpoint is already a state_dict")

        # Debug: Print some checkpoint keys to understand the structure
        if log_flag:
            checkpoint_keys = list(checkpoint_state_dict.keys())
            print(f"[Debug] Checkpoint contains {len(checkpoint_keys)} keys")
            print(f"[Debug] Checkpoint keys examples (first 10):")
            for i, key in enumerate(checkpoint_keys[:10]):
                print(f"  {i}: {key}")
            if len(checkpoint_keys) > 10:
                print(f"[Debug] ... and {len(checkpoint_keys) - 10} more keys")

        # Debug: Print some model keys to understand the expected structure
        if log_flag:
            model_keys = list(model.state_dict().keys())
            print(f"[Debug] Model expects {len(model_keys)} keys")
            print(f"[Debug] Model keys examples (first 10):")
            for i, key in enumerate(model_keys[:10]):
                print(f"  {i}: {key}")
            if len(model_keys) > 10:
                print(f"[Debug] ... and {len(model_keys) - 10} more keys")

        # Load state dict and capture missing/unexpected keys
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint_state_dict, strict=False)

        # Report loading results
        if log_flag:
            print(f"\n[Checkpoint Loading Info]")
            print(f"Missing keys (model has but checkpoint doesn't): {len(missing_keys)}")
            if missing_keys:
                print(f"  Total missing: {len(missing_keys)}")
                print(f"  Examples (first 10):")
                for i, key in enumerate(missing_keys[:10]):
                    print(f"    {i+1}: {key}")
                if len(missing_keys) > 10:
                    print(f"  ... and {len(missing_keys) - 10} more missing keys")

                # Group missing keys by module type for better analysis
                missing_by_module = {}
                for key in missing_keys:
                    module = key.split('.')[0] if '.' in key else key
                    if module not in missing_by_module:
                        missing_by_module[module] = []
                    missing_by_module[module].append(key)

                print(f"\n  Missing keys grouped by module:")
                for module, keys in sorted(missing_by_module.items()):
                    print(f"    {module}: {len(keys)} keys")
                    if len(keys) <= 5:
                        for k in keys:
                            print(f"      - {k}")
                    else:
                        for k in keys[:3]:
                            print(f"      - {k}")
                        print(f"      ... and {len(keys) - 3} more")

            print(f"\nUnexpected keys (checkpoint has but model doesn't): {len(unexpected_keys)}")
            if unexpected_keys:
                print(f"  Total unexpected: {len(unexpected_keys)}")
                print(f"  Examples (first 10):")
                for i, key in enumerate(unexpected_keys[:10]):
                    print(f"    {i+1}: {key}")
                if len(unexpected_keys) > 10:
                    print(f"  ... and {len(unexpected_keys) - 10} more unexpected keys")

                # Group unexpected keys by module type
                unexpected_by_module = {}
                for key in unexpected_keys:
                    module = key.split('.')[0] if '.' in key else key
                    if module not in unexpected_by_module:
                        unexpected_by_module[module] = []
                    unexpected_by_module[module].append(key)

                print(f"\n  Unexpected keys grouped by module:")
                for module, keys in sorted(unexpected_by_module.items()):
                    print(f"    {module}: {len(keys)} keys")
                    if len(keys) <= 5:
                        for k in keys:
                            print(f"      - {k}")
                    else:
                        for k in keys[:3]:
                            print(f"      - {k}")
                        print(f"      ... and {len(keys) - 3} more")

            # Calculate loading statistics
            total_model_params = len(model.state_dict())
            loaded_params = total_model_params - len(missing_keys)
            loading_rate = (loaded_params / total_model_params * 100) if total_model_params > 0 else 0
            print(f"\n[Loading Statistics]")
            print(f"  Total model parameters: {total_model_params}")
            print(f"  Successfully loaded: {loaded_params} ({loading_rate:.2f}%)")
            print(f"  Missing: {len(missing_keys)} ({100-loading_rate:.2f}%)")
            print(f"  Unexpected: {len(unexpected_keys)}")

        # Restore first stage codebook to ensure correct codebook is used for inference
        if stage1_codebook is not None:
            with torch.no_grad():
                model.aurora_vq.softvq.embedding.copy_(stage1_codebook)
            if log_flag: print("\n[Info] Restored first stage codebook after loading checkpoint")

    model.eval()

    # Final validation checks
    if log_flag:
        print("\n[Model Validation]")

        # Check lambda_rd parameter
        if hasattr(model, 'lambda_rd'):
            lambda_rd_tensor = model.lambda_rd
            if isinstance(lambda_rd_tensor, torch.Tensor):
                lambda_rd_value = torch.sigmoid(lambda_rd_tensor.detach().reshape(())).item()
                is_parameter = any('lambda_rd' in name for name, _ in model.named_parameters())
                print(f"  lambda_rd: {lambda_rd_value:.4f} (sigmoid value)")
                if is_parameter:
                    print(f"    [OK] lambda_rd is a trainable parameter")
                else:
                    print(f"    [Warning] lambda_rd not found in named_parameters")
            else:
                print(f"  [Warning] lambda_rd is not a Tensor: {type(lambda_rd_tensor)}")
        else:
            print(f"  [Warning] Model does not have lambda_rd attribute")

        # Check VQDConv
        if hasattr(model, 'vq_dconv') and model.vq_dconv is not None:
            print(f"  [OK] VQDConv module found")
        else:
            print(f"  [Warning] VQDConv module not found or is None")

        # Check SoftVQ
        if hasattr(model, 'aurora_vq') and hasattr(model.aurora_vq, 'softvq'):
            softvq_emb = model.aurora_vq.softvq.embedding
            print(f"  [OK] SoftVQ module found")
            print(f"    Embedding shape: {tuple(softvq_emb.shape)}")
        else:
            print(f"  [Warning] SoftVQ module not found or incomplete")

        # Check device
        try:
            model_device = next(model.parameters()).device
            print(f"  Model device: {model_device}")
            if device.type == 'cuda' and model_device.type == 'cpu':
                print(f"    [Warning] Model is on CPU but device requested is CUDA")
            elif device.type == 'cpu' and model_device.type == 'cuda':
                print(f"    [Info] Model is on CUDA but device requested is CPU")
            else:
                print(f"    [OK] Model device matches requested device")
        except Exception as e:
            print(f"  [Error] Could not determine model device: {e}")

        # Check model mode
        if model.training:
            print(f"  [Warning] Model is in training mode, should be in eval mode")
        else:
            print(f"  [OK] Model is in eval mode")

    return model

# Copy plot_results function from plot_era5.py (unchanged)
def plot_results(prediction, ground_truth, input_data, forecast_time, output_dir, step=0, variable=None):

    surf_vars_config = {
        '2t': {
            'title': 'Temperature at 2m (°C)',
            'cmap': 'RdBu_r',
            'vmin': 0, 'vmax': 40,
            'convert_func': kelvin_to_celsius
        },
        '10u': {
            'title': 'U-wind at 10m (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -15, 'vmax': 15,
            'convert_func': None
        },
        '10v': {
            'title': 'V-wind at 10m (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -15, 'vmax': 15,
            'convert_func': None
        },
        'msl': {
            'title': 'Mean Sea Level Pressure (hPa)',
            'cmap': 'viridis',
            'vmin': 950, 'vmax': 1050,
            'convert_func': lambda x: x / 100
        }
    }

    atmos_vars_config = {
        't': {
            'title': 'Temperature (°C)',
            'cmap': 'RdBu_r',
            'vmin': -60, 'vmax': 40,
            'convert_func': kelvin_to_celsius
        },
        'u': {
            'title': 'U-wind (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -50, 'vmax': 50,
            'convert_func': None
        },
        'v': {
            'title': 'V-wind (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -50, 'vmax': 50,
            'convert_func': None
        },
        'q': {
            'title': 'Specific Humidity (kg/kg)',
            'cmap': 'viridis',
            'vmin': 0, 'vmax': 0.02,
            'convert_func': None
        },
        'z': {
            'title': 'Geopotential Height (m)',
            'cmap': 'viridis',
            'vmin': 0, 'vmax': 20000,
            'convert_func': geopotential_to_height
        },
        'z500': {
            'scale': 9.8,
            'vmin': -200,         # m
            'vmax': 200,         # m
            'title': 'Z500 (gpm)',
            'cmap': 'viridis',
            'convert_func': geopotential_to_height
        },
        't850': {
            'vmin': 0,           # 0°C
            'vmax': 40,           # 40°C
            'title': 'T850 (°C)',
            'cmap': 'RdYlBu_r',
            'convert_func': kelvin_to_celsius
        }
    }

    lat = input_data['lat']
    lon = input_data['lon']

    # Determine which variables to plot
    if variable is None:
        # Plot all variables
        surf_vars_to_plot = ['2t', '10u', '10v', 'msl']
        atmos_vars_to_plot = ['t', 'u', 'v', 'q', 'z']
    else:
        # Parse variable name for pressure level (e.g., t_850, z_500)
        var_name = variable
        pressure_level = None

        if '_' in variable:
            parts = variable.split('_')
            if len(parts) == 2:
                var_name = parts[0]
                try:
                    pressure_level = int(parts[1])
                except ValueError:
                    print(f"Warning: Invalid pressure level in variable '{variable}'")
                    return

        # Plot only the specified variable
        if var_name in ['2t', '10u', '10v', 'msl']:
            surf_vars_to_plot = [var_name]
            atmos_vars_to_plot = []
        elif var_name in ['t', 'u', 'v', 'q', 'z']:
            surf_vars_to_plot = []
            # Special handling for t_850 and z_500
            if variable == 't_850':
                atmos_vars_to_plot = ['t850']  # Use special t850 config
            elif variable == 'z_500':
                atmos_vars_to_plot = ['z500']  # Use special z500 config
            else:
                atmos_vars_to_plot = [var_name]
                # Store pressure level for later use
                if pressure_level is not None:
                    atmos_vars_to_plot.append(f"pressure_level_{pressure_level}")
        else:
            print(f"Warning: Variable '{var_name}' not found in available variables")
            return

    # Plot surface variables
    for var_name in surf_vars_to_plot:
        if var_name in prediction.surf_vars:
            import matplotlib.gridspec as gridspec
            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            # Use thinner, modern colorbars below the plots
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])  # below left/mid
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])  # below right
            for i, ax in enumerate([ax1, ax2, ax3]):
                ax.set_xlim([lon.min(), lon.max()])
                ax.set_ylim([lat.min(), lat.max()])
                gl = ax.gridlines(draw_labels=True)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_data = prediction.surf_vars[var_name][0].cpu().numpy()
            gt_data = ground_truth['surf_vars'][var_name][0].cpu().numpy()

            # Handle time dimension - select the specific step
            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:  # batch dimension
                    pred_data = pred_data[0]
                else:  # time dimension
                    print(step)
                    print(pred_data.shape)
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:  # batch dimension
                    gt_data = gt_data[0]
                else:  # time dimension
                    gt_data = gt_data[step] if step < gt_data.shape[0] else gt_data[-1]

            print("pred_data shape before patch:", pred_data.shape)
            print("gt_data shape before patch:", gt_data.shape)

            config = surf_vars_config[var_name]

            if config['convert_func']:
                pred_data = config['convert_func'](pred_data)
                gt_data = config['convert_func'](gt_data)

            diff_data = pred_data - gt_data

            # prediction
            im1 = ax1.pcolormesh(lon, lat, pred_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax1.add_feature(cfeature.COASTLINE)
            ax1.add_feature(cfeature.BORDERS)
            ax1.gridlines(draw_labels=True)
            ax1.set_title('Prediction')

            # ground truth
            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title('Ground Truth')

            # difference
            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=30)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title('Difference |Pred - GT|')

            # colorbar for pred/gt
            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            # colorbar for diff
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            # Make colorbars less visually dominant
            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            # title
            plt.suptitle(f"{config['title']} - {forecast_time}", fontsize=18, fontweight='bold')

            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            filename = f"{output_dir}/{var_name}_{forecast_time}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            from PIL import Image
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")

    # Plot atmospheric variables
    for var_name in atmos_vars_to_plot:
        # Determine the actual variable name to check in prediction.atmos_vars
        if var_name == 't850':
            actual_var_name = 't'
        elif var_name == 'z500':
            actual_var_name = 'z'
        else:
            actual_var_name = var_name

        if actual_var_name in prediction.atmos_vars:
            # Determine pressure level for special cases
            level_idx = 0
            if var_name == 't850':
                # Use pressure level 850 for t850
                target_pressure = 850
                actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    # Convert to list if it's a tensor
                    if isinstance(actual_levels, torch.Tensor):
                        if actual_levels.ndim == 0:
                            actual_levels = [int(actual_levels.item())]
                        elif actual_levels.ndim == 1:
                            actual_levels = [int(x.item()) for x in actual_levels]
                        elif actual_levels.ndim > 1:
                            actual_levels = [int(x.item()) for x in actual_levels[0]]
                    elif isinstance(actual_levels, (list, tuple)):
                        if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                            actual_levels = [int(x) for x in actual_levels[0]]
                        else:
                            actual_levels = [int(x) for x in actual_levels]

                    # Find the closest level index based on actual pressure levels
                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    # Ensure level_idx is within bounds
                    max_levels = prediction.atmos_vars['t'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    # Fallback to default middle level
                    atmos_levels = prediction.atmos_vars['t'].shape[1]
                    level_idx = atmos_levels // 2
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            elif var_name == 'z500':
                # Use pressure level 500 for z500
                target_pressure = 500
                actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    # Convert to list if it's a tensor
                    if isinstance(actual_levels, torch.Tensor):
                        if actual_levels.ndim == 0:
                            actual_levels = [int(actual_levels.item())]
                        elif actual_levels.ndim == 1:
                            actual_levels = [int(x.item()) for x in actual_levels]
                        elif actual_levels.ndim > 1:
                            actual_levels = [int(x.item()) for x in actual_levels[0]]
                    elif isinstance(actual_levels, (list, tuple)):
                        if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                            actual_levels = [int(x) for x in actual_levels[0]]
                        else:
                            actual_levels = [int(x) for x in actual_levels]

                    # Find the closest level index based on actual pressure levels
                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    # Ensure level_idx is within bounds
                    max_levels = prediction.atmos_vars['z'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    # Fallback to default middle level
                    atmos_levels = prediction.atmos_vars['z'].shape[1]
                    level_idx = atmos_levels // 2
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            else:
                # Original logic for other variables
                if len(atmos_vars_to_plot) > 1 and any('pressure_level_' in item for item in atmos_vars_to_plot):
                    # Find the pressure level from the list
                    pressure_level = None
                    for item in atmos_vars_to_plot:
                        if 'pressure_level_' in item:
                            pressure_level = int(item.split('_')[-1])
                            break

                    if pressure_level is not None:
                        # Get actual pressure levels from the data
                        actual_levels = ground_truth.get('atmos_levels', None)
                        if actual_levels is not None:
                            # Convert to list if it's a tensor
                            if isinstance(actual_levels, torch.Tensor):
                                if actual_levels.ndim == 0:
                                    actual_levels = [int(actual_levels.item())]
                                elif actual_levels.ndim == 1:
                                    actual_levels = [int(x.item()) for x in actual_levels]
                                elif actual_levels.ndim > 1:
                                    actual_levels = [int(x.item()) for x in actual_levels[0]]
                            elif isinstance(actual_levels, (list, tuple)):
                                if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                                    actual_levels = [int(x) for x in actual_levels[0]]
                                else:
                                    actual_levels = [int(x) for x in actual_levels]

                            # Find the closest level index based on actual pressure levels
                            level_idx = 0
                            min_diff = float('inf')
                            for i, level in enumerate(actual_levels):
                                diff = abs(level - pressure_level)
                                if diff < min_diff:
                                    min_diff = diff
                                    level_idx = i

                            # Ensure level_idx is within bounds
                            max_levels = prediction.atmos_vars[var_name].shape[1]
                            level_idx = min(level_idx, max_levels - 1)
                            level_idx = max(level_idx, 0)
                        else:
                            # Fallback to default middle level
                            atmos_levels = prediction.atmos_vars[var_name].shape[1]
                            level_idx = atmos_levels // 2
                            # Ensure level_idx is within bounds
                            level_idx = min(level_idx, atmos_levels - 1)
                            level_idx = max(level_idx, 0)
                    else:
                        # Default to middle level
                        atmos_levels = prediction.atmos_vars[var_name].shape[1]
                        level_idx = atmos_levels // 2
                        # Ensure level_idx is within bounds
                        level_idx = min(level_idx, atmos_levels - 1)
                        level_idx = max(level_idx, 0)
                else:
                    # Default to middle level
                    atmos_levels = prediction.atmos_vars[var_name].shape[1]
                    level_idx = atmos_levels // 2
                    # Ensure level_idx is within bounds
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            import matplotlib.gridspec as gridspec
            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            # Use thinner, modern colorbars below the plots
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])  # below left/mid
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])  # below right
            for i, ax in enumerate([ax1, ax2, ax3]):
                ax.set_xlim([lon.min(), lon.max()])
                ax.set_ylim([lat.min(), lat.max()])
                gl = ax.gridlines(draw_labels=False)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_data = prediction.atmos_vars[actual_var_name][0, level_idx].cpu().numpy()
            gt_data = ground_truth['atmos_vars'][actual_var_name][0, level_idx].cpu().numpy()

            # Handle time dimension - select the specific step
            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:  # batch dimension
                    pred_data = pred_data[0]
                else:  # time dimension
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:  # batch dimension
                    gt_data = gt_data[0]
                else:  # time dimension
                    gt_data = gt_data[step] if step < gt_data.shape[0] else gt_data[-1]

            config = atmos_vars_config[var_name]

            if config['convert_func']:
                pred_data = config['convert_func'](pred_data)
                gt_data = config['convert_func'](gt_data)

            diff_data = pred_data - gt_data

            im1 = ax1.pcolormesh(lon, lat, pred_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax1.add_feature(cfeature.COASTLINE)
            ax1.add_feature(cfeature.BORDERS)
            ax1.gridlines(draw_labels=True)
            ax1.set_title(f'Prediction (Level {level_idx})')

            # ground truth
            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title(f'Ground Truth (Level {level_idx})')

            # difference
            # Set vmax based on variable type
            if variable == 'z_500':
                diff_vmax = 200
            else:
                diff_vmax = 30
            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=diff_vmax)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title(f'Difference |Pred - GT| (Level {level_idx})')

            # colorbar for pred/gt
            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            # colorbar for diff
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            # Make colorbars less visually dominant
            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            plt.suptitle(f"{config['title']} - {forecast_time}", fontsize=18, fontweight='bold')
            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            if var_name in ['t850', 'z500']:
                filename = f"{output_dir}/{variable}_{forecast_time}.png"
            else:
                filename = f"{output_dir}/{var_name}_level{level_idx}_{forecast_time}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            from PIL import Image
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_dir', type=str, help="root dir path of the dataset", required=True)
    parser.add_argument('--output_dir', type=str, default='plots', help='Output directory for plots')
    parser.add_argument('--leadtime', type=int, default=6, help='Lead time in hours')
    parser.add_argument('--steps', type=int, default=4, help='Number of forecast steps')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Stage 2 model checkpoint path (LoRA already merged)')
    parser.add_argument('--codebook_path', type=str, default=None, help='Stage 1 codebook checkpoint path (optional)')
    parser.add_argument('--date', type=str, required=True, help='Input date in YYYYMMDDHH format')
    parser.add_argument('--variable', type=str, required=True, help='Single variable to predict/plot (e.g. "2t" or "z500" or "t850")')
    parser.add_argument('--codebook_size', type=int, default=512, help='Codebook size (default: 512)')
    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'])

    args = parser.parse_args()

    variable = args.variable.strip()
    print(f"Variable to predict/plot: {variable}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize model with AuroraSmallWithVQ architecture
    # Note: LoRA weights are already merged into Stage 2 checkpoint during training
    device = torch.device(args.device)
    model = init_model_vq(
        checkpoint_path=args.checkpoint_path,
        codebook_path=args.codebook_path,
        codebook_size=args.codebook_size,
        device=device,
        log_flag=True
    )

    checkpoint_name = os.path.basename(args.checkpoint_path)
    print(f"[Notify] checkpoint={checkpoint_name}")

    # Load dataset
    dataset = Raw_ERA5(split='plot', root=args.root_dir, leadtime=args.leadtime, step=args.steps)

    # Get batch
    input_data, labels = get_batch(dataset, args.date, args.leadtime)

    # Predict
    with torch.no_grad():
        # input_data -> Batch
        static_vars = {}
        if "static_vars" in input_data:
            for k in ["z", "slt", "lsm"]:
                if k in input_data["static_vars"]:
                    var_data = input_data["static_vars"][k]
                    # static_vars -> (H, W)
                    if isinstance(var_data, (list, np.ndarray, torch.Tensor)):
                        if hasattr(var_data, '__len__') and len(var_data) > 0:
                            static_vars[k] = var_data[0] if isinstance(var_data[0], (np.ndarray, torch.Tensor)) else var_data
                        else:
                            static_vars[k] = var_data
                    else:
                        static_vars[k] = var_data

                    if not isinstance(static_vars[k], torch.Tensor):
                        static_vars[k] = torch.tensor(static_vars[k], dtype=torch.float32)

                    if static_vars[k].dim() == 1:  # (W,) - only lon
                        # -> (H, W)
                        H = 140  # lat
                        W = static_vars[k].shape[0]  # lon
                        static_vars[k] = static_vars[k].unsqueeze(0).expand(H, W)
                    elif static_vars[k].dim() == 3:  # (B, H, W)
                        static_vars[k] = static_vars[k][0]
                    elif static_vars[k].dim() == 4:  # (B, T, H, W)
                        static_vars[k] = static_vars[k][0, 0]

        if "lat" in input_data:
            lat_data = input_data["lat"]
            if isinstance(lat_data, (list, np.ndarray, torch.Tensor)):
                if hasattr(lat_data, '__len__') and len(lat_data) > 0:
                    if isinstance(lat_data[0], (np.ndarray, torch.Tensor)):
                        lat = lat_data[0]
                    else:
                        lat = lat_data
                else:
                    lat = lat_data
            else:
                lat = lat_data
        else:
            lat = torch.linspace(90, -90, 140)

        if "lon" in input_data:
            lon_data = input_data["lon"]
            if isinstance(lon_data, (list, np.ndarray, torch.Tensor)):
                if hasattr(lon_data, '__len__') and len(lon_data) > 0:
                    if isinstance(lon_data[0], (np.ndarray, torch.Tensor)):
                        lon = lon_data[0]
                    else:
                        lon = lon_data
                else:
                    lon = lon_data
            else:
                lon = lon_data
        else:
            lon = torch.linspace(0, 360, 180, endpoint=False)

        if not isinstance(lat, torch.Tensor):
            lat = torch.tensor(lat, dtype=torch.float32)
        if not isinstance(lon, torch.Tensor):
            lon = torch.tensor(lon, dtype=torch.float32)

        if lat.dim() == 0 or lat.shape[0] == 1:
            lat = torch.linspace(90, -90, 140, dtype=torch.float32)
        elif lat.dim() == 2:  # (H, W)
            lat = lat[:, 0]

        if lon.dim() == 0 or lon.shape[0] == 1:
            lon = torch.linspace(0, 359.5, 180, dtype=torch.float32)
        elif lon.dim() == 2:  # (H, W)
            lon = lon[0, :]

        if lat.dim() != 1:
            lat = lat.flatten()
        if lon.dim() != 1:
            lon = lon.flatten()

        # regional
        if lat.shape[0] != 140:
            lat = torch.linspace(90, -90, 140, dtype=torch.float32)
        if lon.shape[0] != 180:
            lon = torch.linspace(0, 359.5, 180, dtype=torch.float32)

        # robust atmos_levels
        atmos_levels = ()
        if "atmos_levels" in input_data:
            al = input_data["atmos_levels"]
            if isinstance(al, torch.Tensor):
                if al.ndim == 0:
                    atmos_levels = (int(al.item()),)
                elif al.ndim == 1:
                    atmos_levels = tuple(int(x.item()) for x in al)
                elif al.ndim > 1:
                    atmos_levels = tuple(int(x.item()) for x in al[0])
            elif isinstance(al, (list, tuple)):
                if len(al) == 0:
                    atmos_levels = ()
                elif isinstance(al[0], (list, tuple, np.ndarray, torch.Tensor)):
                    atmos_levels = tuple(int(x) for x in al[0])
                else:
                    atmos_levels = tuple(int(x) for x in al)
            elif isinstance(al, np.ndarray):
                if al.ndim == 0:
                    atmos_levels = (int(al.item()),)
                elif al.ndim == 1:
                    atmos_levels = tuple(int(x) for x in al)
                elif al.ndim > 1:
                    atmos_levels = tuple(int(x) for x in al[0])
        # time
        if "time" in input_data:
            time_data = input_data["time"]
            if isinstance(time_data, str):
                # -> datetime
                times = [datetime.strptime(time_data, "%Y%m%d%H")]
            elif isinstance(time_data, (list, tuple)):
                times = []
                for t in time_data:
                    if isinstance(t, str):
                        times.append(datetime.strptime(t, "%Y%m%d%H"))
                    else:
                        times.append(t)
            else:
                times = [time_data] if not isinstance(time_data, (list, tuple)) else time_data
        else:
            times = [datetime.now()]

        surf_vars = {}
        if "surf_vars" in input_data:
            for k, v in input_data["surf_vars"].items():
                if not isinstance(v, torch.Tensor):
                    surf_vars[k] = torch.tensor(v, dtype=torch.float32)
                else:
                    surf_vars[k] = v
                # (B, T, H, W)
                if surf_vars[k].dim() == 2:  # (H, W)
                    surf_vars[k] = surf_vars[k].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                elif surf_vars[k].dim() == 3:  # (T, H, W)
                    surf_vars[k] = surf_vars[k].unsqueeze(0)  # (1, T, H, W)

        atmos_vars = {}
        if "atmos_vars" in input_data:
            for k, v in input_data["atmos_vars"].items():
                if not isinstance(v, torch.Tensor):
                    atmos_vars[k] = torch.tensor(v, dtype=torch.float32)
                else:
                    atmos_vars[k] = v
                # (B, T, C, H, W)
                if atmos_vars[k].dim() == 3:  # (C, H, W)
                    atmos_vars[k] = atmos_vars[k].unsqueeze(0).unsqueeze(0)  # (1, 1, C, H, W)
                elif atmos_vars[k].dim() == 4:  # (T, C, H, W)
                    atmos_vars[k] = atmos_vars[k].unsqueeze(0)  # (1, T, C, H, W)

        batch_input = Batch(
            surf_vars=surf_vars,
            static_vars=static_vars,
            atmos_vars=atmos_vars,
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=times,
                atmos_levels=atmos_levels,
            )
        )

        predictions = list(rollout(model, batch_input, steps=args.steps, leadtime=args.leadtime))

    # time
    input_time = datetime.strptime(args.date, "%Y%m%d%H")
    target_time = input_time + timedelta(hours=args.leadtime)

    # plot
    for step in range(args.steps):
        forecast_time = input_time + timedelta(hours=(step+1)*args.leadtime)
        forecast_time_str = forecast_time.strftime("%Y-%m-%d %H:%M")

        print(f"\nStep {step+1}: Forecast time = {forecast_time_str}")

        prediction = predictions[step]
        ground_truth = labels[step]

        if isinstance(ground_truth, dict) and 'time' in ground_truth:
            correct_time = input_time + timedelta(hours=(step+1)*args.leadtime)
            correct_time_str = correct_time.strftime("%Y%m%d%H")

            if isinstance(ground_truth['time'], (list, tuple)):
                if len(ground_truth['time']) > step:
                    ground_truth['time'][step] = correct_time_str
                else:
                    ground_truth['time'] = [correct_time_str]
            else:
                ground_truth['time'] = [correct_time_str]

            print(f"Corrected ground truth time: {correct_time_str}")
        else:
            print(f"Ground truth time: {ground_truth.get('time', 'Unknown')}")

        plot_results(prediction, ground_truth, input_data, forecast_time_str, args.output_dir, step, variable)

if __name__ == "__main__":
    main()

