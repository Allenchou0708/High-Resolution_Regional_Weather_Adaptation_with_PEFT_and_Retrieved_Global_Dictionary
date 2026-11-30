import sys
import argparse
import random
import logging
import os
import gc
from tqdm import tqdm
from datetime import datetime
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
import pandas as pd
import matplotlib.pyplot as plt
from peft import LoraConfig, get_peft_model
import torch.utils.data as tud
# from aurora.model.aurora import Aurora, AuroraSmall
# Conditional import to avoid basicsr dependency issues
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    VQ_AVAILABLE = False
from aurora import rollout
from aurora.rollout import rollout_residual
from aurora.batch import Batch, Metadata
from aurora.utils.loss import AuroraVQLoss, SmoothL1Loss
# SoftVQ quantizer
from SoftVQ.continuous_tokenizer.modelling.quantizers.softvq import SoftVectorQuantizer, compute_entropy_loss
import torch
import torch.nn.functional as F
from aurora.utils.metrics import my_rmse_val, lat_weighted_rmse, lat_weighted_acc
from dataset import Raw_ERA5, Global_ERA5, Global_ERA5_month
import os
# Force reset CUDA environment to avoid conflicts
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ.pop("CUDA_DEVICE_ORDER", None)
os.environ.pop("CUDA_CACHE_DISABLE", None)
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

# Set clean CUDA environment
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Force CUDA initialization before any torch operations
import torch
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Enable TF32 to reduce memory/compute pressure on supported GPUs
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

import torch.nn as nn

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

class CosineAnnealingWarmupLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Cosine Annealing with Warmup Learning Rate Scheduler
    """
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super(CosineAnnealingWarmupLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Warmup phase: linear increase
            alpha = (self.last_epoch + 1) / self.warmup_steps  # +1 to avoid 0 at start
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine annealing phase
            progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            return [self.min_lr + (base_lr - self.min_lr) * cosine_decay for base_lr in self.base_lrs]

class WarmupLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Simple Warmup Learning Rate Scheduler
    """
    def __init__(self, optimizer, warmup_steps, last_epoch=-1):
        self.warmup_steps = warmup_steps
        super(WarmupLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Warmup phase: linear increase
            alpha = (self.last_epoch + 1) / self.warmup_steps  # +1 to avoid 0 at start
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # After warmup: keep constant learning rate
            return [base_lr for base_lr in self.base_lrs]

class Aurora_trainer:
    def __init__(self, train_split, leadtime, peft_config=None, checkpoint_path=None, root_dir=None, mode=None, rollout_step=None, epochs=None, file_prefix=None, scheduler_type="cosine", warmup_ratio=None, batch_size=None, num_workers=None, weight_decay=None, codebook_size=512, gradient_accumulation_steps=1, codebook_path=None, lora_checkpoint_path=None, lr=2e-4, lambda_rd_init=0.5):
        self.train_split = train_split
        self.leadtime = leadtime
        self.mode = mode
        self.rollout_step = rollout_step
        self.epochs = epochs
        self.epoch = 0
        self.peft_config = peft_config
        self.scheduler_type = scheduler_type
        self.warmup_ratio = warmup_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.weight_decay = weight_decay
        self.lora_checkpoint_path = lora_checkpoint_path
        self.codebook_size = codebook_size
        self.lr = lr
        self.lambda_rd_init = lambda_rd_init  # Initial value for lambda_rd (RD fusion weight)

        # Stage 2: Only train VQDConv and raw_alpha for residual correction
        # Basic parameters
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.codebook_path = codebook_path

        # SoftVQ defaults to keep consistency across paths
        self.vq_sigma = 0.25
        self.softvq_tau = 0.1
        self.softvq_entropy_ratio = 0.01
        # Align SoftVQ defaults with stage-1
        self.softvq_show_usage = True
        self.softvq_l2_norm = True
        self.softvq_chunk_size_tokens = 1024
        self.global_step = 0

        # VQDConv - use codebook_size instead of vq_dconv_atoms
        self.use_vq_dconv = True
        self.vq_dconv_atoms = codebook_size

        if mode not in ["train", "testing"]:
            raise ValueError(f"Unsupported mode: {mode}. Use 'train' or 'testing'")

        self.global_step = 0

        self.root_dir = root_dir
        self.log_dir = f"{self.root_dir}/logs"
        self.saved_model_dir = f"{self.root_dir}/weights"
        self.metric_dir = f"{self.root_dir}/metrics"
        self.checkpoint_path = checkpoint_path
        if mode != "testing" :
            self.file_prefix = file_prefix
        elif mode == "testing":
                # Prefer checkpoint filename for inference prefix; fallback to codebook
                if self.checkpoint_path:
                    ckpt_name = os.path.basename(self.checkpoint_path)
                    stem = ckpt_name[:-4] if ckpt_name.endswith('.pth') else os.path.splitext(ckpt_name)[0]
                    self.file_prefix = f"test_{stem}"
                elif self.codebook_path:
                    model_name = self.codebook_path.split("/")[-1][:-4]
                    self.file_prefix = f"test_{model_name}"
                else:
                    self.file_prefix = "test_default"

        self.log_file_name = os.path.join(self.log_dir, f"{self.file_prefix}.log")
        self.metric_file_name_rmse = os.path.join(self.metric_dir, f"{self.file_prefix}_rmse.csv")
        self._create_dirs()

        self.vars = {
            "surf_vars": ["2t", "10u", "10v", "msl"],
            "atmos_vars": ["t", "u", "v", "q", "z"],
            "static_vars": ["z", "slt", "lsm"],
        }
        self.atmos_levels = []
        self.mean_training_losses = []
        self.mean_validating_losses = []
        self.global_train_loss = 0.0
        self.global_val_loss=0.0
        self.mean_metric_per_step_rmse = [{} for _ in range(self.rollout_step)]

        self.scaler = GradScaler()

    def _create_dirs(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        if not os.path.exists(self.saved_model_dir):
            os.makedirs(self.saved_model_dir, exist_ok=True)
        if not os.path.exists(self.metric_dir):
            os.makedirs(self.metric_dir, exist_ok=True)

    def _create_scheduler(self, optimizer, total_steps):
        if self.scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.epochs)
        elif self.scheduler_type == "cosine_warmup":
            warmup_steps = int(total_steps * self.warmup_ratio)
            # Set min_lr = base_lr 1%, avoid being 0
            min_lr = 1e-6  # min lr
            return CosineAnnealingWarmupLR(optimizer, warmup_steps, total_steps, min_lr=min_lr)
        elif self.scheduler_type == "warmup":
            warmup_steps = int(total_steps * self.warmup_ratio)
            return WarmupLR(optimizer, warmup_steps)
        elif self.scheduler_type == "step":
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        elif self.scheduler_type == "exponential":
            return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
        else:
            raise ValueError(f"Unsupported scheduler type: {self.scheduler_type}")

    def _setup_scheduler(self, optimizer, train_loader):
        total_steps = len(train_loader) * self.epochs
        return self._create_scheduler(optimizer, total_steps)

    def _setup_logger(self):
        if self.mode == "testing":
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[logging.StreamHandler()]
            )
        else:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[
                    logging.FileHandler(self.log_file_name),
                    logging.StreamHandler()
                ]
            )
        return logging.getLogger()
    @staticmethod
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)
    def _set_seed(seed=42):
        sys.setrecursionlimit(100000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def _load_model(self, log_flag, load_optimizer_state=False, load_weights=True):
        """Load base model with official pretrained weights, replace VQ with SoftVQAdapter, and load codebook."""
        if self.mode == "testing":
            if log_flag: self.logger.info("Initializing Aurora model for inference.")

        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if log_flag: self.logger.info("Using Aurora backbone with SoftVQ quantizer (encoder -> SoftVQ -> backbone -> decoder).")
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=0.25,  # Use default value since it's not used in second stage
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,  # Enable VQDConv for raw_alpha training
            vq_dconv_atoms=self.codebook_size,  # Match first stage codebook_size
            lambda_rd=self.lambda_rd_init,  # Initial value for RD fusion weight (0.5 for balanced start)
        ).to('cpu')  # to CPU first for memory efficiency

        # Load official pretrained weights to Encoder, Backbone, and Decoder
        if log_flag: self.logger.info("Loading official AuroraSmall pretrained weights...")
        self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        # Replace internal VQ by SoftVQAdapter with default parameters
        e_dim = self.model.encoder.embed_dim
        self.model.aurora_vq = SoftVQAdapter(
            n_e=self.codebook_size,
            e_dim=e_dim,
            tau=self.softvq_tau,
            entropy_loss_ratio=self.softvq_entropy_ratio,
            num_codebooks=1,
            l2_norm=self.softvq_l2_norm,
            show_usage=self.softvq_show_usage,
        )

        # Load external codebook if provided (first stage codebook) and freeze it
        if self.codebook_path is not None:
            self._load_codebook(log_flag)

        self._count_params(log_flag)

        # Move model to GPU after all initialization
        if torch.cuda.is_available():
            self.model = self.model.to('cuda')
            if log_flag:
                print(f"Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            if log_flag:
                print("CUDA not available, using CPU")

    def _apply_stage_freeze(self, log_flag):
        """Apply parameter freezing for Stage 2: Only train VQDConv (raw_alpha/CG/GIE etc.) and lambda_rd.
        Freeze all LoRA (already merged), encoder/decoder, backbone, and SoftVQ including codebook.
        """
        train_cnt = freeze_cnt = 0
        vqdconv_params = lambda_rd_params = 0
        frozen_encoder_decoder_params = frozen_backbone_params = frozen_codebook_params = 0

        for name, param in self.model.named_parameters():
            param_count = param.numel()

            is_vqdconv = (
                "vq_dconv" in name or
                "raw_alpha" in name or
                "coefficient" in name or
                "gie" in name or
                "channel_compression" in name
            )
            is_lambda_rd = ("lambda_rd" in name)
            is_softvq = ("softvq" in name)
            is_enc_dec = ("encoder" in name or "decoder" in name)

            # Default: freeze everything
            requires = False

            # Stage 2: Train only VQDConv and lambda_rd
            if is_vqdconv:
                requires = True
                vqdconv_params += param_count
            elif is_lambda_rd:
                requires = True
                lambda_rd_params += param_count
            else:
                requires = False

            # Freeze all SoftVQ (including codebook)
            if is_softvq:
                requires = False

            param.requires_grad = requires
            if requires:
                train_cnt += param_count
            else:
                freeze_cnt += param_count
                if is_enc_dec:
                    frozen_encoder_decoder_params += param_count
                elif is_softvq:
                    frozen_codebook_params += param_count
                else:
                    frozen_backbone_params += param_count

        if log_flag:
            self.logger.info(f"[Stage 2] trainable params: {train_cnt:,} ({train_cnt/(train_cnt+freeze_cnt)*100:.2f}%)")
            self.logger.info(f"  - VQDConv: {vqdconv_params:,}")
            self.logger.info(f"  - lambda_rd (fusion weight): {lambda_rd_params:,}")
            self.logger.info(f"  - SoftVQ (all) frozen")
            self.logger.info(f"  - Encoder/Decoder frozen: {frozen_encoder_decoder_params:,}")
            self.logger.info(f"  - Backbone (with merged LoRA) frozen: {frozen_backbone_params:,}")
            self.logger.info(f"  - Codebook frozen: {frozen_codebook_params:,}")

    def _load_codebook(self, log_flag):
        if not self.codebook_path:
            if log_flag: self.logger.info("No external codebook provided. Using random initialization for VQ codebook.")
            return

        try:
            if log_flag: self.logger.info(f"Loading first stage codebook from: {self.codebook_path}")
            checkpoint = torch.load(self.codebook_path, map_location='cpu')

            # Find codebook tensor in checkpoint
            codebook_key = 'aurora_vq.embedding.weight'
            codebook_tensor = None

            if 'model_state_dict' in checkpoint:
                model_state = checkpoint['model_state_dict']
                if codebook_key in model_state:
                    codebook_tensor = model_state[codebook_key]
                    if log_flag: self.logger.info(f"Found codebook at: {codebook_key}")
                else:
                    if codebook_key in checkpoint:
                        codebook_tensor = checkpoint[codebook_key]
                        if log_flag: self.logger.info(f"Found codebook at root level: {codebook_key}")
                    else:
                        codebook_tensor = self._find_codebook_tensor(checkpoint)
            else:
                codebook_tensor = self._find_codebook_tensor(checkpoint)

            # Inject codebook into SoftVQAdapter
            if codebook_tensor is not None and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                with torch.no_grad():
                    self.model.aurora_vq.softvq.embedding.copy_(codebook_tensor)

                if log_flag:
                    self.logger.info(f"Successfully loaded first stage codebook with shape: {codebook_tensor.shape}")
                    self.logger.info(f"Codebook statistics: mean={codebook_tensor.mean():.4f}, std={codebook_tensor.std():.4f}, min={codebook_tensor.min():.4f}, max={codebook_tensor.max():.4f}")
            else:
                if log_flag: self.logger.warning("Could not find codebook tensor in checkpoint")

        except Exception as e:
            if log_flag: self.logger.error(f"Failed to load first stage codebook: {e}")
            raise

    def _find_codebook_tensor(self, checkpoint):
        """Helper: recursively find codebook tensor in a checkpoint dict.

        Strategy:
          1) Probe common alias keys (including SoftVQ nesting).
          2) If not found, recursively scan for tensor keys containing any of
             ['embedding', 'codebook', 'aurora_vq'].
          3) Shape-based fallback: prefer tensors whose shape matches
             [n_e, e_dim], [e_dim, n_e], or [1, n_e, e_dim], where n_e == codebook_size.
        """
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
                    if shape[0] == self.codebook_size:
                        score = 3  # [n_e, e_dim]
                    elif shape[1] == self.codebook_size:
                        score = 2  # [e_dim, n_e] (needs transpose)
                elif len(shape) == 3:
                    # [num_codebooks, n_e, e_dim]
                    if shape[0] in (1,):
                        if shape[1] == self.codebook_size:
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

    def _freeze_non_dconv_params(self, log_flag):
        freeze_cnt = 0
        train_cnt = 0
        lora_params = 0
        vqdconv_params = 0
        softvq_params = 0
        lambda_rd_params = 0
        frozen_backbone_params = 0
        frozen_encoder_decoder_params = 0
        frozen_codebook_params = 0

        for name, param in self.model.named_parameters():
            param_count = param.numel()

            if ("lora" in name or "dora" in name or "adapter" in name):
                # 1. LoRA：Swin Transformer Backbone
                param.requires_grad = True
                train_cnt += param_count
                lora_params += param_count

            elif ("vq_dconv" in name or "raw_alpha" in name):
                # 2. VQDConv:Knowledge Retriever
                param.requires_grad = True
                train_cnt += param_count
                vqdconv_params += param_count

            elif ("lambda_rd" in name):
                # 3. VQ Magnitude of Residual Connection
                param.requires_grad = True
                train_cnt += param_count
                lambda_rd_params += param_count

            elif ("softvq" in name and "embedding.weight" not in name):
                # 4. SoftVQ non-codebook params（tau, entropy_loss_ratio）
                param.requires_grad = True
                train_cnt += param_count
                softvq_params += param_count

            else:
                param.requires_grad = False
                freeze_cnt += param_count

                if ("encoder" in name or "decoder" in name):
                    frozen_encoder_decoder_params += param_count
                elif ("softvq" in name and "embedding.weight" in name):
                    frozen_codebook_params += param_count
                else:
                    frozen_backbone_params += param_count

        if log_flag:
            self.logger.info(f"total trainable params: {train_cnt:,} ({train_cnt/(train_cnt+freeze_cnt)*100:.2f}%)")
            self.logger.info(f"  - LoRA: {lora_params:,}")
            self.logger.info(f"  - VQDConv: {vqdconv_params:,}")
            self.logger.info(f"  - lambda_rd (fusion weight): {lambda_rd_params:,}")
            self.logger.info(f"  - SoftVQ non-codebook: {softvq_params:,}")

    def _freeze_lora_and_vqdconv(self, log_flag):
        freeze_cnt = 0
        train_cnt = 0

        lora_params = 0
        vqdconv_params = 0
        softvq_params = 0
        lambda_rd_params = 0
        frozen_backbone_params = 0
        frozen_encoder_decoder_params = 0
        frozen_codebook_params = 0

        for name, param in self.model.named_parameters():
            param_count = param.numel()

            if ("lora" in name or "dora" in name or "adapter" in name):
                # LoRA
                param.requires_grad = True
                train_cnt += param_count
                lora_params += param_count

            elif ("vq_dconv" in name or "raw_alpha" in name):
                # VQDConv
                param.requires_grad = True
                train_cnt += param_count
                vqdconv_params += param_count

            elif ("lambda_rd" in name):
                # VQ
                param.requires_grad = True
                train_cnt += param_count
                lambda_rd_params += param_count

            elif ("softvq" in name and "embedding.weight" not in name):
                # tau, entropy_loss_ratio...
                param.requires_grad = True
                train_cnt += param_count
                softvq_params += param_count

            else:
                param.requires_grad = False
                freeze_cnt += param_count

                if ("encoder" in name or "decoder" in name):
                    frozen_encoder_decoder_params += param_count
                elif ("softvq" in name and "embedding.weight" in name):
                    frozen_codebook_params += param_count
                else:
                    frozen_backbone_params += param_count

        if log_flag:
            self.logger.info(f"Total trainable params: {train_cnt:,} ({train_cnt/(train_cnt+freeze_cnt)*100:.2f}%)")
            self.logger.info(f"  - LoRA: {lora_params:,}")
            self.logger.info(f"  - VQDConv: {vqdconv_params:,}")
            self.logger.info(f"  - lambda_rd (fusion weight): {lambda_rd_params:,}")
            self.logger.info(f"  - SoftVQ non-codebook: {softvq_params:,}")

    def load_model_peft(self, log_flag, load_optimizer_state=False):
        """Load base model with official weights, replace VQ with SoftVQAdapter, load codebook.
        Note: LoRA merging will be handled separately in _merge_lora_and_freeze.
        """
        if log_flag: self.logger.info("Initializing Aurora model for Stage 2 training.")

        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if log_flag: self.logger.info("Using Aurora backbone with SoftVQ quantizer (encoder -> SoftVQ -> backbone -> decoder).")
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=self.vq_sigma,
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,  # Enable VQDConv for raw_alpha training
            vq_dconv_atoms=self.codebook_size,  # Match first stage codebook_size
            lambda_rd=self.lambda_rd_init,  # Initial value for RD fusion weight (0.5 for balanced start)
        ).to('cpu')  # to CPU first for memory efficiency

        # Replace internal VQ by SoftVQAdapter
        e_dim = self.model.encoder.embed_dim
        self.model.aurora_vq = SoftVQAdapter(
            n_e=self.codebook_size,
            e_dim=e_dim,
            tau=self.softvq_tau,
            entropy_loss_ratio=self.softvq_entropy_ratio,
            num_codebooks=1,
            l2_norm=self.softvq_l2_norm,
            show_usage=self.softvq_show_usage,
        )

        # Load official pretrained weights to Encoder, Backbone, and Decoder
        if log_flag: self.logger.info("Loading official AuroraSmall pretrained weights...")
        self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        # Load Stage 1 codebook if provided (should be loaded before LoRA merge)
        if self.codebook_path is not None:
            self._load_codebook(log_flag)

        self.model.configure_activation_checkpointing()

        if self.mode != "testing":
            self._count_params(log_flag)

        # Note: LoRA merging will be handled in _merge_lora_and_freeze
        # This method only handles base model architecture initialization

    def _load_checkpoint(self, log_flag):
        if self.mode == "testing" and not self.checkpoint_path:
            if log_flag: self.logger.info("Using official pretrained weights (no checkpoint provided)")
            return

        if log_flag: self.logger.info(f"load checkpoint: {self.checkpoint_path}")

        try:
            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

            file_size = os.path.getsize(self.checkpoint_path)
            if file_size == 0:
                raise ValueError(f"Checkpoint file is empty: {self.checkpoint_path}")

            # map_location
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            if not isinstance(checkpoint, dict):
                raise ValueError("Invalid checkpoint format: expected dictionary")

            if 'model_state_dict' not in checkpoint:
                raise ValueError("Checkpoint missing model_state_dict")

            # In PEFT mode, allow missing keys (e.g., aurora_vq.* when checkpoint was trained without VQ)
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if log_flag:
                self.logger.warning("Loaded checkpoint with strict=False in PEFT mode (some keys may be missing or unexpected, e.g., aurora_vq.*).")

            if hasattr(self, 'optimizer') and 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if hasattr(self, 'scaler') and 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'epoch' in checkpoint:
                self.epoch = checkpoint['epoch'] + 1
            if hasattr(self, 'scheduler') and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if 'mean_training_losses' in checkpoint:
                self.mean_training_losses = checkpoint['mean_training_losses']
            if 'mean_validating_losses' in checkpoint:
                self.mean_validating_losses = checkpoint['mean_validating_losses']

        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}")
            raise

    def _count_params(self, log_flag):
        total_param = 0
        trainable_param = 0
        nontrainable_param = 0

        # Count parameters by module for better visibility
        module_stats = {}

        for name, param in self.model.named_parameters():
            total_param += param.numel()
            if param.requires_grad:
                trainable_param += param.numel()
            else:
                nontrainable_param += param.numel()

            # Group by module name
            module_name = name.split('.')[0]
            if module_name not in module_stats:
                module_stats[module_name] = {'total': 0, 'trainable': 0, 'frozen': 0}
            module_stats[module_name]['total'] += param.numel()
            if param.requires_grad:
                module_stats[module_name]['trainable'] += param.numel()
            else:
                module_stats[module_name]['frozen'] += param.numel()

        percent = round(trainable_param*100/total_param, 4)

        if log_flag:
            self.logger.info(f"Total parameters: {total_param:,}")
            self.logger.info(f"Trainable parameters: {trainable_param:,} ({percent}%)")
            self.logger.info(f"Frozen parameters: {nontrainable_param:,}")

            # Log detailed module statistics
            self.logger.info("Module-wise parameter statistics:")
            for module_name, stats in module_stats.items():
                trainable_pct = round(stats['trainable']*100/stats['total'], 2) if stats['total'] > 0 else 0
                self.logger.info(f"  {module_name}: {stats['total']:,} total, {stats['trainable']:,} trainable ({trainable_pct}%), {stats['frozen']:,} frozen")

    def _perplexity_from_stats(self, vq_stats):
        """Compute perplexity from indices histogram in vq_stats if available."""
        try:
            if not isinstance(vq_stats, dict):
                return None
            indices_tensor = vq_stats.get('indices', None)
            if not isinstance(indices_tensor, torch.Tensor):
                return None
            flat_idx = indices_tensor.detach().reshape(-1).to('cpu')
            total_tokens = int(flat_idx.numel())
            if total_tokens == 0:
                return None
            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'embedding') and hasattr(self.model.aurora_vq.embedding, 'weight'):
                codebook_size = int(self.model.aurora_vq.embedding.weight.shape[0])
            else:
                codebook_size = int(self.codebook_size)
            hist = torch.bincount(flat_idx, minlength=codebook_size).to(torch.float32)
            if hist.sum() <= 0:
                return None
            p = hist / hist.sum()
            p = p[p > 0]
            H = -(p * torch.log(p)).sum()
            return float(torch.exp(H).item())
        except Exception:
            return None

    def _metric_rmse(self, log_flag):
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            metric_step={}
            for key in self.vars['surf_vars']:
                metric_step[key]=self.mean_metric_per_step_rmse[step]["my_rmse"]['surf_vars'][key].item()/total_sample
            for key in self.vars['atmos_vars']:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"]=self.mean_metric_per_step_rmse[step]["my_rmse"]['atmos_vars'][key][idx].item()/total_sample
            df[step+1]=metric_step
        df.to_csv(self.metric_file_name_rmse)
        if log_flag: self.logger.info(f"RMSE metrics are saved at {self.metric_file_name_rmse}")

    def _generate_csv(self, log_flag):
        self._metric_rmse(log_flag)

    def _load_codebook(self, log_flag):
        if not self.codebook_path:
            if log_flag: self.logger.info("No external codebook provided. Using random initialization for VQ codebook.")
            return

        try:
            if log_flag: self.logger.info(f"Loading first stage codebook from: {self.codebook_path}")
            checkpoint = torch.load(self.codebook_path, map_location='cpu')

            # Find codebook tensor with robust search
            codebook_tensor = None
            # try direct
            if isinstance(checkpoint, dict):
                for container in [checkpoint.get('model_state_dict', {}), checkpoint.get('state_dict', {}), checkpoint]:
                    if not isinstance(container, dict):
                        continue
                    if 'aurora_vq.embedding.weight' in container and isinstance(container['aurora_vq.embedding.weight'], torch.Tensor):
                        codebook_tensor = container['aurora_vq.embedding.weight']
                        if log_flag: self.logger.info("Found codebook at: aurora_vq.embedding.weight")
                        break
            if codebook_tensor is None:
                codebook_tensor = self._find_codebook_tensor(checkpoint)

            # Inject codebook into SoftVQAdapter + VQDConv 字典
            if codebook_tensor is not None and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                # 先整理成 [n_e, e_dim]，供 VQDConv 使用
                emb_2d = codebook_tensor
                shape = tuple(emb_2d.shape)

                if len(shape) == 3 and shape[0] == 1:
                    emb_2d = emb_2d.reshape(shape[1], shape[2])
                elif len(shape) == 2:
                    if shape[1] == self.codebook_size and shape[0] != self.codebook_size:
                        emb_2d = emb_2d.t().contiguous()
                else:
                    raise ValueError(f"Unsupported codebook tensor shape: {shape}")

                if emb_2d.shape[0] != self.codebook_size:
                    raise ValueError(
                        f"Codebook size mismatch: expected {self.codebook_size}, got {emb_2d.shape[0]}"
                    )

                # SoftVQ embedding 形狀可能為 [1, n_e, e_dim]
                softvq_emb = self.model.aurora_vq.softvq.embedding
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

                # 同步載入到 VQDConv 字典 D
                if hasattr(self.model, 'vq_dconv') and self.model.vq_dconv is not None:
                    self.model.vq_dconv.load_codebook_weights(emb_2d)

                if log_flag:
                    final_emb = self.model.aurora_vq.softvq.embedding
                    self.logger.info(f"Successfully loaded first stage codebook. raw_shape={tuple(codebook_tensor.shape)} -> loaded_shape={tuple(final_emb.shape)}")
                    self.logger.info(f"Codebook statistics: mean={final_emb.mean():.4f}, std={final_emb.std():.4f}, min={final_emb.min():.4f}, max={final_emb.max():.4f}")
            else:
                if log_flag: self.logger.warning("Could not find codebook tensor in checkpoint")

        except Exception as e:
            if log_flag: self.logger.error(f"Failed to load first stage codebook: {e}")
            raise

    def _load_checkpoint_states(self, log_flag):
        try:
            if not os.path.exists(self.checkpoint_path):
                raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")
            file_size = os.path.getsize(self.checkpoint_path)
            if file_size == 0:
                raise ValueError(f"Checkpoint file is empty: {self.checkpoint_path}")

            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            if not isinstance(checkpoint, dict):
                raise ValueError("Invalid checkpoint format: expected dictionary")
            if 'model_state_dict' not in checkpoint:
                raise ValueError("Checkpoint missing model_state_dict")
            self.model.load_state_dict(checkpoint['model_state_dict'])
            if 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'epoch' in checkpoint:
                self.epoch = checkpoint['epoch'] + 1
            if 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if 'mean_training_losses' in checkpoint:
                self.mean_training_losses = checkpoint['mean_training_losses']
            if 'mean_validating_losses' in checkpoint:
                self.mean_validating_losses = checkpoint['mean_validating_losses']
            if log_flag: self.logger.info(f"Checkpoint loaded from {self.checkpoint_path}")
        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}")
            raise

    def _setup_grouped_lr(self, log_flag):
        # Stage 2: Only VQDConv and lambda_rd parameters are trainable
        # (all other parameters including merged LoRA backbone are frozen)
        # Separate parameter groups with different learning rates:
        # - lambda_rd: higher LR (10x) to encourage faster adaptation
        # - VQDConv: reduced LR (0.5x) to stabilize training
        lambda_rd_params = []
        vqdconv_params = []

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'lambda_rd' in name:
                    lambda_rd_params.append(param)
                else:
                    vqdconv_params.append(param)

        base_lr = self.lr * 0.5
        # lambda_rd gets higher LR multiplier to learn faster
        lambda_rd_lr_multiplier = 10.0
        lambda_rd_lr = base_lr * lambda_rd_lr_multiplier
        vqdconv_lr = base_lr

        param_groups = [
            {'params': lambda_rd_params, 'lr': lambda_rd_lr, 'weight_decay': self.weight_decay},
            {'params': vqdconv_params, 'lr': vqdconv_lr, 'weight_decay': self.weight_decay},
        ]

        self.optimizer = torch.optim.AdamW(param_groups)

        if log_flag:
            lambda_rd_count = sum(p.numel() for p in lambda_rd_params)
            vqdconv_count = sum(p.numel() for p in vqdconv_params)
            total_count = lambda_rd_count + vqdconv_count
            self.logger.info(f"Stage 2 training: 2 parameter groups, {total_count:,} trainable params (VQDConv + lambda_rd only)")
            self.logger.info(f"  - lambda_rd: {lambda_rd_count:,} params, LR={lambda_rd_lr:.2e} ({lambda_rd_lr_multiplier}x base={base_lr:.2e}, for faster adaptation)")
            self.logger.info(f"  - VQDConv: {vqdconv_count:,} params, LR={vqdconv_lr:.2e} (0.25x original={self.lr:.2e}, for stability)")

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            pass

    def _init_model_for_testing(self, log_flag):
        """Initialize model for testing: load official weights, merge LoRA, load codebook, then load Stage 2 checkpoint."""
        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")

        # 1) load base model on CPU first
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=self.vq_sigma,
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,  # Enable VQDConv for raw_alpha training
            vq_dconv_atoms=self.codebook_size,  # Match first stage codebook_size
            lambda_rd=self.lambda_rd_init,  # Initial value for RD fusion weight (0.5 for balanced start)
        ).to('cpu')

        # Replace internal VQ by SoftVQAdapter
        e_dim = self.model.encoder.embed_dim
        self.model.aurora_vq = SoftVQAdapter(
            n_e=self.codebook_size,
            e_dim=e_dim,
            tau=self.softvq_tau,
            entropy_loss_ratio=self.softvq_entropy_ratio,
            num_codebooks=1,
            l2_norm=True,
            show_usage=True,
        )

        # 2) Load official pretrained weights to Encoder, Backbone, and Decoder
        if log_flag: self.logger.info("[testing] Loading official AuroraSmall pretrained weights...")
        self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        # 3) load codebook if provided
        if self.codebook_path:
            if log_flag: self.logger.info(f"[testing] Loading first stage codebook: {self.codebook_path}")
            self._load_codebook(log_flag)

        # 4) Merge LoRA checkpoint from repo_1022 if provided
        if self.lora_checkpoint_path is not None and self.peft_config is not None:
            if log_flag: self.logger.info(f"[testing] Merging LoRA checkpoint from repo_1022: {self.lora_checkpoint_path}")
            # attach adapters then load
            self.model = get_peft_model(self.model, self.peft_config)
            try:
                ckpt = torch.load(self.lora_checkpoint_path, map_location='cpu')
                state_dict = ckpt.get('model_state_dict', ckpt)
                self.model.load_state_dict(state_dict, strict=False)
                if hasattr(self.model, 'merge_and_unload'):
                    self.model = self.model.merge_and_unload()
                    if log_flag: self.logger.info("[testing] LoRA merged successfully into backbone (baseline solidified)")
            except Exception as e:
                if log_flag: self.logger.warning(f"[testing] LoRA merge failed: {e}")

        # Stage 2 doesn't need fresh LoRA attachment (LoRA already merged in backbone)
        if log_flag: self.logger.info("[testing] Stage 2: LoRA already merged in backbone (only VQDConv and lambda_rd needed)")

        # 5) load final checkpoint_path weights (trained stage) while on CPU
        if self.checkpoint_path:
            if log_flag: self.logger.info(f"[testing] Loading final trained checkpoint: {self.checkpoint_path}")

            # Protect first stage codebook (if already loaded) from being overwritten by checkpoint
            # This applies to Stage 2 checkpoints to ensure correct codebook usage
            stage1_codebook = None
            if self.codebook_path and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                stage1_codebook = self.model.aurora_vq.softvq.embedding.clone().detach()
                if log_flag: self.logger.info("[testing] Saved first stage codebook before loading checkpoint")

            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)

            # Restore first stage codebook to ensure correct codebook is used for inference
            if stage1_codebook is not None:
                with torch.no_grad():
                    self.model.aurora_vq.softvq.embedding.copy_(stage1_codebook)
                if log_flag: self.logger.info("[testing] Restored first stage codebook after loading checkpoint (ensuring correct codebook for inference)")
        else:
            if log_flag: self.logger.warning("[testing] No checkpoint_path provided; using current model weights")

        # 6) Apply stage-based freeze policy (aligns with training stage)
        # This ensures correct parameter states for inference
        self._apply_stage_freeze(log_flag)

        # 7) move to device after all initialization
        if torch.cuda.is_available():
            self.model = self.model.to('cuda')
            if log_flag:
                self.logger.info(f"[testing] Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            if log_flag:
                self.logger.info("[testing] CUDA not available, using CPU")

    def main_process(self):
        # Force CUDA reset before any operations
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            # Force reset CUDA context
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()

        gc.collect()

        self.logger = self._setup_logger()
        log_flag = True

        # Double check CUDA availability
        if torch.cuda.is_available():
            self.device = torch.device('cuda:0')
            torch.cuda.set_device(0)
            if log_flag: self.logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            if log_flag: self.logger.warning("CUDA not available, using CPU")
        if log_flag: self.logger.info(f"device: {self.device}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # GPU
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

            if log_flag:
                self.logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
                self.logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
                self.logger.info("Enabled TF32 acceleration")

        if self.mode != "testing":
            # Stage 2: Load base model with official weights, then merge LoRA from repo_1022
            if log_flag: self.logger.info("Stage 2: Loading base model with official pretrained weights...")
            self.load_model_peft(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            # Merge LoRA from repo_1022 into backbone (baseline solidification)
            if self.lora_checkpoint_path is not None:
                self._merge_lora_and_freeze(log_flag)
                # Note: _merge_lora_and_freeze already calls _apply_stage_freeze internally
            else:
                # If no lora_checkpoint_path, still apply freeze policy (only VQDConv and lambda_rd trainable)
                if log_flag: self.logger.warning("No lora_checkpoint_path provided. Using base model without LoRA merge.")
                self._apply_stage_freeze(log_flag)

            # Setup optimizer with only trainable parameters (VQDConv and lambda_rd)
            self._setup_grouped_lr(log_flag)

            # Dataset setup
            self.train_dataset = Raw_ERA5(split='train', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            self.val_dataset   = Raw_ERA5(split='val', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

            # Dataloader dynamic optimization
            try:
                torch.multiprocessing.set_start_method('forkserver', force=True)
                tud.set_sharing_strategy('file_system')
            except Exception:
                pass
            cpu_cnt = os.cpu_count() or 4
            optim_workers = max(0, min(self.num_workers, max(1, cpu_cnt - 2)))
            use_persistent = bool(optim_workers > 0)
            prefetch = 1 if optim_workers > 0 else None

            self.train_loader  = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                pin_memory=True,
                num_workers=optim_workers,
                worker_init_fn=self.worker_init_fn,
                persistent_workers=use_persistent,
                prefetch_factor=prefetch,
                drop_last=True,
                multiprocessing_context='forkserver' if optim_workers > 0 else None,
            )
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                pin_memory=True,
                num_workers=optim_workers,
                persistent_workers=use_persistent,
                prefetch_factor=prefetch,
                drop_last=True,
                multiprocessing_context='forkserver' if optim_workers > 0 else None,
            )

            self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)
            # Stage 2: RD-module alignment with weighted mixing
            # Note: Residual loss is disabled by default (residual_weight=0.0)
            # In RD architecture, Z_VQ should provide knowledge corrections, not collapse to zero.
            # The RD weighted mixing F = λ_RD·X + (1-λ_RD)·Z_VQ already provides strong supervision
            # through reconstruction loss, so we focus on minimizing reco_loss only.
            self.criterion = AuroraVQLoss(
                reco_weight=1.0,
                vq_weight=0.0,
            )
            if log_flag:
                self.logger.info("Stage 2 training: Residual learning with RD-module alignment")
                self.logger.info("RD mixing: F = sigmoid(lambda_rd)·X + (1-sigmoid(lambda_rd))·Z_VQ (learnable)")
                self.logger.info("Loss configuration: Total Loss = 1.0 * reco_loss + 0.0 * vq_loss")
                self.logger.info("Residual learning: Supervise (pred - baseline_pred) to learn (groundtruth - baseline_pred)")
                self.logger.info("Training focus: Minimize residual prediction error to improve final_pred = baseline_pred + residual_pred")

            if log_flag: self.logger.info(f"Using scheduler: {self.scheduler_type}")
            if self.scheduler_type == "cosine_warmup":
                if log_flag: self.logger.info(f"Warmup ratio: {self.warmup_ratio}")

            for epoch in range(self.epochs):
                self.epoch = epoch
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} start")
                self.train_epoch()
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} finished")
                self.mean_training_losses.append(self.global_train_loss)
                if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
                self.save_model_checkpoint(log_flag)

                if log_flag: self.logger.info(f"Validating Epoch {self.epoch+1} start")
                self.valid_epoch()
                if log_flag: self.logger.info(f"Validating Epoch {self.epoch+1} finished")
                self.mean_validating_losses.append(self.global_val_loss)
                if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")

                if self.scheduler_type not in ["cosine_warmup", "warmup"]:
                    self.scheduler.step()

            print("Training Done.")

        else:
            # testing path: init model exactly like train (merge old lora -> attach fresh lora -> load final)
            self._init_model_for_testing(log_flag)

            # build test loader
            self.test_dataset = Raw_ERA5(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            self.test_loader = DataLoader(
                    self.test_dataset,
                    batch_size=32,
                    shuffle=False,
                    pin_memory=True,
                    num_workers=8,
                    persistent_workers=True,
                    prefetch_factor=4
            )

            if log_flag: self.logger.info("start testing")
            self.test_epoch()
            if log_flag: self.logger.info("===testing complete===")
            if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
            if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")
            self._generate_csv(log_flag)

    def save_model_checkpoint(self, log_flag):
        saved_model_name = os.path.join(self.saved_model_dir, f"{self.file_prefix}_{self.epoch+1}.pth")
        epoch = int(self.epoch)
        mean_training_losses = [float(loss) for loss in self.mean_training_losses]
        mean_validating_losses = [float(loss) for loss in self.mean_validating_losses]
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'epoch': epoch,
            'scheduler_state_dict': self.scheduler.state_dict(),
            'mean_training_losses': mean_training_losses,
            'mean_validating_losses': mean_validating_losses,
        }
        torch.save(checkpoint, saved_model_name)
        if log_flag: self.logger.info(f"save model as {saved_model_name}")

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0

        # Aggregation stats (train)
        sum_vq_loss = 0.0
        sum_reco_loss = 0.0
        sum_final_pred_loss = 0.0  # Loss for final_pred vs groundtruth (for comparison with baseline)
        sum_baseline_loss = 0.0  # Loss for baseline_pred vs groundtruth (for comparison)
        sum_vq_perplexity = 0.0
        sum_codebook_mean = 0.0
        sum_codebook_std = 0.0
        agg_count = 0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # every 10 batch clean memory
        for batch_idx, (train_input, train_label) in enumerate(tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, ncols=100)):
            if batch_idx % 10 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            current_times = []
            predict_times = []
            for current_time in train_input["time"]:
                current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
            for predict_time in train_label[0]["time"]:
                predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))

            static_vars = {k: train_input["static_vars"][k][0] for k in self.vars["static_vars"]}
            lat = train_input["lat"][0]
            lon = train_input["lon"][0]
            self.atmos_levels = tuple(int(level) for level in train_input["atmos_levels"][0])

            input = Batch(
                surf_vars=train_input["surf_vars"],
                static_vars=static_vars,
                atmos_vars=train_input["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=current_times,
                    atmos_levels=self.atmos_levels,
                )
            ).to(self.device)

            label = Batch(
                surf_vars=train_label[0]["surf_vars"],
                static_vars=static_vars,
                atmos_vars=train_label[0]["atmos_vars"],
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=predict_times,
                    atmos_levels=self.atmos_levels,
                )
            ).to(self.device)

            # No gradient accumulation: reset grads every batch
            self.optimizer.zero_grad(set_to_none=True)

            try:
                if torch.cuda.is_available():
                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        # Get both DConv+RD prediction and baseline prediction
                        output, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime, return_baseline=True)
                        pred, baseline_pred = output  # pred: DConv+RD path, baseline_pred: baseline path

                        with torch.no_grad():
                            label_norm = label.normalise(surf_stats=self.model.surf_stats)
                            # pred and baseline_pred from model.forward are already in normalized space
                            # (input was normalized in model.forward, decoder output is not unnormalized)
                            # So we don't need to normalize them again
                            baseline_pred_norm = baseline_pred  # Already normalized
                            # Compute residual target: residual_target = groundtruth - baseline_pred
                            residual_target = Batch(
                                surf_vars={k: label_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                          for k in label_norm.surf_vars.keys()},
                                atmos_vars={k: label_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                           for k in label_norm.atmos_vars.keys()},
                                static_vars=label_norm.static_vars,
                                metadata=label_norm.metadata,
                            )

                        # Residual learning: compute residual_pred = pred - baseline_pred
                        # pred is already in normalized space (from model.forward)
                        pred_norm = pred  # Already normalized

                        # Compute residual prediction: residual_pred = pred - baseline_pred
                        # This represents what the CG+RD path adds beyond the baseline
                        residual_pred = Batch(
                            surf_vars={k: pred_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                      for k in pred_norm.surf_vars.keys()},
                            atmos_vars={k: pred_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                       for k in pred_norm.atmos_vars.keys()},
                            static_vars=pred_norm.static_vars,
                            metadata=pred_norm.metadata,
                        )

                        # Loss: SmoothL1Loss(residual_pred, residual_target)
                        # This forces residual_pred to learn: residual_pred ≈ residual_target = groundtruth - baseline_pred
                        # If residual_pred ≈ residual_target, then pred ≈ baseline_pred + residual_target
                        total_loss_batch, loss_dict = self.criterion(residual_pred, residual_target, vq_loss, vq_stats, model=self.model)
                        loss = total_loss_batch

                        # Final prediction: final_pred = baseline_pred + residual_pred = pred
                        # If residual_pred ≈ residual_target, then final_pred ≈ baseline_pred + (groundtruth - baseline_pred) = groundtruth
                        # This ensures final_pred is better than baseline_pred
                        with torch.no_grad():
                            final_pred = Batch(
                                surf_vars={k: baseline_pred_norm.surf_vars[k] + residual_pred.surf_vars[k]
                                          for k in residual_pred.surf_vars.keys()},
                                atmos_vars={k: baseline_pred_norm.atmos_vars[k] + residual_pred.atmos_vars[k]
                                           for k in residual_pred.atmos_vars.keys()},
                                static_vars=residual_pred.static_vars,
                                metadata=residual_pred.metadata,
                            )
                            # Compute final_pred loss and baseline loss for monitoring
                            final_pred_loss = self.criterion.smooth_l1_loss(final_pred, label_norm)
                            baseline_loss = self.criterion.smooth_l1_loss(baseline_pred_norm, label_norm)
                else:
                    # CPU mode without autocast
                    output, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime, return_baseline=True)
                    pred, baseline_pred = output

                    with torch.no_grad():
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)
                        # pred and baseline_pred from model.forward are already in normalized space
                        # (input was normalized in model.forward, decoder output is not unnormalized)
                        # So we don't need to normalize them again
                        baseline_pred_norm = baseline_pred  # Already normalized
                        # Compute residual target: residual_target = groundtruth - baseline_pred
                        residual_target = Batch(
                            surf_vars={k: label_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                      for k in label_norm.surf_vars.keys()},
                            atmos_vars={k: label_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                       for k in label_norm.atmos_vars.keys()},
                            static_vars=label_norm.static_vars,
                            metadata=label_norm.metadata,
                        )

                    # Residual learning: compute residual_pred = pred - baseline_pred
                    # pred is already in normalized space (from model.forward)
                    pred_norm = pred  # Already normalized

                    # Compute residual prediction: residual_pred = pred - baseline_pred
                    # This represents what the CG+RD path adds beyond the baseline
                    residual_pred = Batch(
                        surf_vars={k: pred_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                  for k in pred_norm.surf_vars.keys()},
                        atmos_vars={k: pred_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                   for k in pred_norm.atmos_vars.keys()},
                        static_vars=pred_norm.static_vars,
                        metadata=pred_norm.metadata,
                    )

                    # Loss: SmoothL1Loss(residual_pred, residual_target)
                    # This forces residual_pred to learn: residual_pred ≈ residual_target = groundtruth - baseline_pred
                    # If residual_pred ≈ residual_target, then pred ≈ baseline_pred + residual_target
                    total_loss_batch, loss_dict = self.criterion(residual_pred, residual_target, vq_loss, vq_stats, model=self.model)
                    loss = total_loss_batch

                    # Final prediction: final_pred = baseline_pred + residual_pred = pred
                    # If residual_pred ≈ residual_target, then final_pred ≈ baseline_pred + (groundtruth - baseline_pred) = groundtruth
                    with torch.no_grad():
                        final_pred = Batch(
                            surf_vars={k: baseline_pred_norm.surf_vars[k] + residual_pred.surf_vars[k]
                                      for k in residual_pred.surf_vars.keys()},
                            atmos_vars={k: baseline_pred_norm.atmos_vars[k] + residual_pred.atmos_vars[k]
                                       for k in residual_pred.atmos_vars.keys()},
                            static_vars=residual_pred.static_vars,
                            metadata=residual_pred.metadata,
                        )
                        # Compute final_pred loss and baseline loss for monitoring
                        final_pred_loss = self.criterion.smooth_l1_loss(final_pred, label_norm)
                        baseline_loss = self.criterion.smooth_l1_loss(baseline_pred_norm, label_norm)
                # For fair comparison + diagnostics (lambda_rd / VQ usage)
                if batch_idx % 100 == 0:
                    try:
                        reco_cur = loss_dict.get('reco_loss', None)
                        vq_cur = loss_dict.get('vq_loss', None)
                        reco_val = float(reco_cur.item()) if isinstance(reco_cur, torch.Tensor) else float(reco_cur)
                        vq_val = float(vq_cur.item()) if isinstance(vq_cur, torch.Tensor) else float(vq_cur)

                        if reco_val < 0:
                            self.logger.warning(f"[Warming Train Batch {batch_idx}]：reconstruction loss: {reco_val:.3f}")
                        if vq_val < 0:
                            self.logger.warning(f"[Warming Train Batch {batch_idx}]：VQ loss: {vq_val:.3f}")
                        if loss.item() < 0:
                            self.logger.warning(f"[Warming Train Batch {batch_idx}]：total loss: {loss.item():.3f}")

                        # lambda_rd snapshot
                        try:
                            if hasattr(self.model, 'lambda_rd') and isinstance(self.model.lambda_rd, torch.Tensor):
                                lam = torch.sigmoid(self.model.lambda_rd.detach().reshape(())).item()
                                lam_msg = f", lambda_rd={lam:.4f}"
                            else:
                                lam_msg = ""
                        except Exception:
                            lam_msg = ""

                        # VQ usage / perplexity (train)
                        used_codes_batch = 0
                        perp_msg = ""
                        try:
                            if isinstance(vq_stats, dict):
                                indices_tensor = None
                                for key in ['indices', 'min_encoding_indices', 'used_indices']:
                                    if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                                        indices_tensor = vq_stats[key]
                                        break
                                if indices_tensor is not None:
                                    used_codes_batch = len(set(indices_tensor.detach().to('cpu').reshape(-1).tolist()))
                                perplexity_batch = self._perplexity_from_stats(vq_stats)
                                if perplexity_batch is not None:
                                    perp_msg = f", Perp={perplexity_batch:.2f}, Used={used_codes_batch}"
                                else:
                                    perp_msg = f", Used={used_codes_batch}"
                        except Exception:
                            perp_msg = ""

                        # Log final_pred and baseline losses for comparison
                        try:
                            final_pred_loss_val = float(final_pred_loss.item()) if hasattr(final_pred_loss, 'item') else float(final_pred_loss)
                            baseline_loss_val = float(baseline_loss.item()) if hasattr(baseline_loss, 'item') else float(baseline_loss)
                            self.logger.info(f"[Train Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}, FinalPred={final_pred_loss_val:.3f}, Baseline={baseline_loss_val:.3f}{lam_msg}{perp_msg}")
                        except:
                            self.logger.info(f"[Train Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}{lam_msg}{perp_msg}")
                    except Exception:
                        pass

            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    self.logger.error(f"Batch {batch_idx}: OOM - skipping batch")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    continue

                elif "CUDA error: invalid configuration argument" in str(e):
                    self.logger.error(f"Batch {batch_idx}: CUDA configuration error - likely memory issue")
                    if torch.cuda.is_available():
                        self.logger.error(f"Current batch size: {self.batch_size}, GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")
                        torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            # Backward pass (FP32)
            loss.backward()
            # Aggressive gradient clipping for stability (0.1 instead of 0.5 to prevent gradient explosion)
            # Monitor gradient norm before clipping
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
            self.optimizer.step()

            # Log gradient norm periodically for monitoring
            if batch_idx % 100 == 0:
                self.logger.info(f"[Train Batch {batch_idx}] Gradient norm: {total_norm:.4f} (clipped at 0.1)")
                # Warn if gradient is consistently large (close to clipping threshold)
                if total_norm > 0.08:
                    self.logger.warning(f"[Train Batch {batch_idx}] Large gradient detected! Consider further reducing LR or increasing warmup.")

            # Step-based schedulers
            if self.scheduler is not None and self.scheduler_type in ["cosine_warmup", "warmup"]:
                self.scheduler.step()

            # Collect MAE-like SmoothL1 stats only for fair comparison
            with torch.no_grad():
                reco_loss_value = loss_dict.get('reco_loss', None)
                vq_loss_value = loss_dict.get('vq_loss', None)
                if reco_loss_value is not None:
                    reco_val = float(reco_loss_value.item()) if hasattr(reco_loss_value, 'item') else float(reco_loss_value)
                    sum_reco_loss += reco_val
                else:
                    self.logger.warning(f"[Train Batch {batch_idx}] 無法取得 reco_loss，跳過此 batch 統計")
                    continue
                if vq_loss_value is not None:
                    vq_val = float(vq_loss_value.item()) if hasattr(vq_loss_value, 'item') else float(vq_loss_value)
                    sum_vq_loss += vq_val
                # Collect final_pred and baseline losses
                try:
                    final_pred_loss_val = float(final_pred_loss.item()) if hasattr(final_pred_loss, 'item') else float(final_pred_loss)
                    baseline_loss_val = float(baseline_loss.item()) if hasattr(baseline_loss, 'item') else float(baseline_loss)
                    sum_final_pred_loss += final_pred_loss_val
                    sum_baseline_loss += baseline_loss_val
                except:
                    pass
                agg_count += 1

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            del train_input, train_label, input, label, pred, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        if num_batches > 0:
            self.global_train_loss = total_loss / num_batches
        else:
            self.global_train_loss = 0.0

        # Epoch coverage log disabled for fair comparison
        # self._coverage_finalize_epoch(log_flag=True)

        # Epoch end log
        if agg_count > 0:
            avg_mae = sum_reco_loss / agg_count if agg_count > 0 else float('nan')
            avg_vq = sum_vq_loss / agg_count if agg_count > 0 else float('nan')
            avg_final_pred = sum_final_pred_loss / agg_count if agg_count > 0 else float('nan')
            avg_baseline = sum_baseline_loss / agg_count if agg_count > 0 else float('nan')
            avg_total = self.global_train_loss
            self.logger.info(
                f"[Train Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}, FinalPred Loss={avg_final_pred:.4f}, Baseline Loss={avg_baseline:.4f}"
            )
        # lambda_rd epoch snapshot
        try:
            if hasattr(self.model, 'lambda_rd') and isinstance(self.model.lambda_rd, torch.Tensor):
                lam = torch.sigmoid(self.model.lambda_rd.detach().reshape(())).item()
                self.logger.info(f"[Train Epoch {self.epoch+1}] sigmoid(lambda_rd)={lam:.4f}")
        except Exception:
            pass

    def valid_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        sum_vq_loss = 0.0
        agg_count = 0
        sum_reco_loss = 0.0
        sum_final_pred_loss = 0.0  # Loss for final_pred vs groundtruth (for comparison with baseline)
        sum_baseline_loss = 0.0  # Loss for baseline_pred vs groundtruth (for comparison)
        sum_vq_perplexity = 0.0

        # Reset epoch-level unique code tracker
        self._current_epoch_indices = set()

        with torch.no_grad():
            for batch_idx, (val_input, val_label) in enumerate(tqdm(self.val_loader, desc=f"Validating Epoch {self.epoch+1}", leave=False, ncols=100)):
                if batch_idx % 10 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

                current_times = []
                predict_times = []
                for current_time in val_input["time"]:
                    current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
                for predict_time in val_label[0]["time"]:
                    predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))

                static_vars = {k: val_input["static_vars"][k][0] for k in self.vars["static_vars"]}
                lat = val_input["lat"][0]
                lon = val_input["lon"][0]
                self.atmos_levels = tuple(int(level) for level in val_input["atmos_levels"][0])

                input = Batch(
                    surf_vars=val_input["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=val_input["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=current_times,
                        atmos_levels=self.atmos_levels,
                    )
                ).to(self.device)
                label = Batch(
                    surf_vars=val_label[0]["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=val_label[0]["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=predict_times,
                        atmos_levels=self.atmos_levels,
                    )
                ).to(self.device)

                if torch.cuda.is_available():
                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        # Get both DConv+RD prediction and baseline prediction
                        output, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime, return_baseline=True)
                        pred, baseline_pred = output

                        # Note: Already in torch.no_grad() context (line 1627), so no need for nested no_grad()
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)
                        # pred and baseline_pred from model.forward are already in normalized space
                        # (input was normalized in model.forward, decoder output is not unnormalized)
                        # So we don't need to normalize them again
                        baseline_pred_norm = baseline_pred  # Already normalized
                        # Compute residual target: residual_target = groundtruth - baseline_pred
                        residual_target = Batch(
                            surf_vars={k: label_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                      for k in label_norm.surf_vars.keys()},
                            atmos_vars={k: label_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                       for k in label_norm.atmos_vars.keys()},
                            static_vars=label_norm.static_vars,
                            metadata=label_norm.metadata,
                        )

                        # Residual learning: compute residual_pred = pred - baseline_pred
                        # pred is already in normalized space (from model.forward)
                        pred_norm = pred  # Already normalized

                        # Compute residual prediction: residual_pred = pred - baseline_pred
                        # This represents what the CG+RD path adds beyond the baseline
                        residual_pred = Batch(
                            surf_vars={k: pred_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                      for k in pred_norm.surf_vars.keys()},
                            atmos_vars={k: pred_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                       for k in pred_norm.atmos_vars.keys()},
                            static_vars=pred_norm.static_vars,
                            metadata=pred_norm.metadata,
                        )

                        # Loss: SmoothL1Loss(residual_pred, residual_target)
                        # This forces residual_pred to learn: residual_pred ≈ residual_target = groundtruth - baseline_pred
                        # If residual_pred ≈ residual_target, then pred ≈ baseline_pred + residual_target
                        total_loss_batch, loss_dict = self.criterion(residual_pred, residual_target, vq_loss, vq_stats, model=self.model)
                        loss = total_loss_batch

                        # Final prediction: final_pred = baseline_pred + residual_pred = pred
                        # If residual_pred ≈ residual_target, then final_pred ≈ baseline_pred + (groundtruth - baseline_pred) = groundtruth
                        final_pred = Batch(
                            surf_vars={k: baseline_pred_norm.surf_vars[k] + residual_pred.surf_vars[k]
                                      for k in residual_pred.surf_vars.keys()},
                            atmos_vars={k: baseline_pred_norm.atmos_vars[k] + residual_pred.atmos_vars[k]
                                       for k in residual_pred.atmos_vars.keys()},
                            static_vars=residual_pred.static_vars,
                            metadata=residual_pred.metadata,
                        )
                        # Compute final_pred loss and baseline loss for monitoring
                        final_pred_loss = self.criterion.smooth_l1_loss(final_pred, label_norm)
                        baseline_loss = self.criterion.smooth_l1_loss(baseline_pred_norm, label_norm)
                else:
                    # CPU mode without autocast
                    output, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime, return_baseline=True)
                    pred, baseline_pred = output

                    # Note: Already in torch.no_grad() context (line 1627), so no need for nested no_grad()
                    label_norm = label.normalise(surf_stats=self.model.surf_stats)
                    # pred and baseline_pred from model.forward are already in normalized space
                    # (input was normalized in model.forward, decoder output is not unnormalized)
                    # So we don't need to normalize them again
                    baseline_pred_norm = baseline_pred  # Already normalized
                    # Compute residual target: residual_target = groundtruth - baseline_pred
                    residual_target = Batch(
                        surf_vars={k: label_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                  for k in label_norm.surf_vars.keys()},
                        atmos_vars={k: label_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                   for k in label_norm.atmos_vars.keys()},
                        static_vars=label_norm.static_vars,
                        metadata=label_norm.metadata,
                    )

                    # Residual learning: compute residual_pred = pred - baseline_pred
                    # pred is already in normalized space (from model.forward)
                    pred_norm = pred  # Already normalized

                    # Compute residual prediction: residual_pred = pred - baseline_pred
                    # This represents what the CG+RD path adds beyond the baseline
                    residual_pred = Batch(
                        surf_vars={k: pred_norm.surf_vars[k] - baseline_pred_norm.surf_vars[k]
                                  for k in pred_norm.surf_vars.keys()},
                        atmos_vars={k: pred_norm.atmos_vars[k] - baseline_pred_norm.atmos_vars[k]
                                   for k in pred_norm.atmos_vars.keys()},
                        static_vars=pred_norm.static_vars,
                        metadata=pred_norm.metadata,
                    )

                    # Loss: SmoothL1Loss(residual_pred, residual_target)
                    # This forces residual_pred to learn: residual_pred ≈ residual_target = groundtruth - baseline_pred
                    # If residual_pred ≈ residual_target, then pred ≈ baseline_pred + residual_target
                    total_loss_batch, loss_dict = self.criterion(residual_pred, residual_target, vq_loss, vq_stats, model=self.model)
                    loss = total_loss_batch

                    # Final prediction: final_pred = baseline_pred + residual_pred = pred
                    # If residual_pred ≈ residual_target, then final_pred ≈ baseline_pred + (groundtruth - baseline_pred) = groundtruth
                    final_pred = Batch(
                        surf_vars={k: baseline_pred_norm.surf_vars[k] + residual_pred.surf_vars[k]
                                  for k in residual_pred.surf_vars.keys()},
                        atmos_vars={k: baseline_pred_norm.atmos_vars[k] + residual_pred.atmos_vars[k]
                                   for k in residual_pred.atmos_vars.keys()},
                        static_vars=residual_pred.static_vars,
                        metadata=residual_pred.metadata,
                    )
                    # Compute final_pred loss and baseline loss for monitoring
                    final_pred_loss = self.criterion.smooth_l1_loss(final_pred, label_norm)
                    baseline_loss = self.criterion.smooth_l1_loss(baseline_pred_norm, label_norm)

                # [Debug]
                if batch_idx % 100 == 0:
                    used_codes_batch = 0
                    try:
                        if isinstance(vq_stats, dict):
                            indices_tensor = None
                            for key in ['min_encoding_indices', 'indices', 'used_indices']:
                                if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                                    indices_tensor = vq_stats[key]
                                    break
                            if indices_tensor is not None:
                                used_codes_batch = len(set(indices_tensor.detach().to('cpu').reshape(-1).tolist()))
                                # accumulate epoch-level unique indices
                                try:
                                    flat_list = indices_tensor.detach().to('cpu').reshape(-1).tolist()
                                    self._current_epoch_indices.update(flat_list)
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    # extract reco/vq components
                    try:
                        reco_cur = loss_dict.get('reco_loss', None)
                        vq_cur = loss_dict.get('vq_loss', None)
                        reco_val = float(reco_cur.item()) if isinstance(reco_cur, torch.Tensor) else float(reco_cur)
                        vq_val = float(vq_cur.item()) if isinstance(vq_cur, torch.Tensor) else float(vq_cur)
                        # epoch coverage
                        try:
                            epoch_used = len(self._current_epoch_indices) if hasattr(self, '_current_epoch_indices') else 0
                            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'embedding'):
                                cb_size = int(self.model.aurora_vq.embedding.weight.shape[0])
                            else:
                                cb_size = int(self.codebook_size)
                            epoch_pct = (epoch_used / max(1, cb_size)) * 100.0
                        except Exception:
                            cb_size = self.codebook_size
                            epoch_used = 0
                            epoch_pct = 0.0
                        perplexity_batch = self._perplexity_from_stats(vq_stats)
                        # Log final_pred and baseline losses for comparison
                        try:
                            final_pred_loss_val = float(final_pred_loss.item()) if hasattr(final_pred_loss, 'item') else float(final_pred_loss)
                            baseline_loss_val = float(baseline_loss.item()) if hasattr(baseline_loss, 'item') else float(baseline_loss)
                            if reco_val is not None and vq_val is not None:
                                if perplexity_batch is not None:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}, FinalPred={final_pred_loss_val:.3f}, Baseline={baseline_loss_val:.3f}, Perp={perplexity_batch:.2f}, Used={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                                else:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}, FinalPred={final_pred_loss_val:.3f}, Baseline={baseline_loss_val:.3f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                            else:
                                if perplexity_batch is not None:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, FinalPred={final_pred_loss_val:.3f}, Baseline={baseline_loss_val:.3f}, Perp={perplexity_batch:.2f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                                else:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, FinalPred={final_pred_loss_val:.3f}, Baseline={baseline_loss_val:.3f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                        except:
                            if reco_val is not None and vq_val is not None:
                                if perplexity_batch is not None:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}, Perp={perplexity_batch:.2f}, Used={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                                else:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                            else:
                                if perplexity_batch is not None:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Perp={perplexity_batch:.2f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                                else:
                                    self.logger.info(f"[Val Batch {batch_idx}] Total={loss.item():.3f}, Used Codes={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%)")
                    except Exception:
                        reco_val = None
                        vq_val = None

                # gather SmoothL1
                with torch.no_grad():
                    reco_loss_value = loss_dict.get('reco_loss', None)
                    vq_loss_value = loss_dict.get('vq_loss', None)
                    # 可選：若存在其他監督項，於此加入統計
                    if reco_loss_value is not None:
                        reco_val = float(reco_loss_value.item()) if hasattr(reco_loss_value, 'item') else float(reco_loss_value)
                        sum_reco_loss += reco_val
                    else:
                        self.logger.warning(f"[Val Batch {batch_idx}] 無法取得 reco_loss，跳過此 batch 統計")
                        continue
                    if vq_loss_value is not None:
                        vq_val = float(vq_loss_value.item()) if hasattr(vq_loss_value, 'item') else float(vq_loss_value)
                        sum_vq_loss += vq_val
                    # Collect final_pred and baseline losses
                    try:
                        final_pred_loss_val = float(final_pred_loss.item()) if hasattr(final_pred_loss, 'item') else float(final_pred_loss)
                        baseline_loss_val = float(baseline_loss.item()) if hasattr(baseline_loss, 'item') else float(baseline_loss)
                        sum_final_pred_loss += final_pred_loss_val
                        sum_baseline_loss += baseline_loss_val
                    except:
                        pass
                    agg_count += 1

                total_loss += loss.item()
                num_batches += 1

                del val_input, val_label, input, label, pred, loss
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if num_batches > 0:
            self.global_val_loss = total_loss / num_batches
        else:
            self.global_val_loss = float('nan')  # NaN
            self.logger.warning("No valid validation batches found!")

        # Epoch end log (SmoothL1)
        if agg_count > 0:
            avg_mae = sum_reco_loss / agg_count if agg_count > 0 else float('nan')
            avg_vq = sum_vq_loss / agg_count if agg_count > 0 else float('nan')
            avg_final_pred = sum_final_pred_loss / agg_count if agg_count > 0 else float('nan')
            avg_baseline = sum_baseline_loss / agg_count if agg_count > 0 else float('nan')
            avg_total = self.global_val_loss
            self.logger.info(
                f"[Val Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}, FinalPred Loss={avg_final_pred:.4f}, Baseline Loss={avg_baseline:.4f}"
            )

    def test_epoch(self):
        # Model should already be loaded in main_process
        if not hasattr(self, 'model') or self.model is None:
            self.logger.error("Model not initialized for testing")
            return

        self.model = self.model.to(self.device)
        self.model.eval()
        with torch.inference_mode():
            for batch_idx, (test_input, test_labels) in enumerate(tqdm(self.test_loader, desc="Testing", leave=False, ncols=100)):
                current_times = []
                predict_times = []
                for current_time in test_input["time"]:
                    current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
                for predict_time in test_labels[0]["time"]:
                    predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))
                static_vars = {k: test_input["static_vars"][k][0] for k in self.vars["static_vars"]}
                lat = test_input["lat"][0]
                lon = test_input["lon"][0]
                self.atmos_levels = tuple(int(level) for level in test_input["atmos_levels"][0])
                B,T,H,W=test_input["surf_vars"][self.vars['surf_vars'][0]].shape

                input = Batch(
                    surf_vars=test_input["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=test_input["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=current_times,
                        atmos_levels=self.atmos_levels,
                    )
                ).to(self.device)
                labels = [Batch(
                    surf_vars=test_labels[step]["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=test_labels[step]["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=predict_times,
                        atmos_levels=self.atmos_levels,
                    )
                ).to(self.device) for step in range(self.rollout_step)]

                # rollout with residual learning: use rollout_residual to get final_pred = baseline_pred + pred
                # This ensures test RMSE is computed on final_pred (not just pred), which is comparable with baseline
                if torch.cuda.is_available():
                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        preds = [pred for pred in rollout_residual(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
                else:
                    # CPU mode without autocast
                    preds = [pred for pred in rollout_residual(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
                for step in range(self.rollout_step):
                    pred = preds[step]
                    # do unnormalise in rollout.py
                    label = labels[step]

                    step_metric_dict = {}
                    step_metric_dict.update(my_rmse_val(pred, label, self.vars))

                    for i in step_metric_dict.keys():
                        if not self.mean_metric_per_step_rmse[step]:
                            self.mean_metric_per_step_rmse[step] = step_metric_dict
                        else:
                            for k in self.vars['surf_vars']:
                                self.mean_metric_per_step_rmse[step][i]['surf_vars'][k] += step_metric_dict[i]['surf_vars'][k]
                            for k in self.vars['atmos_vars']:
                                self.mean_metric_per_step_rmse[step][i]['atmos_vars'][k] += step_metric_dict[i]['atmos_vars'][k]

                del test_input, test_labels, input, labels, preds
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def early_stopping(self, patience=2, min_improvement=1e-4):
        if not hasattr(self, 'codebook_vq_losses'):
            self.codebook_vq_losses = []
            return False

        if len(self.codebook_vq_losses) < patience + 1:
            return False

        recent_vals = self.codebook_vq_losses[-(patience+1):]

        best_prev = min(recent_vals[:-1])
        current = recent_vals[-1]
        improvement = best_prev - current

        if improvement < min_improvement:
            if all((recent_vals[i] - best_prev) < min_improvement for i in range(1, patience+1)):
                self.logger.info(
                    f"VQ early stopping: metric hasn't improved for {patience} epochs | "
                    f"Best(prev)={best_prev:.6f}, Current={current:.6f}, Improvement={improvement:.8f}"
                )
                return True
        return False

    def _merge_lora_and_freeze(self, log_flag):
        """Merge LoRA checkpoint from repo_1022 into backbone and freeze non-VQDConv modules for Stage 2 training.
        This ensures the backbone has merged LoRA weights and no longer has independent LoRA modules.
        """
        if self.lora_checkpoint_path is None:
            if log_flag: self.logger.warning("No lora_checkpoint_path provided. Skipping LoRA merge. Using base model only.")
            self._apply_stage_freeze(log_flag)
            return

        if log_flag: self.logger.info(f"Merging LoRA checkpoint from repo_1022: {self.lora_checkpoint_path}")

        # load checkpoint
        ckpt = torch.load(self.lora_checkpoint_path, map_location='cpu')
        state_dict = ckpt.get('model_state_dict', ckpt)
        missing = []
        unexpected = []
        try:
            load_res = self.model.load_state_dict(state_dict, strict=False)
            if isinstance(load_res, tuple) and len(load_res) == 2:
                missing, unexpected = load_res
            elif hasattr(load_res, 'missing_keys') and hasattr(load_res, 'unexpected_keys'):
                missing, unexpected = load_res.missing_keys, load_res.unexpected_keys
        except Exception as e:
            missing, unexpected = ['<load_failed>'], []

        # check LoRA checkpoint
        looks_like_lora = any(('lora_' in k or 'lora_A' in k or 'lora_B' in k) for k in state_dict.keys())
        too_many_missing = isinstance(missing, (list, tuple)) and len(missing) > 0 and len(missing) > 50

        if (looks_like_lora or too_many_missing) and self.peft_config is not None:
            if log_flag: self.logger.info("Detected LoRA checkpoint, performing merge...")

            # reload base model to ensure clean state
            base_device = next(self.model.parameters()).device if hasattr(self.model, 'parameters') and next(self.model.parameters(), None) is not None else 'cpu'
            self._load_model(log_flag=False, load_optimizer_state=False, load_weights=False)
            self.model = self.model.to(base_device)

            # Attach LoRA modules then load LoRA weights
            if log_flag: self.logger.info(f"Attaching LoRA adapters with r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
            self.model = get_peft_model(self.model, self.peft_config)
            load_res = self.model.load_state_dict(state_dict, strict=False)

            # Merge to base and unload adapters (permanently merge LoRA into backbone)
            if hasattr(self.model, 'merge_and_unload'):
                self.model = self.model.merge_and_unload()
                if log_flag: self.logger.info("LoRA checkpoint merged successfully into backbone (baseline solidified)")
            else:
                if log_flag: self.logger.warning("Model does not support merge_and_unload. LoRA may not be properly merged.")

        # Stage 2: No fresh LoRA attachment needed (only train VQDConv and lambda_rd)
        if log_flag: self.logger.info("Stage 2: LoRA merged, skipping fresh LoRA attachment (only training VQDConv and lambda_rd)")

        # Apply freeze policy: only VQDConv and lambda_rd trainable
        self._apply_stage_freeze(log_flag)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['train', 'testing'], required=True)
    parser.add_argument('--root_dir', type = str, help = "root dir path of the dataset", required=True)
    parser.add_argument('--leadtime', type = int, help = "time interval between input[previous, current]", required=True)
    parser.add_argument('--rollout_step', type = int, required=True)
    parser.add_argument('--file_prefix', type = str, default = None)
    parser.add_argument('--checkpoint_path', type = str, default = None, help='optional for only_test mode (will use official model if not provided)')
    parser.add_argument('--train_split', type = str, help = "train/test", default="test")
    parser.add_argument('--lr', type = float, default=1e-4)
    parser.add_argument('--batch_size', type = int, default="16")
    parser.add_argument('--num_workers', type = int, default="8")
    parser.add_argument('--epochs', type = int, default=5)
    parser.add_argument('--weight_decay', type = float, default=5e-2)
    parser.add_argument('--r', type = int, default=None)
    parser.add_argument('--lora_alpha', type = int, default=None)
    parser.add_argument('--peft_method', type = str, choices=['lora', 'dora'],default=None)
    parser.add_argument('--scheduler_type', type = str, choices=['cosine', 'cosine_warmup', 'warmup', 'step', 'exponential'], default='cosine_warmup',)
    parser.add_argument('--warmup_ratio', type = float, default=0.2)
    parser.add_argument('--codebook_size', type=int, default=512)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--lora_checkpoint_path', type=str, default=None)
    # residual supervision removed

    # Codebook loading parameters (for second stage)
    parser.add_argument('--codebook_path', type=str, default=None)

    # RD fusion weight initialization
    parser.add_argument('--lambda_rd_init', type=float, default=0.5, help='Initial value for lambda_rd (RD fusion weight). Default 0.5 for balanced start (50%% baseline + 50%% VQ). Previous default was 0.8.')

    args = parser.parse_args()

    # set the peft_config based on method selection
    if args.peft_method is not None and args.r is not None and args.lora_alpha is not None:
        if args.peft_method == 'lora':
            peft_config = LoraConfig(
                target_modules=["proj", "qkv"],
                inference_mode=False,
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.1,
                use_rslora=True,
            )
        elif args.peft_method == 'dora':
            peft_config = LoraConfig(
                use_dora=True,
                target_modules=["proj", "qkv"],
                inference_mode=False,
                r=args.r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.1,
                use_rslora=False,
            )
        else:
            raise ValueError(f"Unsupported PEFT method: {args.peft_method}")
    else:
        peft_config = None

    trainer = Aurora_trainer(
        args.train_split, args.leadtime, peft_config=peft_config, checkpoint_path=args.checkpoint_path,
        root_dir=args.root_dir, mode=args.mode, rollout_step=args.rollout_step, epochs=args.epochs,
        file_prefix=args.file_prefix, scheduler_type=args.scheduler_type, warmup_ratio=args.warmup_ratio,
        batch_size=args.batch_size, num_workers=args.num_workers, weight_decay=args.weight_decay,
        codebook_size=args.codebook_size, gradient_accumulation_steps=args.gradient_accumulation_steps,
        codebook_path=args.codebook_path, lora_checkpoint_path=args.lora_checkpoint_path, lr=args.lr,
        lambda_rd_init=args.lambda_rd_init
    )

    if args.mode == "train":
        assert args.file_prefix is not None, "Please enter the file_prefix!"
        trainer.main_process()
    elif args.mode == "testing":
        trainer.main_process()
    else:
        print(f"not support this mode: {args.mode}")

    print("All Done.")