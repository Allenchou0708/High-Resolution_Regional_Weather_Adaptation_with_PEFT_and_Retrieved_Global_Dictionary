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
import torch.multiprocessing
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
import pandas as pd
import matplotlib.pyplot as plt
from peft import LoraConfig, get_peft_model
import torch.utils.data as tud
from aurora.model.aurora import Aurora
# Conditional import to avoid basicsr dependency issues
try:
    from aurora.model.aurora_vq import AuroraSmallWithVQ
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    VQ_AVAILABLE = False
from aurora import rollout
from aurora.batch import Batch, Metadata
from aurora.utils.loss import AuroraVQLoss
import torch.nn.functional as F

# Enable TF32 to reduce memory/compute pressure on supported GPUs
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass

# Import modularized classes
from aurora.softvq_adapter import SoftVQAdapter
from aurora.pressure_level_pq_adapter import PressureLevelPQAdapter
from aurora.utils.codebook_analyzer import CodebookAnalyzer, TrainingMonitor
from aurora.utils.schedulers import (
    CosineAnnealingWarmupLR,
    CosineAnnealingWarmRestartsWithWarmup,
    WarmupLR,
)

from aurora.utils.metrics import my_rmse_val
from dataset import Global_ERA5_month
from collections import defaultdict
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
gc.collect()
torch.cuda.empty_cache()

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# High-level overview of training script
# ------------------------------------------------------------
# - Command-line entry (__main__ block) parses args and builds Aurora_trainer.
# - Aurora_trainer orchestrates:
#   (1) experiment setup (dirs, logger, seeds, GPU options)
#   (2) Aurora+SoftVQ model construction and optional PEFT / alignment teacher
#   (3) codebook initialization (random / K-means / hybrid) and tracking
#   (4) optimizer + LR scheduler creation for VQ / alignment parameters
#   (5) dataset & dataloader setup for ERA5 (Global_ERA5_month)
#   (6) main_process(): training / testing / resume control flow
#   (7) epoch/batch training loop, validation, and metric logging
#   (8) checkpoint save/load and codebook analysis / visualization
# ------------------------------------------------------------
# Use this as a roadmap when reading individual methods below.
# ============================================================


class Aurora_trainer:
    """Top-level trainer that wires together
    Aurora+SoftVQ model building, data loading, training /
    resume / testing loops, and codebook monitoring utilities."""

    def __init__(self, train_split, leadtime, peft_config, checkpoint_path, root_dir, mode, rollout_step, epochs, file_prefix, scheduler_type, warmup_ratio, batch_size, num_workers, codebook_size, reco_weight, softvq_entropy_weight, gradient_accumulation_steps, lora_checkpoint_path, kmeans_path, lr_codebook, weight_decay_codebook, adam_beta2, ema_decay, dead_code_steps, enable_dynamic_weights, enable_monitoring, softvq_tau, softvq_chunk_size_tokens, softvq_num_codebooks, softvq_show_usage, hybrid_init_ratio, align_weight, align_proj_dim, align_use, use_pq=False, pq_num_subspaces=14, pq_level_mapping=None):
        self.train_split = train_split
        self.leadtime=leadtime
        self.mode = mode
        self.rollout_step=rollout_step
        self.epochs = epochs
        self.epoch = 0
        self.peft_config = peft_config
        self.scheduler_type = scheduler_type
        self.warmup_ratio = warmup_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.lora_checkpoint_path = lora_checkpoint_path
        self.kmeans_path = kmeans_path
        self.hybrid_init_ratio = hybrid_init_ratio  # Ratio for hybrid init (0.5 = 50% K-means + 50% Random)
        self.codebook_size = codebook_size
        self.reco_weight = reco_weight
        self.softvq_entropy_weight = softvq_entropy_weight
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.align_use = align_use  # Master switch for align loss functionality
        # Hardcoded teacher model settings (public Aurora checkpoint, non-VQ)
        self.align_teacher_repo = "microsoft/aurora"
        self.align_teacher_checkpoint = "aurora-0.25-pretrained.ckpt"
        self.align_weight = align_weight
        self.align_proj_dim = align_proj_dim

        # codebook/optimizer specific configs
        # Default lr: 5e-4 for higher learning rate experiments, can be overridden via lr_codebook parameter
        self.lr_codebook = lr_codebook if lr_codebook is not None else 5e-4
        # Default weight_decay: 1e-5 for regularization, can be overridden via weight_decay_codebook parameter
        self.weight_decay_codebook = weight_decay_codebook if weight_decay_codebook is not None else 1e-5
        self.adam_beta2 = 0.95 if adam_beta2 is None else adam_beta2
        self.ema_decay = 0.999 if ema_decay is None else ema_decay
        self.dead_code_steps = 5000 if dead_code_steps is None else dead_code_steps
        self.global_step = 0

        self.root_dir = root_dir
        self.log_dir = f"{self.root_dir}/logs"
        self.saved_model_dir = f"{self.root_dir}/weights"
        self.metric_dir = f"{self.root_dir}/metrics"
        self.checkpoint_path = checkpoint_path
        if mode != "testing" :
            self.file_prefix = file_prefix

        elif mode == "testing":
                # Determine file_prefix based on available paths (priority order)
                if checkpoint_path:
                    # Use checkpoint filename
                    checkpoint_filename = os.path.basename(checkpoint_path)
                    model_name = os.path.splitext(checkpoint_filename)[0]
                    self.file_prefix = f"inference_{model_name}"
                elif kmeans_path:
                    # Use kmeans filename
                    kmeans_filename = os.path.basename(kmeans_path)
                    kmeans_name = os.path.splitext(kmeans_filename)[0]
                    self.file_prefix = f"test_kmeans_{kmeans_name}"
                elif lora_checkpoint_path:
                    # Use lora checkpoint filename
                    lora_filename = os.path.basename(lora_checkpoint_path)
                    lora_name = os.path.splitext(lora_filename)[0]
                    self.file_prefix = f"test_lora_{lora_name}"
                else:
                    # Default prefix if no path is provided
                    self.file_prefix = "test_inference"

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

        # Note: Using FP32 training, so GradScaler is not needed
        # self.scaler = GradScaler()  # Removed to avoid gradient computation inconsistency

        # initialize codebook
        self.prev_codebook_mean = None
        self.prev_vq_loss = None
        self.codebook_vq_losses = []
        # epoch statistcs
        self.last_train_vq_aggregate = {}
        self.last_val_vq_aggregate = {}
        # codebook coverage: epoch new code
        self._global_seen_code_indices = set()
        self._epoch_new_unique_counts = []
        self._current_epoch_indices = set()
        self._coverage_debug_count = 0  # Initialize debug counter for coverage tracking
        # trackers for EMA and dead codes
        self._code_last_used_step = None  # CPU tensor of last-used step per code
        self._ema_embedding = None  # EMA smoothed embedding snapshot

        # Dynamic weights and analysis configuration
        self.enable_dynamic_weights = enable_dynamic_weights
        # analysis_interval removed: analyses run at epoch end
        self.original_vq_weight = softvq_entropy_weight

        # Initialize enhanced analysis tools
        self.enable_monitoring = enable_monitoring
        if self.enable_monitoring and mode != "testing":
            unified_output_dir = f"./Codebook_Analysis_{file_prefix}"
            self.monitor = TrainingMonitor(output_dir=unified_output_dir)
            self.analyzer = CodebookAnalyzer(output_dir=unified_output_dir)
            print(f"Enhanced analysis tools initialized: {unified_output_dir}")
        elif mode == "testing":
            print("Testing mode: Skipping codebook analysis tools")

        # Code usage frequency tracking
        self._code_usage_counts = None
        self._code_usage_history = []
        self._similarity_analysis_results = {}
        self._batch_count = 0
        self.softvq_chunk_size_tokens = int(softvq_chunk_size_tokens)
        self.softvq_num_codebooks = int(softvq_num_codebooks)
        self.softvq_l2_norm = True
        self.softvq_show_usage = bool(softvq_show_usage)
        self._user_specified_tau = softvq_tau
        self._user_specified_entropy_weight = softvq_entropy_weight

        # PQ configuration
        self.use_pq = bool(use_pq)
        self.pq_num_subspaces = int(pq_num_subspaces) if use_pq else 1
        self.pq_level_mapping = pq_level_mapping if pq_level_mapping is not None else None

        # Dynamic tau adjustment based on avg_probs
        # Initialize tau to starting value (will be adjusted dynamically)
        self.softvq_tau = softvq_tau if softvq_tau is not None else 2.0
        self._last_avg_probs = None  # Track last batch's avg_probs for tau adjustment

        # Epoch-level summary tracking (one value per epoch)
        self.epoch_reco_losses = []
        self.epoch_vq_losses = []
        self.epoch_latent_l2_diffs = []
        self.epoch_lrs = []
        # RMSE tracking for monitoring learning progress
        self.epoch_rmse_values = []  # Store average RMSE per epoch

    # --------------------------------------------------------
    # Filesystem helpers: create log / checkpoint / metric dirs
    # --------------------------------------------------------
    def _create_dirs(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        if not os.path.exists(self.saved_model_dir):
            os.makedirs(self.saved_model_dir, exist_ok=True)
        if not os.path.exists(self.metric_dir):
            os.makedirs(self.metric_dir, exist_ok=True)

    # --------------------------------------------------------
    # LR scheduler factory: choose schedule type by name
    # --------------------------------------------------------
    def _create_scheduler(self, optimizer, total_steps):
        if self.scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.epochs)
        elif self.scheduler_type == "cosine_warmup":
            warmup_steps = int(total_steps * self.warmup_ratio)
            # Set min_lr = base_lr 50%, maintain sufficient learning rate for codebook fine-tuning
            # Adjusted for base_lr=1e-3: 50% = 5e-4 (higher minimum to prevent learning stagnation)
            min_lr = 1e-5
            return CosineAnnealingWarmupLR(optimizer, warmup_steps, total_steps, min_lr=min_lr)
        elif self.scheduler_type == "cosine_warmrestarts":
            # CosineWarmRestarts: T0=5% of total steps, T_mult=2, with warmup
            warmup_steps = int(total_steps * self.warmup_ratio)
            T_0 = int(total_steps * 0.05)  # T0 = 5% of total steps
            T_mult = 2
            eta_min = 5e-4 # minimum learning rate (50% of base_lr=1e-3)
            return CosineAnnealingWarmRestartsWithWarmup(optimizer, warmup_steps, T_0, T_mult=T_mult, eta_min=eta_min)
        elif self.scheduler_type == "warmup":
            warmup_steps = int(total_steps * self.warmup_ratio)
            return WarmupLR(optimizer, warmup_steps)
        elif self.scheduler_type == "step":
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
        elif self.scheduler_type == "exponential":
            return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
        else:
            raise ValueError(f"Unsupported scheduler type: {self.scheduler_type}")

    # --------------------------------------------------------
    # Wrapper: build scheduler once dataloader is known
    # --------------------------------------------------------
    def _setup_scheduler(self, optimizer, train_loader):
        total_steps = len(train_loader) * self.epochs
        return self._create_scheduler(optimizer, total_steps)

    # --------------------------------------------------------
    # Logger setup: console-only for testing, file + console for train
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # Dataloader worker seeding (per-process RNG control)
    # --------------------------------------------------------
    @staticmethod
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)

    # --------------------------------------------------------
    # Global reproducibility helper (not called by default)
    # --------------------------------------------------------
    def _set_seed(seed=42):
        sys.setrecursionlimit(100000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # --------------------------------------------------------
    # Core model builder: AuroraSmallWithVQ + SoftVQ adapter
    # - Optionally attaches a frozen teacher encoder for L_align
    # - Loads pretrained weights (official or user checkpoint)
    # - Freezes non-VQ modules for codebook-only training
    # --------------------------------------------------------
    def _load_model(self, log_flag, load_optimizer_state=False, load_weights=True):
        if self.mode == "testing":
            if log_flag: self.logger.info("Initializing Aurora model for inference.")

        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if log_flag: self.logger.info("Using Aurora backbone with SoftVQ quantizer (encoder -> SoftVQ -> backbone -> decoder).")

        align_teacher_model = None
        align_target_dim = None
        if self.align_use:
            try:
                align_teacher_model = Aurora(use_lora=False, autocast=False)
                align_teacher_model.load_checkpoint(self.align_teacher_repo, self.align_teacher_checkpoint)
                teacher_source = f"{self.align_teacher_repo}/{self.align_teacher_checkpoint}"
                align_teacher_model.eval()
                for param in align_teacher_model.parameters():
                    param.requires_grad = False
                align_target_dim = align_teacher_model.encoder.embed_dim
                if log_flag:
                    self.logger.info(f"[L_align] Loaded teacher encoder from {teacher_source} (embed_dim={align_target_dim})")
            except Exception as teacher_error:
                if log_flag:
                    self.logger.error(f"[L_align] Failed to load alignment teacher: {teacher_error}")
                raise

        self.align_teacher_model = align_teacher_model
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=0.0,
            use_lora=False,
            autocast=True,
            enable_align_loss=self.align_use,
            align_proj_dim=self.align_proj_dim,
            align_teacher_model=align_teacher_model,
            align_target_dim=align_target_dim,
        ).to('cpu')  # to CPU
        # Replace internal VQ by SoftVQAdapter or PressureLevelPQAdapter
        e_dim = self.model.encoder.embed_dim
        if self.use_pq:
            if log_flag:
                self.logger.info(f"Using Pressure Level PQ Adapter: {self.pq_num_subspaces} sub codebooks")
            self.model.aurora_vq = PressureLevelPQAdapter(
                n_e=self.codebook_size,
                e_dim=e_dim,
                num_subspaces=self.pq_num_subspaces,
                tau=self.softvq_tau,
                l2_norm=True,
                show_usage=self.softvq_show_usage,
                chunk_size_tokens=self.softvq_chunk_size_tokens,
                level_subcodebook_mapping=self.pq_level_mapping,
            )
            self.model.aurora_vq.chunk_size_tokens = self.softvq_chunk_size_tokens
        else:
            if log_flag:
                self.logger.info("Using single SoftVQ Adapter")
            self.model.aurora_vq = SoftVQAdapter(
                n_e=self.codebook_size,
                e_dim=e_dim,
                tau=self.softvq_tau,
                num_codebooks=self.softvq_num_codebooks,
                l2_norm=True,
                show_usage=self.softvq_show_usage,
            )
            self.model.aurora_vq.chunk_size_tokens = self.softvq_chunk_size_tokens

        # to GPU
        if load_weights and self.checkpoint_path:
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            torch.cuda.empty_cache()
            gc.collect()
        elif load_weights and self.mode != "testing" and self.checkpoint_path is None:
            self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        if self.mode != "testing":
            self._freeze_non_vq_modules(log_flag)

            self._count_params(log_flag)

        else: self.logger.info("Setting up model for inference")

        self.model.configure_activation_checkpointing()

        # Note: Optimizer/scheduler state loading is now handled in _load_checkpoint
        # This method only handles model architecture initialization

    # --------------------------------------------------------
    # PEFT model builder: AuroraSmallWithVQ + SoftVQ + LoRA/DoRA
    # - Keeps the full model trainable (not codebook-only)
    # - Intended for low-rank finetuning on top of Aurora+VQ
    # --------------------------------------------------------
    def load_model_peft(self, log_flag, load_optimizer_state=False):
        if log_flag: self.logger.info("Initializing Aurora model for PEFT fine-tuning.")

        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if log_flag: self.logger.info("Using Aurora backbone with SoftVQ quantizer for PEFT (encoder -> SoftVQ -> backbone -> decoder).")

        align_teacher_model = None
        align_target_dim = None
        if self.align_use:
            try:
                align_teacher_model = Aurora(use_lora=False, autocast=False)
                align_teacher_model.load_checkpoint(self.align_teacher_repo, self.align_teacher_checkpoint)
                teacher_source = f"{self.align_teacher_repo}/{self.align_teacher_checkpoint}"
                align_teacher_model.eval()
                for param in align_teacher_model.parameters():
                    param.requires_grad = False
                align_target_dim = align_teacher_model.encoder.embed_dim
                if log_flag:
                    self.logger.info(f"[L_align] Loaded teacher encoder from {teacher_source} (embed_dim={align_target_dim})")
            except Exception as teacher_error:
                if log_flag:
                    self.logger.error(f"[L_align] Failed to load alignment teacher: {teacher_error}")
                raise

        self.align_teacher_model = align_teacher_model
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=0.0,
            use_lora=False,
            autocast=True,
            enable_align_loss=self.align_use,
            align_proj_dim=self.align_proj_dim,
            align_teacher_model=align_teacher_model,
            align_target_dim=align_target_dim,
        )
        # Replace internal VQ by SoftVQAdapter
        e_dim = self.model.encoder.embed_dim
        self.model.aurora_vq = SoftVQAdapter(
            n_e=self.codebook_size,
            e_dim=e_dim,
            tau=self.softvq_tau,
            num_codebooks=self.softvq_num_codebooks,
            l2_norm=True,
            show_usage=self.softvq_show_usage,
        )
        self.model.aurora_vq.chunk_size_tokens = self.softvq_chunk_size_tokens

        if log_flag: self.logger.info("loading checkpoint model")
        if log_flag: self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        if log_flag: self.logger.info(f"Applying new LoRA with r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
        self.model = get_peft_model(self.model, self.peft_config)

        # Open all layers for training even with LoRA
        for param in self.model.parameters():
            param.requires_grad = True

        self.model.configure_activation_checkpointing()

        if self.mode != "testing":
            self._count_params(log_flag)

        # Note: Optimizer/scheduler state loading is now handled in _load_checkpoint_model
        # This method only handles model architecture initialization

    # --------------------------------------------------------
    # Checkpoint loader: model + optimizer + scaler + scheduler
    # - Shared by train / resume / testing modes
    # - Also restores running loss history and global_step
    # --------------------------------------------------------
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

            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if log_flag:
                self.logger.info("Loaded checkpoint with strict=False (some keys may be missing or unexpected, e.g., aurora_vq.*).")

            if hasattr(self, 'optimizer') and 'optimizer_state_dict' in checkpoint:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            # Note: GradScaler removed (using FP32), so skip scaler loading
            # if hasattr(self, 'scaler') and 'scaler_state_dict' in checkpoint:
            #     self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'epoch' in checkpoint:
                # Resume mode: continue from checkpoint's epoch (no +1)
                # Testing mode: start from checkpoint's epoch + 1 (for inference)
                if self.mode == "resume":
                    self.epoch = checkpoint['epoch']  # Resume from the same epoch
                else:
                    self.epoch = checkpoint['epoch'] + 1
            if hasattr(self, 'scheduler') and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if 'mean_training_losses' in checkpoint:
                self.mean_training_losses = checkpoint['mean_training_losses']
            if 'mean_validating_losses' in checkpoint:
                self.mean_validating_losses = checkpoint['mean_validating_losses']
            if 'global_step' in checkpoint:
                self.global_step = int(checkpoint['global_step'])
                if log_flag:
                    self.logger.info(f"Restored global_step: {self.global_step}")
            else:
                if hasattr(self, 'train_loader') and len(self.train_loader) > 0:
                    estimated_steps = int(self.epoch) * len(self.train_loader)
                    self.global_step = estimated_steps
                    if log_flag:
                        self.logger.warning(f"Checkpoint missing global_step, estimated from epoch: {self.global_step} (epoch {self.epoch} * {len(self.train_loader)} batches)")
                else:
                    if log_flag:
                        self.logger.warning(f"Checkpoint missing global_step and cannot estimate. Starting from global_step=0")

        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}")
            raise

    # --------------------------------------------------------
    # Parameter statistics: how many total/trainable/frozen params
    # --------------------------------------------------------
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

    # --------------------------------------------------------
    # RMSE metric aggregation over rollout steps and variables
    # Export format: each row is a variable's RMSE,
    # columns are VQ_OFF / VQ_ON, matching baseline CSV row structure.
    # --------------------------------------------------------
    def _metric_rmse(self, log_flag, vq_off_metrics=None):
        # Currently my_rmse_val returns "total RMSE accumulated over batch/time within one rollout step",
        # here we divide by test sample count to get average RMSE per sample.
        total_sample = len(self.test_dataset)

        # ---------------- VQ OFF ----------------
        metric_step_off = None
        if vq_off_metrics is not None and len(vq_off_metrics) > 0:
            step_idx = 0
            if (
                step_idx < len(vq_off_metrics)
                and vq_off_metrics[step_idx]
                and "my_rmse" in vq_off_metrics[step_idx]
            ):
                metric_step_off = {}
                for key in self.vars["surf_vars"]:
                    metric_step_off[key] = (
                        vq_off_metrics[step_idx]["my_rmse"]["surf_vars"][key].item()
                        / total_sample
                    )
                for key in self.vars["atmos_vars"]:
                    for idx, level in enumerate(self.atmos_levels):
                        metric_step_off[f"{key}_{level}"] = (
                            vq_off_metrics[step_idx]["my_rmse"]["atmos_vars"][key][
                                idx
                            ].item()
                            / total_sample
                        )

        # ---------------- VQ ON ----------------
        metric_step_on = {}
        step_idx = 0  # Use first rollout step
        if (
            step_idx < len(self.mean_metric_per_step_rmse)
            and self.mean_metric_per_step_rmse[step_idx]
            and "my_rmse" in self.mean_metric_per_step_rmse[step_idx]
        ):
            for key in self.vars["surf_vars"]:
                metric_step_on[key] = (
                    self.mean_metric_per_step_rmse[step_idx]["my_rmse"]["surf_vars"][
                        key
                    ].item()
                    / total_sample
                )
            for key in self.vars["atmos_vars"]:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step_on[f"{key}_{level}"] = (
                        self.mean_metric_per_step_rmse[step_idx]["my_rmse"][
                            "atmos_vars"
                        ][key][idx].item()
                        / total_sample
                    )
        else:
            if log_flag:
                self.logger.warning(
                    f"mean_metric_per_step_rmse[{step_idx}] is empty or missing 'my_rmse' key. Cannot generate VQ_ON metrics."
                )

        # ---------------- Build row-based DataFrame ----------------
        data_for_df = {}
        if metric_step_off is not None and len(metric_step_off) > 0:
            data_for_df["VQ_OFF"] = metric_step_off
        if len(metric_step_on) > 0:
            data_for_df["VQ_ON"] = metric_step_on

        if not data_for_df:
            if log_flag:
                self.logger.error("No valid metrics found. Cannot generate CSV file.")
            return

        # Each row is a variable (index), columns are VQ_OFF / VQ_ON (if available)
        df = pd.DataFrame(data_for_df)
        df.to_csv(self.metric_file_name_rmse)

        if log_flag:
            self.logger.info(f"RMSE metrics are saved at {self.metric_file_name_rmse}")
            self.logger.info(
                f"CSV format: rows=variables, columns={list(data_for_df.keys())}"
            )

    # --------------------------------------------------------
    # Convenience wrapper to export RMSE metrics as CSV
    # --------------------------------------------------------
    def _generate_csv(self, log_flag, vq_off_metrics=None):
        self._metric_rmse(log_flag, vq_off_metrics=vq_off_metrics)

    # --------------------------------------------------------
    # External codebook loader (K-means) for SoftVQ
    # - Handles resizing / padding / truncation and hybrid init
    # --------------------------------------------------------
    def _load_codebook(self, log_flag):
        if not self.kmeans_path:
            if log_flag: self.logger.info("No external codebook provided. Using random initialization for VQ codebook.")
            return

        # k-means codebook
        if self.kmeans_path:
            try:
                # load k-means .npy
                kmeans = np.load(self.kmeans_path)

                # Check if using PQ adapter
                if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'sub_codebooks'):
                    # PQ adapter: load codebook for each sub codebook
                    if log_flag:
                        self.logger.info(f"[PQ K-means Init] Loading codebook for {len(self.model.aurora_vq.sub_codebooks)} sub codebooks")

                    # For PQ, we can either:
                    # 1. Load a single codebook and split it across sub codebooks
                    # 2. Load separate codebooks for each sub codebook (future enhancement)
                    # For now, we'll split the single codebook
                    e_dim = self.model.aurora_vq.e_dim
                    num_subspaces = self.model.aurora_vq.num_subspaces

                    # Reshape k-means to match sub codebook dimensions
                    if kmeans.shape[1] == e_dim:
                        # Split the full-dimensional codebook into sub codebooks
                        # 使用預先計算的子空間維度（支持不均勻分割）
                        for sub_idx, sub_codebook in enumerate(self.model.aurora_vq.sub_codebooks):
                            start_dim = self.model.aurora_vq.sub_dim_starts[sub_idx]
                            end_dim = self.model.aurora_vq.sub_dim_ends[sub_idx]
                            kmeans_sub = kmeans[:, start_dim:end_dim]  # (n_e, sub_dim)

                            emb = sub_codebook.embedding
                            # 使用實際的子空間維度（支持不均勻分割）
                            actual_sub_dim = self.model.aurora_vq.sub_dims[sub_idx]
                            expected_shape = (self.codebook_size, actual_sub_dim)

                            # Resize if needed
                            if kmeans_sub.shape != expected_shape:
                                if kmeans_sub.shape[0] < self.codebook_size:
                                    repeat_times = self.codebook_size // kmeans_sub.shape[0]
                                    remainder = self.codebook_size % kmeans_sub.shape[0]
                                    kmeans_sub = np.tile(kmeans_sub, (repeat_times, 1))
                                    if remainder > 0:
                                        kmeans_sub = np.vstack([kmeans_sub, kmeans_sub[:remainder]])
                                else:
                                    kmeans_sub = kmeans_sub[:self.codebook_size]

                            # Initialize sub codebook
                            with torch.no_grad():
                                kmeans_tensor = torch.from_numpy(kmeans_sub).float().to(emb.device)
                                if emb.dim() == 3:
                                    kmeans_tensor = kmeans_tensor.unsqueeze(0)

                                if getattr(sub_codebook, 'l2_norm', False):
                                    kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)

                                sub_codebook.embedding.data.copy_(kmeans_tensor)

                        if log_flag:
                            self.logger.info(f"[PQ K-means Init] Successfully loaded and split codebook into {num_subspaces} sub codebooks")
                    else:
                        if log_flag:
                            self.logger.warning(f"[PQ K-means Init] K-means shape {kmeans.shape} doesn't match expected full dimension {e_dim}")
                    return

                # Original single codebook loading
                if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                    softvq_embedding = self.model.aurora_vq.softvq.embedding
                    if softvq_embedding.dim() == 3:
                        # SoftVQ: [num_codebooks, n_e, e_dim] -> [n_e, e_dim] for num_codebooks=1
                        expected_shape = (self.codebook_size, softvq_embedding.shape[-1])
                    else:
                        expected_shape = (self.codebook_size, softvq_embedding.shape[-1])

                    if kmeans.shape != expected_shape:
                        if log_flag:
                            self.logger.warning(f"[K-means Init] Shape mismatch: {kmeans.shape} vs {expected_shape}")
                            self.logger.warning("[K-means Init] Resizing k-means codebook to match model...")

                        if kmeans.shape[0] != self.codebook_size:
                            if kmeans.shape[0] < self.codebook_size:
                                repeat_times = self.codebook_size // kmeans.shape[0]
                                remainder = self.codebook_size % kmeans.shape[0]
                                kmeans = np.tile(kmeans, (repeat_times, 1))
                                if remainder > 0:
                                    kmeans = np.vstack([kmeans, kmeans[:remainder]])
                                if log_flag: self.logger.info(f"[K-means Init] Repeated codebook entries: {repeat_times}x + {remainder} remainder")
                            else:
                                kmeans = kmeans[:self.codebook_size]
                                if log_flag: self.logger.info(f"[K-means Init] Truncated codebook to size: {self.codebook_size}")

                        # adjust embedding shape
                        if kmeans.shape[1] != expected_shape[1]:
                            if kmeans.shape[1] < expected_shape[1]:
                                # filla zeros
                                padding = np.zeros((kmeans.shape[0], expected_shape[1] - kmeans.shape[1]))
                                kmeans = np.hstack([kmeans, padding])
                                if log_flag: self.logger.info(f"[K-means Init] Padded embedding dimension: {kmeans.shape[1]} -> {expected_shape[1]}")
                            else:
                                kmeans= kmeans[:, :expected_shape[1]]
                                if log_flag: self.logger.info(f"[K-means Init] Truncated embedding dimension: {kmeans.shape[1]} -> {expected_shape[1]}")

                    # Hybrid Init: hybrid_init_ratio represents the ratio of random initialization
                    # 0.0 = 100% K-means (0% random), 1.0 = 0% K-means (100% random), 0.5 = 50% K-means + 50% random
                    random_ratio = self.hybrid_init_ratio
                    kmeans_ratio = 1.0 - random_ratio
                    use_hybrid = random_ratio > 0.0 and random_ratio < 1.0

                    if use_hybrid and log_flag:
                        self.logger.info(f"[Hybrid Init] Using {kmeans_ratio*100:.1f}% K-means + {random_ratio*100:.1f}% Random initialization")
                    elif random_ratio == 0.0 and log_flag:
                        self.logger.info(f"[Hybrid Init] Using 100% K-means initialization (0% random)")
                    elif random_ratio == 1.0 and log_flag:
                        self.logger.info(f"[Hybrid Init] Using 100% Random initialization (0% K-means)")

                    # put k-means codebook into model (with hybrid init if enabled)
                    with torch.no_grad():
                        if softvq_embedding.dim() == 3:
                            kmeans_tensor = torch.from_numpy(kmeans).float()
                            if softvq_embedding.shape[0] == 1:  # num_codebooks=1
                                # [n_e, e_dim] -> [1, n_e, e_dim]
                                kmeans_tensor = kmeans_tensor.unsqueeze(0)

                            kmeans_tensor = kmeans_tensor.to(softvq_embedding.device)

                            # Hybrid init: randomly select which entries to keep from k-means
                            # If random_ratio = 0.0: keep all k-means (n_keep = n_e, replace_indices = empty)
                            # If random_ratio = 1.0: keep no k-means (n_keep = 0, all random)
                            # If random_ratio = 0.5: keep 50% k-means, 50% random
                            if random_ratio < 1.0:  # If not 100% random, we need k-means
                                n_e = kmeans_tensor.shape[-2] if kmeans_tensor.dim() == 3 else kmeans_tensor.shape[0]
                                n_keep = int(n_e * kmeans_ratio)  # Number of entries to keep from k-means

                                if random_ratio > 0.0:  # Hybrid mode: need to replace some entries
                                    # Randomly select indices to keep from k-means
                                    indices = torch.randperm(n_e, device=kmeans_tensor.device)
                                    keep_indices = indices[:n_keep]
                                    replace_indices = indices[n_keep:]
                                else:
                                    # 100% k-means: keep all indices, no replacement needed
                                    keep_indices = torch.arange(n_e, device=kmeans_tensor.device)
                                    replace_indices = torch.empty(0, dtype=torch.long, device=kmeans_tensor.device)

                                # Initialize replacement entries randomly (if any)
                                if len(replace_indices) > 0:
                                    if kmeans_tensor.dim() == 3:
                                        # [num_codebooks, n_e, e_dim]
                                        e_dim = kmeans_tensor.shape[-1]
                                        if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                            # For L2 norm: use Xavier uniform and normalize
                                            random_init = torch.empty_like(kmeans_tensor[:, replace_indices, :])
                                            torch.nn.init.xavier_uniform_(random_init, gain=1.0)
                                            random_init = F.normalize(random_init, p=2, dim=-1)
                                        else:
                                            # For non-L2 norm: use Xavier uniform with larger gain
                                            random_init = torch.empty_like(kmeans_tensor[:, replace_indices, :])
                                            torch.nn.init.xavier_uniform_(random_init, gain=10.0)

                                        kmeans_tensor[:, replace_indices, :] = random_init
                                    else:
                                        # [n_e, e_dim]
                                        e_dim = kmeans_tensor.shape[-1]
                                        if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                            random_init = torch.empty_like(kmeans_tensor[replace_indices, :])
                                            torch.nn.init.xavier_uniform_(random_init, gain=1.0)
                                            random_init = F.normalize(random_init, p=2, dim=-1)
                                        else:
                                            random_init = torch.empty_like(kmeans_tensor[replace_indices, :])
                                            torch.nn.init.xavier_uniform_(random_init, gain=10.0)

                                        kmeans_tensor[replace_indices, :] = random_init

                                    if log_flag:
                                        self.logger.info(f"[Hybrid Init] Kept {n_keep}/{n_e} entries from K-means, randomly initialized {len(replace_indices)} entries")
                            else:
                                # 100% random: initialize all entries randomly
                                n_e = kmeans_tensor.shape[-2] if kmeans_tensor.dim() == 3 else kmeans_tensor.shape[0]
                                if kmeans_tensor.dim() == 3:
                                    if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                        torch.nn.init.xavier_uniform_(kmeans_tensor, gain=1.0)
                                        kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)
                                    else:
                                        torch.nn.init.xavier_uniform_(kmeans_tensor, gain=10.0)
                                else:
                                    if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                        torch.nn.init.xavier_uniform_(kmeans_tensor, gain=1.0)
                                        kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)
                                    else:
                                        torch.nn.init.xavier_uniform_(kmeans_tensor, gain=10.0)
                                if log_flag:
                                    self.logger.info(f"[Hybrid Init] Randomly initialized all {n_e} entries (0% K-means)")

                            if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)
                            else:
                                kmeans_tensor = kmeans_tensor * 100.0

                            self.model.aurora_vq.softvq.embedding.data.copy_(kmeans_tensor)
                        else:
                            kmeans_tensor = torch.from_numpy(kmeans).float().to(softvq_embedding.device)

                            # Hybrid init for 2D tensor
                            if random_ratio < 1.0:  # If not 100% random
                                n_e = kmeans_tensor.shape[0]
                                n_keep = int(n_e * kmeans_ratio)  # Number of entries to keep from k-means

                                if random_ratio > 0.0:  # Hybrid mode
                                    indices = torch.randperm(n_e, device=kmeans_tensor.device)
                                    keep_indices = indices[:n_keep]
                                    replace_indices = indices[n_keep:]

                                    e_dim = kmeans_tensor.shape[-1]
                                    if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                        random_init = torch.empty_like(kmeans_tensor[replace_indices, :])
                                        torch.nn.init.xavier_uniform_(random_init, gain=1.0)
                                        random_init = F.normalize(random_init, p=2, dim=-1)
                                    else:
                                        random_init = torch.empty_like(kmeans_tensor[replace_indices, :])
                                        torch.nn.init.xavier_uniform_(random_init, gain=10.0)

                                    kmeans_tensor[replace_indices, :] = random_init

                                    if log_flag:
                                        self.logger.info(f"[Hybrid Init] Kept {n_keep}/{n_e} entries from K-means, randomly initialized {len(replace_indices)} entries")
                                # else: 100% k-means, no replacement needed
                            else:
                                # 100% random: initialize all entries randomly
                                n_e = kmeans_tensor.shape[0]
                                if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                    torch.nn.init.xavier_uniform_(kmeans_tensor, gain=1.0)
                                    kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)
                                else:
                                    torch.nn.init.xavier_uniform_(kmeans_tensor, gain=10.0)
                                if log_flag:
                                    self.logger.info(f"[Hybrid Init] Randomly initialized all {n_e} entries (0% K-means)")

                            if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                                kmeans_tensor = F.normalize(kmeans_tensor, p=2, dim=-1)
                            else:
                                kmeans_tensor = kmeans_tensor * 100.0

                            self.model.aurora_vq.softvq.embedding.data.copy_(kmeans_tensor)

                    if log_flag:
                        if random_ratio == 0.0:
                            init_type = "K-means Init"
                        elif random_ratio == 1.0:
                            init_type = "Random Init"
                        else:
                            init_type = "Hybrid Init"
                        self.logger.info(f"[{init_type}] Successfully loaded codebook with shape: {kmeans.shape}")

                    return

            except Exception as e:
                if log_flag: self.logger.error(f"[K-means Init] Failed to load k-means codebook: {e}")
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
            # Note: GradScaler removed (using FP32), so skip scaler loading
            # if 'scaler_state_dict' in checkpoint:
            #     self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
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

    # --------------------------------------------------------
    # Main orchestration entry point:
    # - Sets up logger, device/GPU, model, optimizer, dataloaders
    # - Chooses training / testing / resume behavior based on mode
    # - Drives high-level epoch/batch loops and evaluation hooks
    # --------------------------------------------------------
    def main_process(self):
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self.logger = self._setup_logger()
        log_flag = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if log_flag: self.logger.info(f"device: {self.device}")
        torch.cuda.empty_cache()
        gc.collect()

        if log_flag: self.logger.info("Using FP32 training")

        # GPU
        if torch.cuda.is_available():
            # TF32 (Ampere+)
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

        if self.mode!="testing" and self.mode!="resume":
            if log_flag: self.logger.info("Using codebook-only training mode")
            self._load_model(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            # LoRA merge and freeze (only if LoRA checkpoint provided)
            if self.lora_checkpoint_path is not None:
                self._merge_lora_and_freeze(log_flag)

            # load k-means codebook
            if self.kmeans_path is not None:
                self._load_codebook(log_flag)

            # init counters for EMA/dead codes (after model & codebook ready)
            self._init_codebook_trackers()

            # setup optimizer: only for trainable parameters like VQ / pre_proj / pre_ln / align_projection
            vq_params = [p for n, p in self.model.named_parameters()
                         if p.requires_grad and ("aurora_vq" in n or "align_projection" in n)]

            param_groups = []
            if vq_params:
                param_groups.append({
                    'params': vq_params,
                    'lr': self.lr_codebook,
                    'weight_decay': self.weight_decay_codebook
                })

            beta2 = self.adam_beta2 if self.adam_beta2 is not None else 0.95
            self.optimizer = torch.optim.AdamW(param_groups, betas=(0.9, beta2))

            if log_flag and self.align_use:
                align_params = [n for n, p in self.model.named_parameters() if "align_projection" in n and p.requires_grad]
                if align_params:
                    self.logger.info(f"[L_align] Alignment projection parameters: {len(align_params)} trainable layers")
                    for param_name in align_params[:3]:  # Show first 3
                        self.logger.info(f"  - {param_name}")
                    if len(align_params) > 3:
                        self.logger.info(f"  ... and {len(align_params) - 3} more")

            # Dataset setup
            self.train_dataset = Global_ERA5_month(split='train', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            self.val_dataset   = Global_ERA5_month(split='val', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

            # Dataloader dynamic optimization
            try:
                torch.multiprocessing.set_start_method('forkserver', force=True)
                tud.set_sharing_strategy('file_system')
            except Exception:
                pass
            cpu_cnt = os.cpu_count() or 4
            optim_workers = max(0, min(self.num_workers, max(1, cpu_cnt - 0)))
            use_persistent = bool(optim_workers > 2)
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
            # SoftVQ: uses entropy as quantization loss; weight controlled by softvq_entropy_weight
            # L_align: semantic alignment loss, weight controlled by align_weight
            # Commit loss: 對於 SoftVQ，commit loss 的作用較弱（因為是 soft quantization）
            # 當前設計：比較 z_proj（投影後）vs z_q（量化後），而非 encoder 原始輸出
            # 這樣可以讓 pre_proj 和 codebook 協同優化，但無法直接約束 encoder 輸出
            commit_weight = 0.25
            self.criterion = AuroraVQLoss(
                reco_weight=self.reco_weight,
                vq_weight=self.softvq_entropy_weight,
                align_weight=self.align_weight if self.align_use else 0.0,
                commit_weight=commit_weight
            )
            if log_flag:
                self.logger.info(f"Commit loss weight: {commit_weight} (compares z_proj vs z_q, not encoder output)")

            if log_flag: self.logger.info(f"Using scheduler: {self.scheduler_type}")
            if log_flag: self.logger.info(f"Codebook LR: {self.lr_codebook}")

            # Quick VQ sanity at training start (finetune mode)
            try:
                if hasattr(self.model, 'aurora_vq'):
                    if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                        # PQ adapter: sum all sub codebook sizes
                        codebook_size = sum(
                            codebook.embedding.shape[0] if codebook.embedding.dim() == 2
                            else codebook.embedding.shape[1]
                            for codebook in self.model.aurora_vq.sub_codebooks
                            if hasattr(codebook, 'embedding')
                        )
                    elif hasattr(self.model.aurora_vq, 'softvq'):
                        cb = self.model.aurora_vq.softvq.embedding
                        if cb.dim() == 3:
                            codebook_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                        else:
                            codebook_size = int(cb.shape[0])
                    else:
                        codebook_size = self.codebook_size
                else:
                    codebook_size = self.codebook_size
                sample_batch = next(iter(self.train_loader))
                current_times = [datetime.strptime(t, '%Y%m%d%H') for t in sample_batch[0]["time"]]
                static_vars = {k: sample_batch[0]["static_vars"][k][0] for k in self.vars["static_vars"]}
                lat = sample_batch[0]["lat"][0]
                lon = sample_batch[0]["lon"][0]
                self.atmos_levels = tuple(int(level) for level in sample_batch[0]["atmos_levels"][0])
                input_batch = Batch(
                    surf_vars=sample_batch[0]["surf_vars"],
                    static_vars=static_vars,
                    atmos_vars=sample_batch[0]["atmos_vars"],
                    metadata=Metadata(
                        lat=lat,
                        lon=lon,
                        time=current_times,
                        atmos_levels=self.atmos_levels,
                    )
                ).to(self.device)
                used = 0
                vq_loss_init = None
                reco_loss_init = None
                perplexity_init = None
                pred_init = None
                vq_loss_t = None
                vq_stats = None
                label_batch = None
                label_norm_init = None
                # forward & metrics
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float32):
                    out = self.model.forward(input_batch, leadtime=self.leadtime)
                if isinstance(out, tuple) and len(out) == 3:
                    pred_init, vq_loss_t, vq_stats = out
                    # coverage: unique codes used in first forward / total codebook size
                    indices_tensor = None
                    if isinstance(vq_stats, dict):
                        for key in ['min_encoding_indices', 'indices', 'used_indices']:
                            if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                                indices_tensor = vq_stats[key]
                                break
                    if indices_tensor is not None:
                        used = len(set(indices_tensor.detach().to('cpu').reshape(-1).tolist()))
                    # compute reco/vq loss (no_grad)
                    label_init = sample_batch[1][0] if isinstance(sample_batch[1], list) else sample_batch[1]
                    predict_times = [datetime.strptime(t, '%Y%m%d%H') for t in label_init["time"]]
                    label_batch = Batch(
                        surf_vars=label_init["surf_vars"],
                        static_vars=static_vars,
                        atmos_vars=label_init["atmos_vars"],
                        metadata=Metadata(
                            lat=lat,
                            lon=lon,
                            time=predict_times,
                            atmos_levels=self.atmos_levels,
                        )
                    ).to(self.device)
                    with torch.inference_mode():
                        label_norm_init = label_batch.normalise(surf_stats=self.model.surf_stats)
                        _, loss_dict_init = self.criterion(pred_init, label_norm_init, vq_loss_t, vq_stats)
                        vq_loss_init = float(loss_dict_init.get('vq_loss', 0.0))
                        reco_loss_init = float(loss_dict_init.get('reco_loss', 0.0))
                    perplexity_init = self._perplexity_from_stats(vq_stats)

                    # Check for pressure level information in vq_stats (for PQ adapter)
                    if isinstance(vq_stats, dict) and self.use_pq:
                        if 'level_wise_indices' in vq_stats and isinstance(vq_stats['level_wise_indices'], dict):
                            level_names = list(vq_stats['level_wise_indices'].keys())
                            self.logger.info(f"[Init] Pressure levels detected in data: {level_names}")

                            # Check if both surface and upper levels are present
                            has_surface = 'surface' in level_names
                            has_upper_levels = any(level != 'surface' for level in level_names)

                            if has_surface and not has_upper_levels:
                                self.logger.warning(
                                    f"[Init Warning] Only surface level detected! "
                                    f"This means only sub-codebook 0 (0-4095) will be used. "
                                    f"Sub-codebook 1 (4096-8191) will remain unused."
                                )
                            elif not has_surface and has_upper_levels:
                                self.logger.warning(
                                    f"[Init Warning] Only upper levels detected, no surface level! "
                                    f"This means only sub-codebook 1 (4096-8191) will be used. "
                                    f"Sub-codebook 0 (0-4095) will remain unused."
                                )
                            elif has_surface and has_upper_levels:
                                self.logger.info(
                                    f"[Init] Both surface and upper levels detected. "
                                    f"Expected to use both sub-codebooks: 0 (0-4095) and 1 (4096-8191)"
                                )

                        # Check all_subcodebook_indices_flat for initial index range
                        if 'all_subcodebook_indices_flat' in vq_stats and isinstance(vq_stats['all_subcodebook_indices_flat'], torch.Tensor):
                            indices_flat = vq_stats['all_subcodebook_indices_flat']
                            if indices_flat.numel() > 0:
                                min_idx = int(indices_flat.min().item())
                                max_idx = int(indices_flat.max().item())
                                in_range_0 = int(((indices_flat >= 0) & (indices_flat < 4096)).sum().item())
                                in_range_1 = int(((indices_flat >= 4096) & (indices_flat < 8192)).sum().item())
                                self.logger.info(
                                    f"[Init] Index range: [{min_idx}, {max_idx}], "
                                    f"Sub-codebook 0 (0-4095): {in_range_0} indices, "
                                    f"Sub-codebook 1 (4096-8191): {in_range_1} indices"
                                )

                coverage_pct = (used / max(1, codebook_size)) * 100.0
                if vq_loss_init is not None and reco_loss_init is not None:
                    if perplexity_init is not None:
                        self.logger.info(f"[Init] Used Codes={used}/{codebook_size} ({coverage_pct:.2f}%), Reco Loss={reco_loss_init:.3f}, VQ Loss={vq_loss_init:.3f}, Perplexity={perplexity_init:.2f}")
                    else:
                        self.logger.info(f"[Init] Used Codes={used}/{codebook_size} ({coverage_pct:.2f}%), Reco Loss={reco_loss_init:.3f}, VQ Loss={vq_loss_init:.3f}")
                else:
                    if perplexity_init is not None:
                        self.logger.info(f"[Init] Used Codes={used}/{codebook_size} ({coverage_pct:.2f}%), Perplexity={perplexity_init:.2f}")
                    else:
                        self.logger.info(f"[Init] Used Codes={used}/{codebook_size} ({coverage_pct:.2f}%)")
                # explicit cleanup to avoid lingering GPU tensors
                del sample_batch, input_batch, out, pred_init, vq_loss_t, vq_stats, label_batch, label_norm_init
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                gc.collect()
            except Exception as e:
                if log_flag: self.logger.warning(f"[Init] Failed to compute codebook coverage: {e}")

            for epoch in range(self.epochs):
                self.epoch = epoch
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} start")
                self.train_epoch()
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} finished")
                self.mean_training_losses.append(self.global_train_loss)
                if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")

                # Compute lightweight RMSE for monitoring
                if log_flag: self.logger.info(f"Computing lightweight RMSE for epoch {self.epoch+1}...")
                epoch_rmse = self._compute_lightweight_rmse(max_batches=10)
                if epoch_rmse is not None:
                    self.epoch_rmse_values.append(epoch_rmse)
                    # Monitor RMSE change rate
                    self._monitor_rmse_change_rate(log_flag=True)
                else:
                    if log_flag: self.logger.warning(f"Failed to compute RMSE for epoch {self.epoch+1}")

                self.save_model_checkpoint(log_flag)

                # Write epoch-level summary after each epoch (to avoid data loss on interruption)
                # This writes all completed epochs' data, so even if training is interrupted,
                # we can still recover the data from completed epochs
                self._write_epoch_summary(log_flag)

                # Check for early stopping (including codebook collapse detection)
                # Get vq_stats from the last batch for collapse detection
                try:
                    # Get the last vq_stats from train_epoch (stored in last_train_vq_aggregate)
                    vq_stats_for_check = None
                    if hasattr(self, 'last_train_vq_aggregate') and self.last_train_vq_aggregate:
                        # Create a minimal vq_stats dict from aggregate data
                        vq_stats_for_check = {
                            'perplexity': self.last_train_vq_aggregate.get('perplexity', None),
                            'vq_loss': self.last_train_vq_aggregate.get('vq_loss', None),
                        }

                    should_stop, reason = self._should_early_stop(vq_stats=vq_stats_for_check)
                    if should_stop:
                        if log_flag:
                            self.logger.error(f"[Early Stop] {reason}")
                            self.logger.error("Stopping training to prevent further degradation.")
                        break  # Exit training loop
                except Exception as e:
                    if log_flag:
                        self.logger.warning(f"Failed to check early stopping: {e}")

        # elif self.mode == "resume":
        #     # Resume training mode: continue training from checkpoint
        #     if not self.checkpoint_path:
        #         raise ValueError("Resume mode requires --checkpoint_path to be specified")

        #     if log_flag: self.logger.info(f"=== Resume Training Mode ===")
        #     if log_flag: self.logger.info(f"Loading checkpoint from: {self.checkpoint_path}")

        #     # 1. Load model architecture (don't load weights, will load from checkpoint)
        #     if log_flag: self.logger.info("Using codebook-only training mode")
        #     self._load_model(log_flag, load_optimizer_state=False, load_weights=False)

        #     self.model = self.model.to(self.device)

        #     # 2. LoRA merge and freeze (only if LoRA checkpoint provided)
        #     if self.lora_checkpoint_path is not None:
        #         self._merge_lora_and_freeze(log_flag)

        #     # 3. Setup optimizer and scheduler (must setup before loading state)
        #     # Include VQ-related parameters and alignment projection
        #     vq_params = [p for n, p in self.model.named_parameters() if p.requires_grad and ("aurora_vq" in n or "align_projection" in n)]
        #     param_groups = []
        #     if len(vq_params) > 0:
        #         param_groups.append({'params': vq_params, 'lr': self.lr_codebook, 'weight_decay': self.weight_decay_codebook})
        #     beta2 = self.adam_beta2 if self.adam_beta2 is not None else 0.95
        #     self.optimizer = torch.optim.AdamW(param_groups, betas=(0.9, beta2))

        #     # Dataset setup
        #     self.train_dataset = Global_ERA5_month(split='train', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

        #     # Dataloader dynamic optimization
        #     try:
        #         torch.multiprocessing.set_start_method('forkserver', force=True)
        #         tud.set_sharing_strategy('file_system')
        #     except Exception:
        #         pass
        #     cpu_cnt = os.cpu_count() or 4
        #     optim_workers = max(0, min(self.num_workers, max(1, cpu_cnt - 2)))
        #     use_persistent = bool(optim_workers > 0)
        #     prefetch = 1 if optim_workers > 0 else None

        #     self.train_loader = DataLoader(
        #         self.train_dataset,
        #         batch_size=self.batch_size,
        #         shuffle=True,
        #         pin_memory=False,
        #         num_workers=optim_workers,
        #         worker_init_fn=self.worker_init_fn,
        #         persistent_workers=use_persistent,
        #         prefetch_factor=prefetch,
        #         drop_last=True,
        #         multiprocessing_context='forkserver' if optim_workers > 0 else None,
        #     )

        #     # Setup scheduler
        #     self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)

        #     # Setup criterion
        #     self.criterion = AuroraVQLoss(
        #         reco_weight=self.reco_weight,
        #         vq_weight=self.softvq_entropy_weight,
        #         align_weight=self.align_weight if self.align_use else 0.0
        #     )

        #     # 4. Load checkpoint (including model weights, optimizer state, scheduler state, etc.)
        #     self._load_checkpoint(log_flag)

        #     # 4.5. If checkpoint missing global_step, estimate from epoch and train_loader
        #     if self.global_step == 0 and hasattr(self, 'train_loader') and len(self.train_loader) > 0:
        #         estimated_steps = int(self.epoch) * len(self.train_loader)
        #         self.global_step = estimated_steps
        #         if log_flag:
        #             self.logger.warning(f"Checkpoint missing global_step, estimated from epoch: {self.global_step} (epoch {self.epoch} * {len(self.train_loader)} batches)")

        #     # 5. Update SoftVQ parameters (ensure CLI parameters take effect)
        #     self._update_softvq_params(log_flag=True)

        #     # 6. Update criterion's vq_weight (ensure CLI parameters take effect)
        #     if hasattr(self, 'criterion') and hasattr(self.criterion, 'vq_weight'):
        #         self.criterion.vq_weight = self.softvq_entropy_weight

        #     # 7. Initialize codebook trackers (after loading checkpoint)
        #     self._init_codebook_trackers()

        #     # 7.5. For step-based schedulers, need to manually set correct step count
        #     # Especially cosine_warmrestarts, it needs to know current step
        #     if hasattr(self, 'scheduler') and self.scheduler is not None:
        #         if self.scheduler_type == "cosine_warmrestarts":
        #             # CosineWarmRestartsWithWarmup needs manual last_epoch setting
        #             # But since it uses last_epoch internally, we need to ensure it's correct
        #             # Actually scheduler.load_state_dict should have already restored state
        #             if log_flag:
        #                 self.logger.info(f"Scheduler state restored. Current scheduler step: {self.scheduler.last_epoch if hasattr(self.scheduler, 'last_epoch') else 'N/A'}")
        #         elif hasattr(self.scheduler, 'last_epoch'):
        #             if log_flag:
        #                 self.logger.info(f"Scheduler state restored. Current scheduler step: {self.scheduler.last_epoch}")

        #     if log_flag:
        #         self.logger.info(f"Resumed from epoch {self.epoch}, global_step: {self.global_step}")
        #         self.logger.info(f"Previous training losses: {self.mean_training_losses[-5:] if len(self.mean_training_losses) > 0 else 'N/A'}")
        #         self.logger.info(f"SoftVQ Parameters: tau={self.softvq_tau}, entropy_weight={self.softvq_entropy_weight}")
        #         if self.align_use:
        #             self.logger.info(f"Total Loss (SoftVQ+L_align) = {self.reco_weight} * reco_loss + {self.softvq_entropy_weight} * entropy_loss + {self.align_weight} * align_loss (tau:{self.softvq_tau})")
        #         else:
        #             self.logger.info(f"Total Loss (SoftVQ) = {self.reco_weight} * reco_loss + {self.softvq_entropy_weight} * entropy_loss (tau:{self.softvq_tau})")
        #         self.logger.info(f"Using scheduler: {self.scheduler_type}")
        #         self.logger.info(f"Codebook LR: {self.lr_codebook}")
        #         if self.enable_dynamic_weights:
        #             self.logger.info(f"Dynamic weights enabled: Will respect user-specified parameters (tau, entropy_weight)")
        #         else:
        #             self.logger.info(f"Dynamic weights disabled: Using fixed parameters from CLI")

        #     # 6. Continue training from checkpoint's epoch
        #     start_epoch = self.epoch
        #     for epoch in range(start_epoch, self.epochs):
        #         self.epoch = epoch
        #         if log_flag: self.logger.info(f"Training Epoch {self.epoch+1}/{self.epochs} start (Resumed)")
        #         self.train_epoch()
        #         if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} finished")
        #         self.mean_training_losses.append(self.global_train_loss)
        #         if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
        #         self.save_model_checkpoint(log_flag)

        #         # Add epoch summary and analysis
        #         if self.enable_monitoring:
        #             self._log_epoch_summary()

        #         # Epoch-based schedulers (cosine, step, exponential) should be called per epoch
        #         # Warmup schedulers (cosine_warmup, warmup, cosine_warmrestarts) are called per batch in train_epoch()
        #         if self.scheduler is not None and self.scheduler_type not in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
        #             self.scheduler.step()

        #     print("Training Done.")

        if self.mode == "testing":
            if self.checkpoint_path:
                if log_flag: self.logger.info("Loading model for inference")
                self._load_model(log_flag, load_optimizer_state=False, load_weights=False)

                # Load checkpoint weights
                self._load_checkpoint(log_flag)
            else:
                if log_flag: self.logger.info("Using official pretrained weights for testing")
                self._load_model(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            # Load codebook: priority: kmeans_path > checkpoint codebook
            # This allows fair comparison: same model weights (LoRA merged) + different codebooks (trained vs k-means)
            if self.kmeans_path is not None:
                if log_flag: self.logger.info("Loading k-means codebook for comparison experiment")
                if log_flag: self.logger.info("Note: Using k-means codebook with same model weights for fair comparison")
                self._load_codebook(log_flag)
            elif self.checkpoint_path is not None:
                if log_flag: self.logger.info("Using codebook from checkpoint (no external codebook provided)")
            else:
                if log_flag: self.logger.info("No codebook provided, using random initialization")

            self.test_dataset  = Global_ERA5_month(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            self.test_loader = DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                pin_memory=True,
                num_workers=optim_workers if 'optim_workers' in locals() else self.num_workers,
                persistent_workers=use_persistent if 'use_persistent' in locals() else False,
                prefetch_factor=prefetch if 'prefetch' in locals() else 1,
                drop_last=True,
                multiprocessing_context='forkserver' if ('optim_workers' in locals() and optim_workers>0) else None,
            )

            if log_flag: self.logger.info("start testing")
            # test_epoch will return vq_off_metrics (if available)
            vq_off_metrics = self.test_epoch()
            if log_flag: self.logger.info("===testing compelete===")
            if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
            if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")
            self._generate_csv(log_flag, vq_off_metrics=vq_off_metrics)

    # --------------------------------------------------------
    # Checkpoint saver:
    # Persist model/optimizer/scheduler state, losses and global_step
    # so that training can be resumed and metrics analysed offline.
    # --------------------------------------------------------
    def save_model_checkpoint(self, log_flag):
        saved_model_name = os.path.join(self.saved_model_dir, f"{self.file_prefix}_{self.epoch+1}.pth")
        epoch = int(self.epoch)
        mean_training_losses = [float(loss) for loss in self.mean_training_losses]
        mean_validating_losses = [float(loss) for loss in self.mean_validating_losses]
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            # Note: GradScaler removed (using FP32), so skip scaler saving
            # 'scaler_state_dict': self.scaler.state_dict(),
            'epoch': epoch,
            'scheduler_state_dict': self.scheduler.state_dict(),
            'mean_training_losses': mean_training_losses,
            'mean_validating_losses': mean_validating_losses,
            'global_step': int(self.global_step),  # Save global_step for resume
        }
        torch.save(checkpoint, saved_model_name)
        if log_flag: self.logger.info(f"save model as {saved_model_name}")

    # --------------------------------------------------------
    # Training loop (single epoch):
    # Iterates over train_loader, builds Aurora Batch objects,
    # computes reconstruction/VQ/align losses, updates optimizer,
    # tracks codebook coverage and logs aggregate statistics.
    # --------------------------------------------------------
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0

        # Aggregation stats (train) - for epoch-level averages
        sum_vq_loss = 0.0
        sum_reco_loss = 0.0
        sum_latent_l2_diff = 0.0  # Track latent L2 diff for epoch average
        sum_align_loss = 0.0  # L_align loss aggregation
        sum_vq_perplexity = 0.0
        agg_count = 0
        latent_l2_diff_count = 0  # Count of valid latent_l2_diff values

        torch.cuda.empty_cache()
        gc.collect()

        self._coverage_start_epoch()

        # Balanced memory management: clean memory periodically to balance speed and memory
        for batch_idx, (train_input, train_label) in enumerate(tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, ncols=100)):
            # For PQ, clean memory every 5 batches (reduced from every batch to improve speed)
            if self.use_pq:
                if batch_idx % 5 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
            else:
                if batch_idx % 10 == 0:  # Every 10 batches for single codebook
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
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    # Forward pass through Aurora+SoftVQ
                    pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                    # Reduced cache clearing: only clear cache periodically (removed per-batch clearing to improve speed)
                    with torch.no_grad():
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)

                    # DISABLED: Apply avg_probs-based dynamic adjustment to vq_loss and tau
                    # 對於 codebook-only training，我們希望保持固定的 tau 以維持 codebook 多樣性
                    # if self.enable_dynamic_weights and vq_stats is not None and 'avg_probs' in vq_stats:
                    #     avg_probs = vq_stats['avg_probs']
                    #     if isinstance(avg_probs, torch.Tensor):
                    #         avg_probs_val = float(avg_probs.item())
                    #     else:
                    #         avg_probs_val = float(avg_probs)
                    #
                    #     # Dynamic adjustment of vq_loss based on avg_probs
                    #     if avg_probs_val < 0.1:
                    #         vq_loss = vq_loss * 2.0
                    #     elif avg_probs_val < 0.3:
                    #         vq_loss = vq_loss * 1.0
                    #     elif avg_probs_val > 0.8:
                    #         vq_loss = vq_loss * 0.5
                    #
                    #     # Dynamic adjustment of tau based on avg_probs
                    #     # Update tau for next batch (using exponential moving average for stability)
                    #     if self._last_avg_probs is not None:
                    #         # Use EMA to smooth avg_probs changes
                    #         smoothed_avg_probs = 0.9 * self._last_avg_probs + 0.1 * avg_probs_val
                    #     else:
                    #         smoothed_avg_probs = avg_probs_val
                    #
                    #     # Adjust tau: lower avg_probs -> increase tau (more exploration)
                    #     # higher avg_probs -> decrease tau (more exploitation)
                    #     if smoothed_avg_probs < 0.1:
                    #         # Very low avg_probs: increase tau significantly to encourage exploration
                    #         new_tau = min(2.0, self.softvq_tau * 1.5)
                    #     elif smoothed_avg_probs < 0.2:
                    #         # Low avg_probs: moderately increase tau
                    #         new_tau = min(1.0, self.softvq_tau * 1.2)
                    #     elif smoothed_avg_probs < 0.3:
                    #         # Slightly low avg_probs: slightly increase tau
                    #         new_tau = min(0.5, self.softvq_tau * 1.1)
                    #     elif smoothed_avg_probs > 0.8:
                    #         # Very high avg_probs: decrease tau significantly to encourage exploitation
                    #         new_tau = max(0.05, self.softvq_tau * 0.7)
                    #     elif smoothed_avg_probs > 0.6:
                    #         # High avg_probs: moderately decrease tau
                    #         new_tau = max(0.05, self.softvq_tau * 0.9)
                    #     else:
                    #         # Normal range: keep tau stable
                    #         new_tau = self.softvq_tau
                    #
                    #     # Update tau in the model for next batch
                    #     if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                    #         if hasattr(self.model.aurora_vq.softvq, 'tau'):
                    #             self.model.aurora_vq.softvq.tau = float(new_tau)
                    #     self.softvq_tau = new_tau
                    #     self._last_avg_probs = smoothed_avg_probs

                    # Compute loss components
                    total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                    loss = total_loss_batch
                    # update coverage
                    self._coverage_update_from_stats(vq_stats)
                    self._update_codebook_usage(vq_stats)
                    self._update_code_usage_frequency(vq_stats)

                    # --------------------------------------------------------
                    # Track latent L2 diff for epoch average
                    # --------------------------------------------------------
                    try:
                        if isinstance(vq_stats, dict) and "latent_l2_diff" in vq_stats:
                            diff_val = vq_stats["latent_l2_diff"]
                            if isinstance(diff_val, torch.Tensor):
                                diff_scalar = float(diff_val.item())
                            else:
                                diff_scalar = float(diff_val)
                            # Accumulate for epoch average
                            sum_latent_l2_diff += diff_scalar
                            latent_l2_diff_count += 1
                            # Log every 1000 batches for debugging
                            if batch_idx % 1000 == 0:
                                self.logger.info(
                                    f"[Debug Quantization] Batch {batch_idx}: global latent L2 diff={diff_scalar:.6f}"
                                )
                    except Exception:
                        # Debug hook should never break training
                        pass

                # Enhanced monitoring and analysis (disabled for epoch-only logging)
                # if self.enable_monitoring and batch_idx % 5 == 0:
                #     self._log_training_metrics(batch_idx, loss, loss_dict, vq_stats)

                # Regular codebook analysis moved to epoch end (per-epoch)

                # [Debug] every 100 batch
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
                            if hasattr(self.model, 'aurora_vq'):
                                if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                                    # PQ adapter: sum all sub codebook sizes
                                    cb_size = sum(
                                        codebook.embedding.shape[0] if codebook.embedding.dim() == 2
                                        else codebook.embedding.shape[1]
                                        for codebook in self.model.aurora_vq.sub_codebooks
                                        if hasattr(codebook, 'embedding')
                                    )
                                elif hasattr(self.model.aurora_vq, 'softvq'):
                                    cb = self.model.aurora_vq.softvq.embedding
                                    if cb.dim() == 3:
                                        cb_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                                    else:
                                        cb_size = int(cb.shape[0])
                                else:
                                    cb_size = int(self.codebook_size)
                            else:
                                cb_size = int(self.codebook_size)
                            epoch_pct = (epoch_used / max(1, cb_size)) * 100.0
                        except Exception:
                            cb_size = self.codebook_size
                            epoch_used = 0
                            epoch_pct = 0.0
                        # dead code candidates count (not yet reset)
                        dead_candidates = 0
                        try:
                            if hasattr(self, '_code_last_used_step') and self._code_last_used_step is not None:
                                threshold = self.global_step - int(self.dead_code_steps)
                                dead_candidates = int((self._code_last_used_step < threshold).sum().item())
                        except Exception:
                            pass
                        # Add negative value detection and warning
                        if reco_val < 0:
                            self.logger.warning(f"[Warning Train Batch {batch_idx}]: reconstruction loss: {reco_val:.3f}")
                        if vq_val < 0:
                            self.logger.warning(f"[Warning Train Batch {batch_idx}]: VQ loss: {vq_val:.3f}")
                        if loss.item() < 0:
                            self.logger.warning(f"[Warning Train Batch {batch_idx}]: total loss: {loss.item():.3f}")

                        perplexity_batch = self._perplexity_from_stats(vq_stats)
                        align_val = loss_dict.get('align_loss', None)
                        align_str = f", Align={float(align_val.item()):.6f}" if align_val is not None and isinstance(align_val, torch.Tensor) else (f", Align={float(align_val):.6f}" if align_val is not None else "")
                        if perplexity_batch is not None:
                            self.logger.info(f"[Train Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}{align_str}, Perp={perplexity_batch:.2f}, Used={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%), Dead={dead_candidates}")
                        else:
                            self.logger.info(f"[Train Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}{align_str}, Used={used_codes_batch}, Unique={epoch_used}/{cb_size} ({epoch_pct:.2f}%), Dead={dead_candidates}")
                    except Exception:
                        reco_val = None
                        vq_val = None

            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    self.logger.error(f"Batch {batch_idx}: OOM - skipping batch")
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue

                elif "CUDA error: invalid configuration argument" in str(e):
                    self.logger.error(f"Batch {batch_idx}: CUDA configuration error - likely memory issue")
                    self.logger.error(f"Current batch size: {self.batch_size}, GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e

            # Backward pass (FP32)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # EMA smooth codebook weights and reset dead codes
            self._ema_update_codebook()
            self._reset_dead_codes(log_flag=True)
            self._batch_count += 1

            # avg_probs-based dynamic adjustment moved here from SoftVQAdapter
            # This allows better control and logging of weight adjustments

            # Warmup schedulers (including cosine_warmrestarts which also has warmup)
            if self.scheduler is not None and self.scheduler_type in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                self.scheduler.step()

            # Collect minimal stats with no_grad: vq_loss and reco_loss; update coverage already done above
            with torch.no_grad():
                if isinstance(loss_dict, dict):
                    vq_loss_val = float(loss_dict.get('vq_loss', 0.0).item() if isinstance(loss_dict.get('vq_loss', 0.0), torch.Tensor) else loss_dict.get('vq_loss', 0.0))
                    reco_loss_val = float(loss_dict.get('reco_loss', 0.0).item() if isinstance(loss_dict.get('reco_loss', 0.0), torch.Tensor) else loss_dict.get('reco_loss', 0.0))
                    sum_vq_loss += vq_loss_val
                    sum_reco_loss += reco_loss_val

                    # aggregate align_loss if available
                    if self.align_use and 'align_loss' in loss_dict:
                        align_loss_val = loss_dict.get('align_loss')
                        if isinstance(align_loss_val, torch.Tensor):
                            sum_align_loss += float(align_loss_val.item())
                        else:
                            sum_align_loss += float(align_loss_val)
                    # aggregate perplexity
                    perplexity_batch = self._perplexity_from_stats(vq_stats)
                    if perplexity_batch is not None:
                        sum_vq_perplexity += float(perplexity_batch)
                    agg_count += 1
                # free vq_stats as early as possible
                try:
                    del vq_stats
                except Exception:
                    pass

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            del train_input, train_label, input, label, pred, loss
            torch.cuda.empty_cache()
            gc.collect()

        if num_batches > 0:
            self.global_train_loss = total_loss / num_batches
        else:
            self.global_train_loss = 0.0

        # Epoch coverage log + epoch-end analyses
        self._coverage_finalize_epoch(log_flag=True)
        if self.enable_monitoring:
            try:
                self._perform_codebook_analysis(batch_idx=0)
            except Exception:
                pass
            try:
                self._comprehensive_codebook_analysis(log_flag=True)
            except Exception:
                pass

        # Epoch end log and store epoch-level averages
        if agg_count > 0:
            avg_vq_loss = sum_vq_loss / agg_count
            avg_reco_loss = sum_reco_loss / agg_count
            avg_perplexity = (sum_vq_perplexity / agg_count) if sum_vq_perplexity > 0 else float('nan')
            self.last_train_vq_aggregate = {
                "vq_loss": avg_vq_loss,
                "reco_loss": avg_reco_loss,
                "perplexity": avg_perplexity,  # Changed from "vq_perplexity" to "perplexity" for consistency
            }
            # Add align_loss to aggregate if enabled
            if self.align_use and sum_align_loss > 0:
                avg_align_loss = sum_align_loss / agg_count
                self.last_train_vq_aggregate["align_loss"] = avg_align_loss
                align_str = f", Align Loss={avg_align_loss:.6f}"
            else:
                align_str = ""
            avg_total = self.global_train_loss
            self.logger.info(
                f"[Train Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq_loss:.4f}, Reco Loss={avg_reco_loss:.4f}, Perplexity={avg_perplexity:.2f}{align_str}"
            )

            # Store epoch-level averages (one value per epoch)
            self.epoch_reco_losses.append(avg_reco_loss)
            self.epoch_vq_losses.append(avg_vq_loss)

            # Store average latent L2 diff for this epoch
            if latent_l2_diff_count > 0:
                avg_latent_l2_diff = sum_latent_l2_diff / latent_l2_diff_count
                self.epoch_latent_l2_diffs.append(avg_latent_l2_diff)
            else:
                # If no latent_l2_diff was recorded, use 0.0 or skip
                self.epoch_latent_l2_diffs.append(0.0)

            # Store current learning rate (epoch-end value)
            if hasattr(self, 'optimizer') and len(self.optimizer.param_groups) > 0:
                current_lr = float(self.optimizer.param_groups[0]['lr'])
                self.epoch_lrs.append(current_lr)
            else:
                self.epoch_lrs.append(0.0)

        # Epoch-only logging to monitor
        if self.enable_monitoring:
            try:
                metrics = {}
                if agg_count > 0:
                    metrics['vq_loss'] = float(avg_vq_loss)
                    metrics['reco_loss'] = float(avg_reco_loss)
                    if not (avg_perplexity != avg_perplexity):  # NaN check
                        metrics['perplexity'] = float(avg_perplexity)
                if hasattr(self, 'optimizer') and len(self.optimizer.param_groups) > 0:
                    metrics['learning_rate'] = float(self.optimizer.param_groups[0]['lr'])
                if len(metrics) > 0:
                    self.monitor.log_metrics(self.epoch, metrics)
            except Exception:
                pass

    # --------------------------------------------------------
    # Lightweight RMSE computation for epoch-end monitoring
    # - Uses a small subset of training data for quick RMSE estimation
    # - Returns average RMSE across all variables
    # --------------------------------------------------------
    def _compute_lightweight_rmse(self, max_batches=10):
        """Compute RMSE on a small subset of validation data for epoch-end monitoring.

        Note: Always uses validation data (val_loader) to avoid overfitting bias.
        Using validation data provides a more accurate assessment of model performance
        since it represents unseen data during training.

        Args:
            max_batches: Maximum number of batches to use for RMSE computation

        Returns:
            Average RMSE value (float) or None if computation fails
        """
        try:
            # Always use validation data to avoid overfitting bias
            if not hasattr(self, 'val_loader') or self.val_loader is None:
                if hasattr(self, 'logger'):
                    self.logger.warning("val_loader not available, cannot compute lightweight RMSE")
                return None

            data_loader = self.val_loader
            data_source = "validation"

            self.model.eval()
            total_rmse = 0.0
            count_rmse = 0
            batch_count = 0

            with torch.inference_mode():
                for batch_idx, (train_input, train_label) in enumerate(data_loader):
                    if batch_idx >= max_batches:
                        break

                    try:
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

                        # Forward pass with VQ enabled
                        with torch.autocast(device_type="cuda", dtype=torch.float32):
                            preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]

                        # Compute RMSE for first rollout step only (for speed)
                        if len(preds) > 0:
                            pred = preds[0]
                            metric = my_rmse_val(pred, label, self.vars)

                            if isinstance(metric, dict) and 'my_rmse' in metric:
                                m = metric['my_rmse']
                                surf_dict = m.get('surf_vars', {})
                                atmos_dict = m.get('atmos_vars', {})

                                # Accumulate RMSE for all variables/levels
                                for v in surf_dict.values():
                                    val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                                    total_rmse += val
                                    count_rmse += 1

                                for arr in atmos_dict.values():
                                    if isinstance(arr, torch.Tensor):
                                        flat = arr.view(-1)
                                        for vv in flat:
                                            total_rmse += float(vv.item())
                                            count_rmse += 1
                                    else:
                                        try:
                                            total_rmse += float(arr)
                                            count_rmse += 1
                                        except Exception:
                                            continue

                        batch_count += 1

                    except Exception as e:
                        # Skip problematic batches
                        continue

            self.model.train()  # Restore training mode

            if count_rmse > 0:
                avg_rmse = total_rmse / count_rmse
                return avg_rmse
            else:
                return None

        except Exception as e:
            if hasattr(self, 'logger'):
                self.logger.warning(f"Failed to compute lightweight RMSE: {e}")
            return None

    # --------------------------------------------------------
    # Monitor RMSE change rate between epochs
    # - Computes RMSE change rate and warns if too small with low LR
    # --------------------------------------------------------
    def _monitor_rmse_change_rate(self, log_flag=True):
        """Monitor RMSE change rate between epochs and warn if learning is too slow.

        This function should be called at the end of each training epoch.
        """
        try:
            if len(self.epoch_rmse_values) < 2:
                # Need at least 2 epochs to compute change rate
                return

            current_rmse = self.epoch_rmse_values[-1]
            previous_rmse = self.epoch_rmse_values[-2]

            # Compute RMSE change rate
            if previous_rmse > 0:
                rmse_change_rate = abs(current_rmse - previous_rmse) / previous_rmse
            else:
                rmse_change_rate = float('inf')

            # Get current learning rate
            current_lr = 0.0
            if hasattr(self, 'optimizer') and len(self.optimizer.param_groups) > 0:
                current_lr = float(self.optimizer.param_groups[0]['lr'])

            # Get min_lr from scheduler (if available) to set adaptive thresholds
            min_lr = None
            if hasattr(self, 'scheduler') and self.scheduler is not None:
                # Try to get min_lr from different scheduler types
                if hasattr(self.scheduler, 'min_lr'):
                    min_lr = float(self.scheduler.min_lr)
                elif hasattr(self.scheduler, 'eta_min'):
                    min_lr = float(self.scheduler.eta_min)

            # Set adaptive thresholds based on min_lr, fallback to fixed values if min_lr not available
            if min_lr is not None and min_lr > 0:
                # Use relative thresholds based on min_lr
                warning_threshold_lr = min_lr * 1.2  # 20% above min_lr (close to min_lr)
                info_threshold_lr = min_lr * 3.0      # 3x min_lr (moderate, approaching min_lr)


            # Log RMSE change rate
            if log_flag:
                min_lr_str = f" (min_lr={min_lr:.2e})" if min_lr is not None else ""
                self.logger.info(
                    f"[RMSE Monitor Epoch {self.epoch+1}] "
                    f"RMSE: {current_rmse:.2f} (prev: {previous_rmse:.2f}), "
                    f"Change Rate: {rmse_change_rate:.2f} ({rmse_change_rate*100:.4f}%), "
                    f"LR: {current_lr:.2e}{min_lr_str}"
                )

            # Warning conditions (adaptive based on min_lr)
            if rmse_change_rate < 0.001 and current_lr <= warning_threshold_lr:
                if log_flag:
                    min_lr_suggestion = f" (min_lr={min_lr:.2e})" if min_lr is not None else ""
                    self.logger.warning(
                        f"[RMSE Warning] RMSE change rate very small ({rmse_change_rate:.6f}, {rmse_change_rate*100:.4f}%) "
                        f"with low LR ({current_lr:.2e} <= {warning_threshold_lr:.2e}{min_lr_suggestion}). "
                        f"Model may be stuck. Consider increasing min_lr."
                    )
            elif rmse_change_rate < 0.01 and current_lr <= info_threshold_lr:
                if log_flag:
                    min_lr_suggestion = f" (min_lr={min_lr:.2e})" if min_lr is not None else ""
                    self.logger.info(
                        f"[RMSE Info] RMSE change rate small ({rmse_change_rate:.6f}, {rmse_change_rate*100:.4f}%) "
                        f"with moderate LR ({current_lr:.2e} <= {info_threshold_lr:.2e}{min_lr_suggestion}). "
                        f"Learning may be slow."
                    )

        except Exception as e:
            if log_flag and hasattr(self, 'logger'):
                self.logger.warning(f"Failed to monitor RMSE change rate: {e}")

    # --------------------------------------------------------
    # Write epoch-level summary to file (similar to summary.md format)
    # - One value per epoch for each metric
    # - Format: reco_loss: [val1, val2, ...], vq_loss: [...], etc.
    # --------------------------------------------------------
    def _write_epoch_summary(self, log_flag):
        """Write epoch-level summary to a summary file.

        This method is called after each epoch to write all completed epochs' data.
        This ensures that even if training is interrupted, we can still recover
        the data from completed epochs.

        All metrics are aggregated at epoch level (not batch or step level):
        - reco_loss: Average reconstruction loss per epoch
        - vq_loss: Average VQ loss per epoch
        - latent_l2_diff: Average latent L2 difference per epoch
        - lr: Learning rate at the end of each epoch
        - rmse: Average RMSE per epoch (if computed)
        """
        try:
            # Use log_dir (same location as log file) - aligned with hierarchical trainer
            summary_dir = self.log_dir
            os.makedirs(summary_dir, exist_ok=True)
            summary_path = os.path.join(summary_dir, f"{self.file_prefix}_summary.md")

            # Check if we have any data to write
            if len(self.epoch_reco_losses) == 0:
                if log_flag:
                    self.logger.warning("No epoch data to write to summary file yet.")
                return

            # Write all completed epochs' data (overwrite entire file each time)
            # This ensures consistency and allows recovery of data even if training is interrupted
            with open(summary_path, "w", encoding='utf-8') as f:
                # Write header comment
                f.write(f"# Training Summary: {self.file_prefix}\n")
                f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Total Epochs Completed: {len(self.epoch_reco_losses)}\n\n")

                # Write epoch-level data (one value per epoch)
                # All metrics are aggregated at epoch level, not batch or step level
                f.write(f"reco_loss: {self.epoch_reco_losses}\n")
                f.write(f"vq_loss: {self.epoch_vq_losses}\n")
                f.write(f"latent_l2_diff: {self.epoch_latent_l2_diffs}\n")
                f.write(f"lr: {self.epoch_lrs}\n")
                if len(self.epoch_rmse_values) > 0:
                    f.write(f"rmse: {self.epoch_rmse_values}\n")
                else:
                    f.write(f"rmse: []\n")

            if log_flag:
                self.logger.info(f"Epoch-level summary saved to: {summary_path} (Epoch {self.epoch+1}/{self.epochs})")
                self.logger.info(f"  Completed Epochs: {len(self.epoch_reco_losses)}")
                self.logger.info(f"  Reco Loss: {len(self.epoch_reco_losses)} values (epoch-level averages)")
                self.logger.info(f"  VQ Loss: {len(self.epoch_vq_losses)} values (epoch-level averages)")
                self.logger.info(f"  Latent L2 Diff: {len(self.epoch_latent_l2_diffs)} values (epoch-level averages)")
                self.logger.info(f"  Learning Rate: {len(self.epoch_lrs)} values (epoch-end values)")
                if len(self.epoch_rmse_values) > 0:
                    self.logger.info(f"  RMSE: {len(self.epoch_rmse_values)} values (epoch-level averages)")
        except Exception as e:
            if log_flag:
                self.logger.error(f"Failed to write epoch summary: {e}")
                import traceback
                self.logger.error(traceback.format_exc())

    # --------------------------------------------------------
    # Validation loop (single epoch):
    # Mirrors train_epoch without gradient updates to estimate
    # generalisation loss, codebook coverage and perplexity.
    # --------------------------------------------------------
    def valid_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        sum_vq_loss = 0.0
        agg_count = 0
        sum_reco_loss = 0.0
        sum_vq_perplexity = 0.0

        with torch.no_grad():
            for batch_idx, (val_input, val_label) in enumerate(tqdm(self.val_loader, desc=f"Validating Epoch {self.epoch+1}", leave=False, ncols=100)):
                if batch_idx % 10 == 0:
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

                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                    with torch.no_grad():
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)

                    # DISABLED: Apply avg_probs-based dynamic adjustment to vq_loss (moved from SoftVQAdapter)
                    # 註解原因：動態調整 vq_loss 會干擾訓練穩定性，對於 codebook-only training 應使用固定權重
                    # if self.enable_dynamic_weights and vq_stats is not None and 'avg_probs' in vq_stats:
                    #     avg_probs = vq_stats['avg_probs']
                    #     if isinstance(avg_probs, torch.Tensor):
                    #         avg_probs_val = float(avg_probs.item())
                    #     else:
                    #         avg_probs_val = float(avg_probs)
                    #
                    #     # Dynamic adjustment based on avg_probs
                    #     if avg_probs_val < 0.1:
                    #         vq_loss = vq_loss * 2.0
                    #     elif avg_probs_val < 0.3:
                    #         vq_loss = vq_loss * 1.0
                    #     elif avg_probs_val > 0.8:
                    #         vq_loss = vq_loss * 0.5

                    total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                    loss = total_loss_batch
                    self._coverage_update_from_stats(vq_stats)
                    self._update_code_usage_frequency(vq_stats)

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
                            if hasattr(self.model, 'aurora_vq'):
                                if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                                    # PQ adapter: sum all sub codebook sizes
                                    cb_size = sum(
                                        codebook.embedding.shape[0] if codebook.embedding.dim() == 2
                                        else codebook.embedding.shape[1]
                                        for codebook in self.model.aurora_vq.sub_codebooks
                                        if hasattr(codebook, 'embedding')
                                    )
                                elif hasattr(self.model.aurora_vq, 'softvq'):
                                    cb = self.model.aurora_vq.softvq.embedding
                                    if cb.dim() == 3:
                                        cb_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                                    else:
                                        cb_size = int(cb.shape[0])
                                else:
                                    cb_size = int(self.codebook_size)
                            else:
                                cb_size = int(self.codebook_size)
                            epoch_pct = (epoch_used / max(1, cb_size)) * 100.0
                        except Exception:
                            cb_size = self.codebook_size
                            epoch_used = 0
                            epoch_pct = 0.0
                        # Add negative value detection and warning
                        if reco_val < 0:
                            self.logger.warning(f"[Warning Val Batch {batch_idx}]: reconstruction loss: {reco_val:.3f}")
                        if vq_val < 0:
                            self.logger.warning(f"[Warning Val Batch {batch_idx}]: VQ loss: {vq_val:.3f}")
                        if loss.item() < 0:
                            self.logger.warning(f"[Warning Val Batch {batch_idx}]: total loss: {loss.item():.3f}")

                        perplexity_batch = self._perplexity_from_stats(vq_stats)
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

                # gather vq_loss and reco_loss
                with torch.no_grad():
                    vq_loss_val = float(loss_dict['vq_loss'].item()) if isinstance(loss_dict['vq_loss'], torch.Tensor) else float(loss_dict['vq_loss'])
                    reco_loss_val = float(loss_dict.get('reco_loss', 0.0).item()) if isinstance(loss_dict.get('reco_loss', 0.0), torch.Tensor) else float(loss_dict.get('reco_loss', 0.0))
                    sum_vq_loss += vq_loss_val
                    sum_reco_loss += reco_loss_val
                    # perplexity aggregate
                    perplexity_batch = self._perplexity_from_stats(vq_stats)
                    if perplexity_batch is not None:
                        sum_vq_perplexity += float(perplexity_batch)
                    agg_count += 1
                # free vq_stats
                try:
                    del vq_stats
                except Exception:
                    pass

                total_loss += loss.item()
                num_batches += 1

                del val_input, val_label, input, label, pred, loss
                gc.collect()
                torch.cuda.empty_cache()

        if num_batches > 0:
            self.global_val_loss = total_loss / num_batches
        else:
            self.global_val_loss = float('nan')  # NaN
            self.logger.warning("No valid validation batches found!")

        # Epoch end log
        if agg_count > 0:
            avg_vq_loss = sum_vq_loss / agg_count
            avg_reco_loss = sum_reco_loss / agg_count
            avg_perplexity = (sum_vq_perplexity / agg_count) if sum_vq_perplexity > 0 else float('nan')
            self.last_val_vq_aggregate = {
                "vq_loss": avg_vq_loss,
                "reco_loss": avg_reco_loss,
                "vq_perplexity": avg_perplexity,
            }
            self.logger.info(
                f"[Val Aggregate Epoch {self.epoch+1}] VQ Loss={avg_vq_loss:.4f}, Reco Loss={avg_reco_loss:.4f}, Perplexity={avg_perplexity:.2f}"
            )

    # --------------------------------------------------------
    # Testing / inference loop:
    # Runs autoregressive rollout on the test set, computes several
    # reconstruction losses (MSE/MAE/SmoothL1) and RMSE metrics over
    # multiple leadtimes, and saves detailed CSV summaries.
    # --------------------------------------------------------
    def test_epoch(self):
        # Model should already be loaded in main_process
        if not hasattr(self, 'model') or self.model is None:
            self.logger.error("Model not initialized for testing")
            return

        self.model = self.model.to(self.device)
        self.model.eval()

        # Initialize loss tracking
        total_reco_loss = 0.0
        total_mae_loss = 0.0
        total_smooth_l1_loss = 0.0
        batch_count = 0

        # Initialize VQ OFF metrics (if model supports VQ)
        vq_off_metrics = None
        if hasattr(self.model, "aurora_vq") and hasattr(self.model.aurora_vq, "enabled"):
            vq_off_metrics = [{} for _ in range(self.rollout_step)]
            original_vq_enabled = bool(self.model.aurora_vq.enabled)

        with torch.inference_mode():
            try:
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

                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        preds_vq_on = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]

                    preds_vq_off = None
                    if vq_off_metrics is not None:
                        self.model.aurora_vq.enabled = False
                        with torch.autocast(device_type="cuda", dtype=torch.float32):
                            preds_vq_off = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
                        self.model.aurora_vq.enabled = original_vq_enabled  # Restore original state

                    # Calculate reconstruction losses for each step (VQ ON)
                    step_reco_losses = []
                    step_mae_losses = []
                    step_smooth_l1_losses = []

                    for step in range(self.rollout_step):
                        # VQ ON metrics
                        pred = preds_vq_on[step]
                        # do unnormalise in rollout.py
                        label = labels[step]

                        # Calculate different types of reconstruction losses
                        from aurora.utils.loss import MAE, SmoothL1Loss

                        # MAE Loss
                        mae_loss = MAE()(pred, label)
                        step_mae_losses.append(mae_loss.item())

                        # Smooth L1 Loss (same as training)
                        smooth_l1_loss = SmoothL1Loss(beta=1.0)(pred, label)
                        step_smooth_l1_losses.append(smooth_l1_loss.item())

                        # Use smooth L1 as the main reconstruction loss
                        reco_loss = smooth_l1_loss
                        step_reco_losses.append(reco_loss.item())

                        # Original RMSE metrics (VQ ON)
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

                        if preds_vq_off is not None:
                            pred_off = preds_vq_off[step]
                            # pred_off is already unnormalized in rollout, label is already unnormalized above
                            step_metric_dict_off = {}
                            step_metric_dict_off.update(my_rmse_val(pred_off, label, self.vars))

                            for i in step_metric_dict_off.keys():
                                if not vq_off_metrics[step]:
                                    vq_off_metrics[step] = step_metric_dict_off
                                else:
                                    for k in self.vars['surf_vars']:
                                        vq_off_metrics[step][i]['surf_vars'][k] += step_metric_dict_off[i]['surf_vars'][k]
                                    for k in self.vars['atmos_vars']:
                                        vq_off_metrics[step][i]['atmos_vars'][k] += step_metric_dict_off[i]['atmos_vars'][k]

                    # Accumulate losses
                    total_reco_loss += sum(step_reco_losses)
                    total_mae_loss += sum(step_mae_losses)
                    total_smooth_l1_loss += sum(step_smooth_l1_losses)
                    batch_count += 1

                    # Log losses every 100 batches
                    if batch_idx % 100 == 0:
                        avg_reco_loss = total_reco_loss / (batch_count * self.rollout_step)
                        avg_mae_loss = total_mae_loss / (batch_count * self.rollout_step)
                        avg_smooth_l1_loss = total_smooth_l1_loss / (batch_count * self.rollout_step)
                        self.logger.info(f"Batch {batch_idx}: Avg Reco Loss: {avg_reco_loss:.6f}, "
                                       f"Avg MAE Loss: {avg_mae_loss:.6f}, "
                                       f"Avg Smooth L1 Loss: {avg_smooth_l1_loss:.6f}")

                    del test_input, test_labels, input, labels, preds_vq_on
                    if preds_vq_off is not None:
                        del preds_vq_off
                    gc.collect()
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                if "DataLoader worker" in str(e):
                    self.logger.error(f"DataLoader worker error: {e}")
                    self.logger.info("Trying to continue with single-threaded data loading...")
                    self.test_loader = DataLoader(
                        self.test_dataset,
                        batch_size=self.batch_size,
                        shuffle=False,
                        pin_memory=True,
                        num_workers=0,
                        drop_last=True,
                    )
                    for batch_idx, (test_input, test_labels) in enumerate(tqdm(self.test_loader, desc="Testing (single-threaded)", leave=False, ncols=100)):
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

                        # rollout deal with VQ and non-VQ output
                        with torch.autocast(device_type="cuda", dtype=torch.float32):
                            preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]

                        # Calculate reconstruction losses for each step
                        step_reco_losses = []
                        step_mae_losses = []
                        step_smooth_l1_losses = []

                        for step in range(self.rollout_step):
                            pred = preds[step]
                            # do unnormalise in rollout.py
                            label = labels[step]

                            # Calculate different types of reconstruction losses
                            from aurora.utils.loss import MAE, SmoothL1Loss

                            # MAE Loss
                            mae_loss = MAE()(pred, label)
                            step_mae_losses.append(mae_loss.item())

                            # Smooth L1 Loss (same as training)
                            smooth_l1_loss = SmoothL1Loss(beta=1.0)(pred, label)
                            step_smooth_l1_losses.append(smooth_l1_loss.item())

                            # Use smooth L1 as the main reconstruction loss
                            reco_loss = smooth_l1_loss
                            step_reco_losses.append(reco_loss.item())

                            # Original RMSE metrics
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

                        # Accumulate losses
                        total_reco_loss += sum(step_reco_losses)
                        total_mae_loss += sum(step_mae_losses)
                        total_smooth_l1_loss += sum(step_smooth_l1_losses)
                        batch_count += 1

                        # Log losses every 100 batches
                        if batch_idx % 100 == 0:
                            avg_reco_loss = total_reco_loss / (batch_count * self.rollout_step)
                            avg_mae_loss = total_mae_loss / (batch_count * self.rollout_step)
                            avg_smooth_l1_loss = total_smooth_l1_loss / (batch_count * self.rollout_step)
                            self.logger.info(f"Batch {batch_idx}: Avg Reco Loss: {avg_reco_loss:.6f}, "
                                           f"Avg MAE Loss: {avg_mae_loss:.6f}, "
                                           f"Avg Smooth L1 Loss: {avg_smooth_l1_loss:.6f}")

                        del test_input, test_labels, input, labels, preds
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    raise e

        # Final loss summary
        final_avg_reco_loss = total_reco_loss / (batch_count * self.rollout_step)
        final_avg_mae_loss = total_mae_loss / (batch_count * self.rollout_step)
        final_avg_smooth_l1_loss = total_smooth_l1_loss / (batch_count * self.rollout_step)

        self.logger.info("=" * 60)
        self.logger.info("TESTING RECONSTRUCTION LOSS SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"Average Reconstruction Loss (Smooth L1): {final_avg_reco_loss:.6f}")
        self.logger.info(f"Average MAE Loss: {final_avg_mae_loss:.6f}")
        self.logger.info(f"Average Smooth L1 Loss: {final_avg_smooth_l1_loss:.6f}")
        self.logger.info(f"Total Batches Processed: {batch_count}")
        self.logger.info(f"Rollout Steps: {self.rollout_step}")
        self.logger.info("=" * 60)
        return vq_off_metrics

    # --------------------------------------------------------
    # Debug helper:
    # Compare mean RMSE with VQ enabled vs. disabled during testing.
    # Used only for analysis; does not change stored metrics or CSVs.
    # Returns a scalar average RMSE over all variables/levels.
    # --------------------------------------------------------
    def _debug_compute_mean_rmse(self, vq_enabled: bool, max_batches: int = None):
        if not hasattr(self.model, "aurora_vq") or not hasattr(self.model.aurora_vq, "enabled"):
            return None

        prev_enabled = bool(self.model.aurora_vq.enabled)
        self.model.aurora_vq.enabled = bool(vq_enabled)

        total_rmse = 0.0
        count_rmse = 0

        try:
            with torch.inference_mode():
                for batch_idx, (test_input, test_labels) in enumerate(self.test_loader):
                    if max_batches is not None and batch_idx >= max_batches:
                        break

                    current_times = [datetime.strptime(t, '%Y%m%d%H') for t in test_input["time"]]
                    predict_times = [datetime.strptime(t, '%Y%m%d%H') for t in test_labels[0]["time"]]
                    static_vars = {k: test_input["static_vars"][k][0] for k in self.vars["static_vars"]}
                    lat = test_input["lat"][0]
                    lon = test_input["lon"][0]
                    self.atmos_levels = tuple(int(level) for level in test_input["atmos_levels"][0])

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

                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]

                    for step in range(self.rollout_step):
                        pred = preds[step]
                        label = labels[step]
                        metric = my_rmse_val(pred, label, self.vars)

                        # {'my_rmse': {'surf_vars': {...}, 'atmos_vars': {...}}}
                        if isinstance(metric, dict):
                            if "my_rmse" in metric:
                                m = metric["my_rmse"]
                            else:
                                first_key = next(iter(metric.keys()))
                                m = metric[first_key]
                            surf_dict = m.get('surf_vars', {})
                            atmos_dict = m.get('atmos_vars', {})

                            # Accumulate RMSE for all variables/levels
                            for v in surf_dict.values():
                                val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                                total_rmse += val
                                count_rmse += 1
                            for arr in atmos_dict.values():
                                if isinstance(arr, torch.Tensor):
                                    flat = arr.view(-1)
                                    for vv in flat:
                                        total_rmse += float(vv.item())
                                        count_rmse += 1
                                else:
                                    # If not tensor, try direct conversion to float
                                    try:
                                        total_rmse += float(arr)
                                        count_rmse += 1
                                    except Exception:
                                        continue

        finally:
            self.model.aurora_vq.enabled = prev_enabled

        if count_rmse == 0:
            return None
        return total_rmse / count_rmse

    # --------------------------------------------------------
    # Early stopping & collapse detection:
    # Combines traditional patience-based early stopping with
    # additional checks for codebook collapse (low coverage or
    # high pairwise similarity) to stop training safely.
    # --------------------------------------------------------
    def early_stopping(self, patience=2, min_improvement=1e-4):
        """Enhanced early stopping with codebook collapse detection"""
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

    def _check_codebook_collapse(self, vq_stats=None):
        """Check for codebook collapse based on multiple indicators:
        - Coverage (codebook usage)
        - Perplexity (codebook diversity)
        - VQ Loss (quantization error)
        - Similarity (codebook redundancy)
        """
        try:
            collapse_indicators = []

            # Calculate total codebook size (for PQ or single codebook)
            total_codebook_size = self.codebook_size
            if hasattr(self.model, 'aurora_vq'):
                if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                    # PQ adapter: sum all sub codebook sizes
                    total_codebook_size = sum(
                        codebook.embedding.shape[0] if codebook.embedding.dim() == 2
                        else codebook.embedding.shape[1]
                        for codebook in self.model.aurora_vq.sub_codebooks
                        if hasattr(codebook, 'embedding')
                    )
                elif hasattr(self.model.aurora_vq, 'softvq'):
                    cb = self.model.aurora_vq.softvq.embedding
                    if cb.dim() == 3:
                        total_codebook_size = int(cb.shape[1])
                    else:
                        total_codebook_size = int(cb.shape[0])

            # 1. Check coverage (codebook usage)
            # Use global_seen_code_indices for total coverage (across all epochs)
            # This is more accurate than _current_epoch_indices which only tracks current epoch
            current_coverage = None
            if hasattr(self, '_global_seen_code_indices') and self._global_seen_code_indices is not None:
                # Use global coverage (total unique codes seen across all epochs)
                current_coverage = len(self._global_seen_code_indices) / max(1, total_codebook_size)
                if current_coverage < 0.30:  # Less than 30% coverage
                    collapse_indicators.append(f"Low coverage: {current_coverage:.1%} (< 30%)")
            elif hasattr(self, '_current_epoch_indices') and self._current_epoch_indices is not None:
                # Fallback to current epoch coverage if global not available
                current_coverage = len(self._current_epoch_indices) / max(1, total_codebook_size)
                if current_coverage < 0.30:  # Less than 30% coverage
                    collapse_indicators.append(f"Low coverage (epoch-only): {current_coverage:.1%} (< 30%)")
            # Note: If coverage tracking is not available, we skip this check rather than treating it as collapse

            # 2. Check perplexity (codebook diversity) - CRITICAL for retrieval tasks
            if vq_stats is not None:
                perplexity = self._perplexity_from_stats(vq_stats)
                if perplexity is not None:
                    if perplexity < 10.0:  # Very low perplexity indicates collapse
                        collapse_indicators.append(f"Low perplexity: {perplexity:.2f} (< 10.0)")
                    elif perplexity < 20.0:  # Warning threshold
                        collapse_indicators.append(f"Warning: Low perplexity: {perplexity:.2f} (< 20.0)")

            # 3. Check VQ Loss (quantization error)
            if hasattr(self, 'epoch_vq_losses') and len(self.epoch_vq_losses) > 0:
                current_vq_loss = self.epoch_vq_losses[-1]
                if current_vq_loss < 0.01:  # VQ Loss too low indicates collapse
                    collapse_indicators.append(f"VQ Loss too low: {current_vq_loss:.6f} (< 0.01)")

            # 4. Check similarity if available
            high_similarity_pairs = 0
            if hasattr(self, '_similarity_analysis_results') and 'similarity_analysis' in self._similarity_analysis_results:
                high_similarity_pairs = self._similarity_analysis_results['similarity_analysis'].get('high_similarity_pairs', 0)
                if high_similarity_pairs > (total_codebook_size * 0.1):  # More than 10% high similarity pairs
                    collapse_indicators.append(f"High similarity pairs: {high_similarity_pairs} (> {int(total_codebook_size * 0.1)})")

            # Determine if collapse is detected
            # Use stricter criteria: require at least 2 indicators OR critical indicator (perplexity < 10 or VQ Loss < 0.01)
            # But exclude coverage from critical collapse if it's improving (coverage > 50% is acceptable)
            critical_collapse = False
            if vq_stats is not None:
                perplexity = self._perplexity_from_stats(vq_stats)
                if perplexity is not None and perplexity < 10.0:
                    critical_collapse = True
            if hasattr(self, 'epoch_vq_losses') and len(self.epoch_vq_losses) > 0:
                if self.epoch_vq_losses[-1] < 0.01:
                    critical_collapse = True

            # Filter out coverage indicators if coverage is actually good (> 50%)
            # This prevents false positives when coverage is improving
            filtered_indicators = []
            for indicator in collapse_indicators:
                if "Low coverage" in indicator:
                    # Only include coverage warning if coverage is truly low (< 30%)
                    # If coverage is between 30-50%, it's a warning but not collapse
                    if current_coverage is not None and current_coverage < 0.30:
                        filtered_indicators.append(indicator)
                    # If coverage > 50%, ignore coverage-based collapse detection
                    elif current_coverage is not None and current_coverage >= 0.50:
                        # Coverage is good, skip this indicator
                        continue
                    else:
                        filtered_indicators.append(indicator)
                else:
                    filtered_indicators.append(indicator)

            # Only trigger collapse if we have critical indicators OR 2+ non-coverage indicators
            # Coverage alone (if > 30%) should not trigger collapse
            non_coverage_indicators = [ind for ind in filtered_indicators if "Low coverage" not in ind]

            if critical_collapse:
                self.logger.error(
                    f"[Codebook Collapse Detected] {' | '.join(filtered_indicators)}"
                )
                return True
            elif len(non_coverage_indicators) >= 2:
                # Two or more non-coverage indicators (e.g., low perplexity + high similarity)
                self.logger.error(
                    f"[Codebook Collapse Detected] {' | '.join(filtered_indicators)}"
                )
                return True
            elif len(filtered_indicators) >= 2 and current_coverage is not None and current_coverage < 0.30:
                # Two indicators including low coverage (< 30%)
                self.logger.error(
                    f"[Codebook Collapse Detected] {' | '.join(filtered_indicators)}"
                )
                return True

            # Log warning if approaching collapse (but don't stop training)
            if len(filtered_indicators) == 1:
                self.logger.warning(
                    f"[Codebook Collapse Warning] {' | '.join(filtered_indicators)}"
                )
            elif len(filtered_indicators) > 0 and current_coverage is not None and current_coverage >= 0.30:
                # Multiple indicators but coverage is acceptable, just warn
                self.logger.warning(
                    f"[Codebook Collapse Warning] {' | '.join(filtered_indicators)} (Coverage: {current_coverage:.1%} is acceptable)"
                )

            return False

        except Exception as e:
            self.logger.warning(f"Failed to check codebook collapse: {e}")
            return False

    def _should_early_stop(self, vq_stats=None):
        """Comprehensive early stopping check with enhanced codebook collapse detection"""
        # 1. Codebook collapse detection (highest priority - check first)
        if self._check_codebook_collapse(vq_stats=vq_stats):
            return True, "Codebook collapse detected - stopping to prevent further degradation"

        # 2. Traditional early stopping (VQ loss not improving)
        if self.early_stopping(patience=3, min_improvement=1e-4):
            return True, "Traditional early stopping triggered (VQ loss not improving)"

        # 3. Epoch-based stopping (prevent overtraining)
        if self.epoch >= 19:  # Based on analysis, optimal is around 20 epochs
            return True, f"Maximum recommended epochs reached ({self.epoch + 1})"

        return False, None

    # --------------------------------------------------------
    # Codebook coverage tracking:
    # Maintain per-epoch sets of used code indices and derive
    # coverage statistics from VQ encoder outputs.
    # --------------------------------------------------------
    def _coverage_start_epoch(self):
        self._current_epoch_indices = set()

    def _coverage_update_from_stats(self, vq_stats):
        try:
            indices_tensor = None
            if isinstance(vq_stats, dict):
                # For PQ: prioritize all_subcodebook_indices_flat which contains all sub-codebook indices
                if 'all_subcodebook_indices_flat' in vq_stats and isinstance(vq_stats['all_subcodebook_indices_flat'], torch.Tensor):
                    indices_tensor = vq_stats['all_subcodebook_indices_flat']
                    # Enhanced Debug: log detailed index range to verify both sub-codebooks are tracked
                    if hasattr(self, 'logger'):
                        self._coverage_debug_count = getattr(self, '_coverage_debug_count', 0) + 1
                        if self._coverage_debug_count % 100 == 0:  # Log every 100 batches
                            if indices_tensor.numel() > 0:
                                min_idx = int(indices_tensor.min().item())
                                max_idx = int(indices_tensor.max().item())
                                unique_count = len(torch.unique(indices_tensor))
                                # Check index ranges for sub-codebook 0 (0-4095) and sub-codebook 1 (4096-8191)
                                in_range_0 = int(((indices_tensor >= 0) & (indices_tensor < 4096)).sum().item())
                                in_range_1 = int(((indices_tensor >= 4096) & (indices_tensor < 8192)).sum().item())
                                total_count = int(indices_tensor.numel())

                                # Check for level-wise indices to verify which pressure levels are present
                                level_info = ""
                                if 'level_wise_indices' in vq_stats and isinstance(vq_stats['level_wise_indices'], dict):
                                    level_names = list(vq_stats['level_wise_indices'].keys())
                                    level_info = f", Levels: {level_names}"

                                self.logger.info(
                                    f"[Coverage Debug] all_subcodebook_indices_flat: "
                                    f"min={min_idx}, max={max_idx}, unique={unique_count}, "
                                    f"total={total_count}, "
                                    f"range_0-4095={in_range_0} ({in_range_0/max(1,total_count)*100:.1f}%), "
                                    f"range_4096-8191={in_range_1} ({in_range_1/max(1,total_count)*100:.1f}%)"
                                    f"{level_info}"
                                )

                                # Warning if only one sub-codebook is being used
                                if in_range_0 > 0 and in_range_1 == 0:
                                    self.logger.warning(
                                        f"[Coverage Warning] Only sub-codebook 0 (0-4095) is being used! "
                                        f"Sub-codebook 1 (4096-8191) has no indices. "
                                        f"This suggests only surface level tokens are present."
                                    )
                                elif in_range_0 == 0 and in_range_1 > 0:
                                    self.logger.warning(
                                        f"[Coverage Warning] Only sub-codebook 1 (4096-8191) is being used! "
                                        f"Sub-codebook 0 (0-4095) has no indices. "
                                        f"This suggests only upper level tokens are present."
                                    )
                # Fallback to standard indices
                elif 'min_encoding_indices' in vq_stats and isinstance(vq_stats['min_encoding_indices'], torch.Tensor):
                    indices_tensor = vq_stats['min_encoding_indices']
                elif 'indices' in vq_stats and isinstance(vq_stats['indices'], torch.Tensor):
                    indices_tensor = vq_stats['indices']
                elif 'used_indices' in vq_stats and isinstance(vq_stats['used_indices'], torch.Tensor):
                    indices_tensor = vq_stats['used_indices']

            if indices_tensor is None and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'last_indices'):
                if isinstance(self.model.aurora_vq.last_indices, torch.Tensor):
                    indices_tensor = self.model.aurora_vq.last_indices

            if indices_tensor is not None:
                flat = indices_tensor.detach().to('cpu').reshape(-1).tolist()
                for idx in flat:
                    if isinstance(idx, (int, np.integer)):
                        self._current_epoch_indices.add(int(idx))
            else:
                if hasattr(self, 'logger'):
                    self.logger.warning(f"No indices found in vq_stats: {vq_stats.keys() if isinstance(vq_stats, dict) else type(vq_stats)}")
        except Exception as e:
            if hasattr(self, 'logger'):
                self.logger.warning(f"Failed to update coverage from stats: {e}")

    def _coverage_finalize_epoch(self, log_flag):
        new_indices = self._current_epoch_indices.difference(self._global_seen_code_indices)
        self._epoch_new_unique_counts.append(len(new_indices))
        self._global_seen_code_indices.update(self._current_epoch_indices)
        if log_flag:
            total_unique = len(self._global_seen_code_indices)
            self.logger.info(f"[Codebook Coverage][Epoch {self.epoch+1}] new_unique={len(new_indices)}, total_unique={total_unique}")

    # --------------------------------------------------------
    # LoRA utilities:
    # Merge external LoRA checkpoints into the Aurora backbone
    # and freeze non-VQ parameters for codebook-only training.
    # --------------------------------------------------------
    def _merge_lora_and_freeze(self, log_flag):
        """Merge LoRA checkpoint and freeze non-VQ modules for VQ-only training."""
        if self.lora_checkpoint_path is None:
            return

        if log_flag: self.logger.info(f"Merging LoRA checkpoint: {self.lora_checkpoint_path}")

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

            # reload base model
            base_device = next(self.model.parameters()).device
            self._load_model(log_flag=False, load_optimizer_state=False)
            self.model = self.model.to(base_device)

            # Attach LoRA modules then load
            self.model = get_peft_model(self.model, self.peft_config)
            load_res = self.model.load_state_dict(state_dict, strict=False)

            # Merge to base and unload adapters
            if hasattr(self.model, 'merge_and_unload'):
                self.model = self.model.merge_and_unload()
                if log_flag: self.logger.info("LoRA checkpoint merged successfully")

        self._freeze_non_vq_modules(log_flag)

    def _freeze_non_vq_modules(self, log_flag):
        """Freeze encoder/backbone/decoder; only release VQ / align_projection modules."""
        freeze_cnt = 0
        train_cnt = 0
        self._decoder_param_names = set()

        # Track trainable modules for detailed logging
        trainable_modules = defaultdict(list)

        for n, p in self.model.named_parameters():
            # Only enable VQ / align_projection, freeze all others (including encoder/backbone/decoder)
            if ("aurora_vq" in n) or ("align_projection" in n):
                p.requires_grad = True
                train_cnt += 1
                module_name = n.split('.')[0] if '.' in n else n
                trainable_modules[module_name].append(n)
            else:
                p.requires_grad = False
                freeze_cnt += 1

        if log_flag:
            self.logger.info(f"Codebook-only training setup: {train_cnt} trainable params, {freeze_cnt} frozen params")

            # Log detailed trainable modules
            if trainable_modules:
                for module_name, param_names in trainable_modules.items():
                    self.logger.info(f"  {module_name}: {len(param_names)} parameters")
                    # Show first 5 parameter names as examples
                    for param_name in param_names[:5]:
                        self.logger.info(f"    - {param_name}")
                    if len(param_names) > 5:
                        self.logger.info(f"    ... and {len(param_names) - 5} more")

    # --------------------------------------------------------
    # Utility helpers:
    # Compute perplexity from VQ statistics and initialise /
    # maintain codebook tracking tensors (usage, EMA, dead codes).
    # --------------------------------------------------------
    def _perplexity_from_stats(self, vq_stats):
        """Compute perplexity from vq_stats if provided, otherwise estimate from indices histogram."""
        try:
            if isinstance(vq_stats, dict):
                val = vq_stats.get('perplexity', None)
                if isinstance(val, torch.Tensor):
                    return float(val.detach().to('cpu').item())
                if isinstance(val, (int, float)):
                    return float(val)
                # Fallback: compute from indices distribution
                indices_tensor = None
                if 'min_encoding_indices' in vq_stats and isinstance(vq_stats['min_encoding_indices'], torch.Tensor):
                    indices_tensor = vq_stats['min_encoding_indices']
                elif 'indices' in vq_stats and isinstance(vq_stats['indices'], torch.Tensor):
                    indices_tensor = vq_stats['indices']
                elif 'used_indices' in vq_stats and isinstance(vq_stats['used_indices'], torch.Tensor):
                    indices_tensor = vq_stats['used_indices']
                if indices_tensor is None and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'last_indices'):
                    if isinstance(self.model.aurora_vq.last_indices, torch.Tensor):
                        indices_tensor = self.model.aurora_vq.last_indices
                if indices_tensor is not None:
                    flat = indices_tensor.detach().to('cpu').reshape(-1).tolist()
                    if len(flat) == 0:
                        return None
                    # Use codebook_size if known to stabilize bincount length
                    if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                        cb = self.model.aurora_vq.softvq.embedding
                        if cb.dim() == 3:
                            minlength = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                        else:
                            minlength = int(cb.shape[0])
                    else:
                        minlength = self.codebook_size
                    counts = np.bincount(np.array(flat, dtype=np.int64), minlength=minlength)
                    total = counts.sum()
                    if total <= 0:
                        return None
                    p = counts[counts > 0].astype(np.float64) / float(total)
                    H = -np.sum(p * np.log(p + 1e-12))
                    return float(np.exp(H))
        except Exception:
            pass
        return None

    def _init_codebook_trackers(self):
        """Initialise tensors that track last-used step and EMA embedding for each code."""
        try:
            if hasattr(self.model, 'aurora_vq'):
                if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                    # PQ adapter: track all sub codebooks
                    total_size = 0
                    all_embeddings = []
                    for sub_codebook in self.model.aurora_vq.sub_codebooks:
                        if hasattr(sub_codebook, 'embedding'):
                            cb = sub_codebook.embedding
                            if cb.dim() == 3:
                                cb_flat = cb.reshape(-1, cb.shape[-1])
                                size = int(cb_flat.shape[0])
                            else:
                                cb_flat = cb
                                size = int(cb_flat.shape[0])
                            total_size += size
                            all_embeddings.append(cb_flat.detach().clone())

                    if total_size > 0:
                        if self._code_last_used_step is None or len(self._code_last_used_step) != total_size:
                            self._code_last_used_step = torch.full((total_size,), int(self.global_step), dtype=torch.long)
                        if len(all_embeddings) > 0:
                            # Concatenate all embeddings for EMA tracking
                            cb_flat_combined = torch.cat(all_embeddings, dim=0)
                            if self._ema_embedding is None or list(self._ema_embedding.shape) != list(cb_flat_combined.shape):
                                self._ema_embedding = cb_flat_combined.detach().clone()
                elif hasattr(self.model.aurora_vq, 'softvq'):
                    cb = self.model.aurora_vq.softvq.embedding
                    if cb.dim() == 3:
                        cb_flat = cb.reshape(-1, cb.shape[-1])
                        size = int(cb_flat.shape[0])
                    else:
                        cb_flat = cb
                        size = int(cb_flat.shape[0])

                    if self._code_last_used_step is None or len(self._code_last_used_step) != size:
                        self._code_last_used_step = torch.full((size,), int(self.global_step), dtype=torch.long)
                    if self._ema_embedding is None or list(self._ema_embedding.shape) != list(cb_flat.shape):
                        self._ema_embedding = cb_flat.detach().clone()
        except Exception:
            pass

    def _update_codebook_usage(self, vq_stats):
        try:
            if self._code_last_used_step is None:
                return
            indices_tensor = None
            if isinstance(vq_stats, dict):
                for key in ['min_encoding_indices', 'indices', 'used_indices']:
                    if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                        indices_tensor = vq_stats[key]
                        break
            if indices_tensor is None and hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'last_indices') and isinstance(self.model.aurora_vq.last_indices, torch.Tensor):
                indices_tensor = self.model.aurora_vq.last_indices
            if indices_tensor is not None:
                flat = indices_tensor.detach().to('cpu').reshape(-1)
                if flat.numel() > 0:
                    unique = torch.unique(flat)
                    self._code_last_used_step[unique] = self.global_step
        except Exception:
            pass

    def _reset_dead_codes(self, log_flag):
        try:
            if not hasattr(self.model, 'aurora_vq'):
                return 0
            if self._code_last_used_step is None:
                return 0

            total_dead = 0

            # PQ adapter: reset dead codes for each sub codebook
            if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                offset = 0
                for sub_idx, sub_codebook in enumerate(self.model.aurora_vq.sub_codebooks):
                    if not hasattr(sub_codebook, 'embedding'):
                        continue

                    cb = sub_codebook.embedding.data
                    if cb.dim() == 3:
                        cb_flat = cb.reshape(-1, cb.shape[-1])
                    else:
                        cb_flat = cb

                    size = cb_flat.shape[0]
                    device = cb_flat.device
                    last_used = self._code_last_used_step[offset:offset+size].to(device)

                    # treat only codes with valid timestamps as candidates
                    dead_mask = ((self.global_step - last_used) > int(self.dead_code_steps)) & (last_used >= 0)
                    num_dead = int(dead_mask.sum().item())

                    if num_dead > 0:
                        active_mask = ~dead_mask
                        if active_mask.sum() > 0:
                            mean = cb_flat[active_mask].mean(dim=0, keepdim=True)
                            std = cb_flat[active_mask].std(dim=0, keepdim=True)
                            noise = torch.randn_like(cb_flat[dead_mask]) * (0.01 * (std + 1e-6))
                            cb_flat[dead_mask] = mean + noise
                        else:
                            e_dim = cb_flat.shape[-1]
                            if getattr(sub_codebook, 'l2_norm', False):
                                torch.nn.init.xavier_uniform_(cb_flat[dead_mask], gain=1.0)
                                cb_flat[dead_mask] = F.normalize(cb_flat[dead_mask], p=2, dim=-1)
                            else:
                                torch.nn.init.xavier_uniform_(cb_flat[dead_mask], gain=10.0)

                        if cb.dim() == 3:
                            cb.data.copy_(cb_flat.reshape(cb.shape))
                        else:
                            cb.data.copy_(cb_flat)

                        # Update EMA and tracking
                        if self._ema_embedding is not None and offset + size <= len(self._ema_embedding):
                            self._ema_embedding.data[offset:offset+size][dead_mask] = cb_flat[dead_mask].detach()

                        dead_mask_cpu = dead_mask.detach().to('cpu')
                        self._code_last_used_step[offset:offset+size][dead_mask_cpu] = int(self.global_step)

                        total_dead += num_dead

                    offset += size

                if log_flag and total_dead > 0:
                    self.logger.info(f"[PQ Codebook] Reset {total_dead} dead codes across {len(self.model.aurora_vq.sub_codebooks)} sub codebooks (>{self.dead_code_steps} steps unused)")
                return total_dead

            # Original single codebook logic
            elif hasattr(self.model.aurora_vq, 'softvq'):
                cb = self.model.aurora_vq.softvq.embedding.data
                if cb.dim() == 3:
                    cb_flat = cb.reshape(-1, cb.shape[-1])
                else:
                    cb_flat = cb

                device = cb_flat.device
                last_used = self._code_last_used_step.to(device)
                # treat only codes with valid timestamps as candidates
                dead_mask = ((self.global_step - last_used) > int(self.dead_code_steps)) & (last_used >= 0)
                num_dead = int(dead_mask.sum().item())
                if num_dead <= 0:
                    return 0
                # reinit: 只使用 active codes 的統計量，避免使用 dead codes 的統計量
                # 如果所有 codes 都是 dead codes，使用更好的初始化策略
                active_mask = ~dead_mask
                if active_mask.sum() > 0:
                    # 使用 active codes 的 mean 和 std
                    mean = cb_flat[active_mask].mean(dim=0, keepdim=True)
                    std = cb_flat[active_mask].std(dim=0, keepdim=True)
                    noise = torch.randn_like(cb_flat[dead_mask]) * (0.01 * (std + 1e-6))
                    cb_flat[dead_mask] = mean + noise
                else:
                    # 如果所有 codes 都是 dead codes，使用 Xavier uniform 初始化
                    # 這可以防止 codebook 完全崩潰
                    e_dim = cb_flat.shape[-1]
                    if getattr(self.model.aurora_vq.softvq, 'l2_norm', False):
                        # L2 norm: 使用 Xavier uniform 然後 normalize
                        torch.nn.init.xavier_uniform_(cb_flat[dead_mask], gain=1.0)
                        cb_flat[dead_mask] = F.normalize(cb_flat[dead_mask], p=2, dim=-1)
                    else:
                        # 非 L2 norm: 使用 Xavier uniform with larger gain
                        torch.nn.init.xavier_uniform_(cb_flat[dead_mask], gain=10.0)

                if cb.dim() == 3:
                    cb.data.copy_(cb_flat.reshape(cb.shape))
                else:
                    cb.data.copy_(cb_flat)

                # also refresh EMA snapshot
                if self._ema_embedding is not None:
                    self._ema_embedding.data[dead_mask] = cb_flat[dead_mask].detach()
                # mark their last_used as current step to avoid immediate re-reset
                try:
                    dead_mask_cpu = dead_mask.detach().to('cpu')
                    self._code_last_used_step[dead_mask_cpu] = int(self.global_step)
                except Exception:
                    pass
                if log_flag:
                    self.logger.info(f"[Codebook] Reset {num_dead} dead codes (>{self.dead_code_steps} steps unused)")
                return num_dead
            else:
                return 0
        except Exception:
            return 0

    def _ema_update_codebook(self):
        """Update EMA snapshot of codebook for monitoring/analysis purposes.

        修正：EMA snapshot 只用於監控和分析，不再直接覆蓋 codebook。
        這樣可以確保梯度更新不會被 EMA 平滑抵消，codebook 可以正常學習。
        """
        try:
            if hasattr(self.model, 'aurora_vq') and self._ema_embedding is not None:
                if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                    # PQ adapter: update EMA for all sub codebooks
                    offset = 0
                    all_embeddings = []
                    for sub_codebook in self.model.aurora_vq.sub_codebooks:
                        if hasattr(sub_codebook, 'embedding'):
                            cb = sub_codebook.embedding
                            if cb.dim() == 3:
                                cb_flat = cb.reshape(-1, cb.shape[-1])
                            else:
                                cb_flat = cb
                            all_embeddings.append(cb_flat.detach())
                            offset += cb_flat.shape[0]

                    if len(all_embeddings) > 0:
                        cb_flat_combined = torch.cat(all_embeddings, dim=0)
                        # EMA of embedding weights (僅用於監控，不覆蓋 codebook)
                        self._ema_embedding.mul_(self.ema_decay).add_(cb_flat_combined, alpha=(1.0 - self.ema_decay))
                elif hasattr(self.model.aurora_vq, 'softvq'):
                    cb = self.model.aurora_vq.softvq.embedding
                    if cb.dim() == 3:
                        cb_flat = cb.reshape(-1, cb.shape[-1])
                    else:
                        cb_flat = cb

                    # EMA of embedding weights (僅用於監控，不覆蓋 codebook)
                # 這樣 codebook 可以通過梯度正常更新，而 EMA snapshot 用於追蹤平滑後的狀態
                self._ema_embedding.mul_(self.ema_decay).add_(cb_flat.detach(), alpha=(1.0 - self.ema_decay))
                # 移除直接覆蓋 codebook 的邏輯，讓梯度更新正常生效
                # EMA snapshot 保留用於分析和監控，或在 dead code reset 時使用
        except Exception:
            pass


    # --------------------------------------------------------
    # Code usage statistics & analysis:
    # Track how often each code is selected, analyse similarity
    # patterns and generate human-readable monitoring reports.
    # --------------------------------------------------------
    def _update_code_usage_frequency(self, vq_stats):
        try:
            if self._code_usage_counts is None:
                if hasattr(self.model, 'aurora_vq'):
                    if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                        # PQ adapter: sum all sub codebook sizes
                        size = sum(
                            codebook.embedding.shape[0] if codebook.embedding.dim() == 2
                            else codebook.embedding.shape[1]
                            for codebook in self.model.aurora_vq.sub_codebooks
                            if hasattr(codebook, 'embedding')
                        )
                        self._code_usage_counts = torch.zeros(size, dtype=torch.long)
                    elif hasattr(self.model.aurora_vq, 'softvq'):
                        cb = self.model.aurora_vq.softvq.embedding
                        if cb.dim() == 3:
                            size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                        else:
                            size = int(cb.shape[0])
                        self._code_usage_counts = torch.zeros(size, dtype=torch.long)
                    else:
                        self._code_usage_counts = torch.zeros(self.codebook_size, dtype=torch.long)
                else:
                    self._code_usage_counts = torch.zeros(self.codebook_size, dtype=torch.long)

            # get indices
            indices_tensor = None
            if isinstance(vq_stats, dict):
                for key in ['min_encoding_indices', 'indices', 'used_indices']:
                    if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                        indices_tensor = vq_stats[key]
                        break

            if indices_tensor is not None:
                flat = indices_tensor.detach().to('cpu').reshape(-1)
                if flat.numel() > 0:
                    # bincount statistic code usage
                    counts = torch.bincount(flat, minlength=len(self._code_usage_counts))
                    if len(counts) >= len(self._code_usage_counts):
                        self._code_usage_counts += counts[:len(self._code_usage_counts)]
                    else:
                        self._code_usage_counts[:len(counts)] += counts

        except Exception as e:
            if hasattr(self, 'logger'):
                self.logger.warning(f"Failed to update code usage frequency: {e}")

    def _analyze_code_similarity(self, log_flag=False):
        try:
            if not hasattr(self.model, 'aurora_vq'):
                return {}

            # PQ adapter: analyze similarity for each sub codebook separately
            if hasattr(self.model.aurora_vq, 'sub_codebooks'):
                all_analyses = []
                for sub_idx, sub_codebook in enumerate(self.model.aurora_vq.sub_codebooks):
                    if not hasattr(sub_codebook, 'embedding'):
                        continue

                    cb = sub_codebook.embedding.detach()
                    if cb.dim() == 3:
                        cb = cb.reshape(-1, cb.shape[-1])

                    # cosine similarity
                    cb_normalized = torch.nn.functional.normalize(cb, p=2, dim=1)
                    similarity_matrix = torch.mm(cb_normalized, cb_normalized.t())
                    mask = torch.eye(similarity_matrix.size(0), device=similarity_matrix.device, dtype=torch.bool)
                    similarity_matrix.masked_fill_(mask, -1)

                    # statistics
                    similarities = similarity_matrix[similarity_matrix > -1]

                    sub_analysis = {
                        'sub_codebook_idx': sub_idx,
                        'mean_similarity': float(similarities.mean().item()),
                        'std_similarity': float(similarities.std().item()),
                        'max_similarity': float(similarities.max().item()),
                        'min_similarity': float(similarities.min().item()),
                        'high_similarity_pairs': int((similarities > 0.9).sum().item()),
                        'moderate_similarity_pairs': int(((similarities > 0.7) & (similarities <= 0.9)).sum().item()),
                        'low_similarity_pairs': int((similarities <= 0.7).sum().item()),
                    }
                    all_analyses.append(sub_analysis)

                # Aggregate results
                if len(all_analyses) > 0:
                    analysis = {
                        'mean_similarity': float(np.mean([a['mean_similarity'] for a in all_analyses])),
                        'std_similarity': float(np.mean([a['std_similarity'] for a in all_analyses])),
                        'max_similarity': float(np.max([a['max_similarity'] for a in all_analyses])),
                        'min_similarity': float(np.min([a['min_similarity'] for a in all_analyses])),
                        'high_similarity_pairs': sum([a['high_similarity_pairs'] for a in all_analyses]),
                        'moderate_similarity_pairs': sum([a['moderate_similarity_pairs'] for a in all_analyses]),
                        'low_similarity_pairs': sum([a['low_similarity_pairs'] for a in all_analyses]),
                        'sub_codebook_analyses': all_analyses,
                    }

                    if log_flag:
                        self.logger.info(f"[PQ Similarity Analysis] Mean: {analysis['mean_similarity']:.3f}, "
                                       f"Std: {analysis['std_similarity']:.3f}, "
                                       f"Max: {analysis['max_similarity']:.3f}, "
                                       f"High similarity pairs (>0.9): {analysis['high_similarity_pairs']}")

                    return analysis
                else:
                    return {}

            # Original single codebook logic
            elif hasattr(self.model.aurora_vq, 'softvq'):
                # Directly access SoftVQ embedding
                cb = self.model.aurora_vq.softvq.embedding.detach()
                if cb.dim() == 3:
                    cb = cb.reshape(-1, cb.shape[-1])  # [num_codebooks, n_e, e_dim] -> [n_e, e_dim]

                # cosine similarity
                cb_normalized = torch.nn.functional.normalize(cb, p=2, dim=1)
                similarity_matrix = torch.mm(cb_normalized, cb_normalized.t())
                mask = torch.eye(similarity_matrix.size(0), device=similarity_matrix.device, dtype=torch.bool)
                similarity_matrix.masked_fill_(mask, -1)

                # statistics
                similarities = similarity_matrix[similarity_matrix > -1]

                analysis = {
                    'mean_similarity': float(similarities.mean().item()),
                    'std_similarity': float(similarities.std().item()),
                    'max_similarity': float(similarities.max().item()),
                    'min_similarity': float(similarities.min().item()),
                    'high_similarity_pairs': int((similarities > 0.9).sum().item()),
                    'moderate_similarity_pairs': int(((similarities > 0.7) & (similarities <= 0.9)).sum().item()),
                    'low_similarity_pairs': int((similarities <= 0.7).sum().item()),
                }

                # find most-similar code pair
                max_val, max_idx = torch.max(similarities, dim=0)
                max_idx_2d = torch.unravel_index(max_idx, similarity_matrix.shape)
                analysis['most_similar_pair'] = (int(max_idx_2d[0].item()), int(max_idx_2d[1].item()))
                analysis['most_similar_value'] = float(max_val.item())

                if log_flag:
                    self.logger.info(f"[Similarity Analysis] Mean: {analysis['mean_similarity']:.3f}, "
                                   f"Std: {analysis['std_similarity']:.3f}, "
                                   f"Max: {analysis['max_similarity']:.3f}, "
                                   f"High similarity pairs (>0.9): {analysis['high_similarity_pairs']}")

                return analysis
            else:
                return {}

        except Exception as e:
            if log_flag and hasattr(self, 'logger'):
                self.logger.warning(f"Failed to analyze code similarity: {e}")
            return {}

    def _generate_usage_frequency_report(self, log_flag=False):
        try:
            if self._code_usage_counts is None:
                return {}

            counts = self._code_usage_counts.cpu().numpy()
            total_usage = int(counts.sum())

            if total_usage == 0:
                return {}

            used_codes = int((counts > 0).sum())
            unused_codes = len(counts) - used_codes
            used_counts = counts[counts > 0]
            if len(used_counts) > 0:
                percentiles = np.percentile(used_counts, [25, 50, 75, 90, 95])
            else:
                percentiles = [0, 0, 0, 0, 0]

            # find least-similar codes pair
            max_usage_idx = int(np.argmax(counts))
            max_usage_count = int(counts[max_usage_idx])

            non_zero_counts = counts[counts > 0]
            if len(non_zero_counts) > 0:
                min_usage_count = int(non_zero_counts.min())
                min_usage_idx = int(np.where(counts == min_usage_count)[0][0])
            else:
                min_usage_count = 0
                min_usage_idx = -1

            report = {
                'total_usage': total_usage,
                'used_codes': used_codes,
                'unused_codes': unused_codes,
                'usage_ratio': used_codes / len(counts),
                'mean_usage': float(counts.mean()),
                'std_usage': float(counts.std()),
                'max_usage': max_usage_count,
                'max_usage_idx': max_usage_idx,
                'min_usage': min_usage_count,
                'min_usage_idx': min_usage_idx,
                'percentiles': {
                    'p25': float(percentiles[0]),
                    'p50': float(percentiles[1]),
                    'p75': float(percentiles[2]),
                    'p90': float(percentiles[3]),
                    'p95': float(percentiles[4]),
                }
            }

            if log_flag:
                self.logger.info(f"[Usage Frequency] Used: {used_codes}/{len(counts)} ({report['usage_ratio']:.3f}), "
                               f"Max usage: {max_usage_count} (code {max_usage_idx}), "
                               f"P50: {report['percentiles']['p50']:.1f}, "
                               f"P95: {report['percentiles']['p95']:.1f}")

            return report

        except Exception as e:
            if log_flag and hasattr(self, 'logger'):
                self.logger.warning(f"Failed to generate usage frequency report: {e}")
            return {}

    # --------------------------------------------------------
    # High-level codebook analysis:
    # Combine usage statistics and similarity analysis into a
    # single summary dict, and log key indicators per epoch.
    # --------------------------------------------------------
    def _comprehensive_codebook_analysis(self, log_flag=False):
        try:
            usage_report = self._generate_usage_frequency_report(log_flag=False)
            similarity_analysis = self._analyze_code_similarity(log_flag=False)
            self._similarity_analysis_results = {
                'step': self.global_step,
                'epoch': self.epoch,
                'usage_frequency': usage_report,
                'similarity_analysis': similarity_analysis,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            if log_flag:
                self.logger.info(f"[Comprehensive Analysis] Epoch {self.epoch}: "
                               f"Coverage: {usage_report.get('usage_ratio', 0):.3f}, "
                               f"Avg Similarity: {similarity_analysis.get('mean_similarity', 0):.3f}, "
                               f"High Sim Pairs: {similarity_analysis.get('high_similarity_pairs', 0)}")

            return self._similarity_analysis_results

        except Exception as e:
            if log_flag and hasattr(self, 'logger'):
                self.logger.warning(f"Failed to perform comprehensive analysis: {e}")
            return {}

    def _log_training_metrics(self, batch_idx, loss, loss_dict, vq_stats):
        """Log training metrics for monitoring"""
        try:
            if not self.enable_monitoring:
                return

            # Extract metrics - ensure all values are CPU tensors or scalars
            metrics = {
                'total_loss': float(loss.item()) if hasattr(loss, 'item') else float(loss),
                'reco_loss': float(loss_dict.get('reco_loss', 0.0).item()) if hasattr(loss_dict.get('reco_loss', 0.0), 'item') else float(loss_dict.get('reco_loss', 0.0)),
                'vq_loss': float(loss_dict.get('vq_loss', 0.0).item()) if hasattr(loss_dict.get('vq_loss', 0.0), 'item') else float(loss_dict.get('vq_loss', 0.0)),
                'learning_rate': float(self.optimizer.param_groups[0]['lr'])
            }

            # Add VQ metrics if available - ensure CPU conversion
            if isinstance(vq_stats, dict):
                if 'perplexity' in vq_stats:
                    perplexity_val = vq_stats['perplexity']
                    if hasattr(perplexity_val, 'item'):
                        metrics['perplexity'] = float(perplexity_val.item())
                    elif hasattr(perplexity_val, 'cpu'):
                        metrics['perplexity'] = float(perplexity_val.cpu().item())
                    else:
                        metrics['perplexity'] = float(perplexity_val)

                if 'usage' in vq_stats:
                    usage_val = vq_stats['usage']
                    if hasattr(usage_val, 'item'):
                        metrics['usage'] = float(usage_val.item())
                    elif hasattr(usage_val, 'cpu'):
                        metrics['usage'] = float(usage_val.cpu().item())
                    else:
                        metrics['usage'] = float(usage_val)

            # Log to monitor by epoch
            self.monitor.log_metrics(self.epoch, metrics)

        except Exception as e:
            print(f"Error logging training metrics: {e}")

    def _perform_codebook_analysis(self, batch_idx):
        """Perform comprehensive codebook analysis"""
        try:
            if not self.enable_monitoring:
                return

            step = self.epoch * len(self.train_loader) + batch_idx

            # Analyze codebook with data loader for embedding extraction
            analysis_result = self.analyzer.analyze_codebook(
                self.model, epoch=self.epoch, save_plots=True, data_loader=self.train_loader, leadtime=self.leadtime, l2_normalize=True
            )

            if analysis_result:
                # Log codebook statistics
                self.monitor.log_codebook_stats(self.epoch, analysis_result['basic_stats'])

                # Log usage statistics
                usage_stats = self._get_usage_statistics()
                self.monitor.log_usage_frequency(self.epoch, usage_stats)

                # Log similarity analysis
                self.monitor.log_similarity_analysis(self.epoch, analysis_result['similarity_stats'])

                print(f"Codebook analysis completed at epoch {self.epoch}")
                print(f"   Usage: {usage_stats['total_usage']} total, {usage_stats['active_codes']} active")
                if analysis_result.get('data_embeddings') is not None:
                    print(f"   Data embeddings: {analysis_result['data_embeddings'].shape}")

        except Exception as e:
            print(f"Error in codebook analysis: {e}")

    def _get_usage_statistics(self):
        try:
            if self._code_usage_counts is None:
                return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

            counts = self._code_usage_counts.cpu().numpy()
            total_usage = int(counts.sum())

            if total_usage == 0:
                return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

            used_codes = int((counts > 0).sum())
            usage_freq = counts / total_usage
            usage_freq = usage_freq[usage_freq > 0]  # Remove zeros for entropy

            if len(usage_freq) > 0:
                entropy = float(-np.sum(usage_freq * np.log(usage_freq + 1e-10)))
            else:
                entropy = 0.0

            return {
                'total_usage': total_usage,
                'active_codes': used_codes,
                'usage_entropy': entropy,
                'max_usage': int(np.max(counts)),
                'min_usage': int(np.min(counts[counts > 0])) if np.any(counts > 0) else 0,
                'usage_std': float(np.std(counts))
            }
        except Exception as e:
            print(f"Error getting usage statistics: {e}")
            return {'total_usage': 0, 'active_codes': 0, 'usage_entropy': 0}

    def _log_epoch_summary(self):
        """Log epoch summary and generate reports"""
        try:
            if not self.enable_monitoring:
                return

            # Generate training report
            self.monitor.generate_training_report()

            # Create dashboard
            self.monitor.create_dashboard()

            # Generate epoch analysis
            self._generate_epoch_analysis()

        except Exception as e:
            print(f"Error in epoch summary: {e}")

    def _generate_epoch_analysis(self):
        """Generate comprehensive epoch analysis"""
        try:
            if not self.enable_monitoring:
                return

            # Create reconstruction analysis plots
            self._create_reconstruction_analysis_plots()

            # Create codebook learning plots
            self._create_codebook_learning_plots()

            print(f"Epoch {self.epoch+1} analysis completed")

        except Exception as e:
            print(f"Error generating epoch analysis: {e}")

    def _create_reconstruction_analysis_plots(self):
        """Create reconstruction loss analysis plots"""
        try:
            if not hasattr(self.monitor, 'metrics_history'):
                return

            if 'reco_loss' not in self.monitor.metrics_history or 'vq_loss' not in self.monitor.metrics_history:
                return

            print("=== Creating Reconstruction Loss Analysis ===")

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Reconstruction Loss Detailed Analysis', fontsize=16, fontweight='bold')

            # Get data
            reco_steps, reco_times, reco_losses = zip(*self.monitor.metrics_history['reco_loss'])
            vq_steps, vq_times, vq_losses = zip(*self.monitor.metrics_history['vq_loss'])

            # 1. Reconstruction Loss trend
            axes[0, 0].plot(reco_steps, reco_losses, 'r-', linewidth=2, label='Reconstruction Loss')
            axes[0, 0].set_title('Reconstruction Loss Trend')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True, alpha=0.3)
            axes[0, 0].legend()

            # 2. Loss ratio analysis
            if len(reco_losses) == len(vq_losses):
                total_losses = [r + v for r, v in zip(reco_losses, vq_losses)]
                reco_ratios = [r / t if t > 0 else 0 for r, t in zip(reco_losses, total_losses)]
                vq_ratios = [v / t if t > 0 else 0 for v, t in zip(vq_losses, total_losses)]

                axes[0, 1].plot(reco_steps, reco_ratios, 'r-', linewidth=2, label='Reconstruction Ratio')
                axes[0, 1].plot(vq_steps, vq_ratios, 'g-', linewidth=2, label='VQ Ratio')
                axes[0, 1].set_title('Loss Ratio Analysis')
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('Ratio')
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].legend()

            # 3. Loss distribution histogram
            axes[1, 0].hist(reco_losses, bins=30, alpha=0.7, color='red', edgecolor='black', label='Reconstruction')
            axes[1, 0].hist(vq_losses, bins=30, alpha=0.7, color='green', edgecolor='black', label='VQ')
            axes[1, 0].set_title('Loss Distribution Histogram')
            axes[1, 0].set_xlabel('Loss Value')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].legend()

            # 4. Loss correlation analysis
            if len(reco_losses) == len(vq_losses):
                axes[1, 1].scatter(reco_losses, vq_losses, alpha=0.6, s=20)
                axes[1, 1].set_title('Reconstruction vs VQ Loss Correlation')
                axes[1, 1].set_xlabel('Reconstruction Loss')
                axes[1, 1].set_ylabel('VQ Loss')
                axes[1, 1].grid(True, alpha=0.3)

                # Calculate correlation coefficient
                correlation = np.corrcoef(reco_losses, vq_losses)[0, 1]
                axes[1, 1].text(0.05, 0.95, f'Correlation: {correlation:.3f}',
                              transform=axes[1, 1].transAxes, verticalalignment='top',
                              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            plt.tight_layout()
            plt.savefig(self.monitor.output_dir / 'reconstruction_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Error creating reconstruction analysis: {e}")

    def _create_codebook_learning_plots(self):
        """Create codebook learning progress plots"""
        try:
            if not hasattr(self.monitor, 'codebook_stats_history'):
                return

            print("=== Creating Codebook Learning Progress ===")

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Codebook Learning Progress Analysis', fontsize=16, fontweight='bold')

            # 1. Codebook statistics over time
            if 'codebook_mean' in self.monitor.codebook_stats_history:
                steps, times, means = zip(*self.monitor.codebook_stats_history['codebook_mean'])
                axes[0, 0].plot(steps, means, 'b-', linewidth=2, label='Mean')
                axes[0, 0].set_title('Codebook Mean Over Time')
                axes[0, 0].set_xlabel('Epoch')
                axes[0, 0].set_ylabel('Mean Value')
                axes[0, 0].grid(True, alpha=0.3)
                axes[0, 0].legend()

            # 2. Usage coverage over time
            if 'coverage' in self.monitor.usage_frequency_history:
                steps, times, coverage = zip(*self.monitor.usage_frequency_history['coverage'])
                axes[0, 1].plot(steps, coverage, 'purple', linewidth=2, label='Coverage %')
                axes[0, 1].set_title('Codebook Usage Coverage')
                axes[0, 1].set_xlabel('Epoch')
                axes[0, 1].set_ylabel('Coverage %')
                axes[0, 1].grid(True, alpha=0.3)
                axes[0, 1].legend()

            # 3. Similarity analysis over time
            if 'mean_similarity' in self.monitor.similarity_history:
                steps, times, similarities = zip(*self.monitor.similarity_history['mean_similarity'])
                axes[1, 0].plot(steps, similarities, 'orange', linewidth=2, label='Mean Similarity')
                axes[1, 0].set_title('Codebook Similarity Over Time')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Similarity')
                axes[1, 0].grid(True, alpha=0.3)
                axes[1, 0].legend()

            # 4. Learning rate schedule
            if 'learning_rate' in self.monitor.metrics_history:
                steps, times, lrs = zip(*self.monitor.metrics_history['learning_rate'])
                axes[1, 1].plot(steps, lrs, 'cyan', linewidth=2, label='Learning Rate')
                axes[1, 1].set_title('Learning Rate Schedule')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].grid(True, alpha=0.3)
                axes[1, 1].legend()

            plt.tight_layout()
            plt.savefig(self.monitor.output_dir / 'codebook_learning_progress.png', dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Error creating codebook learning plots: {e}")

# ============================================================
# Command-line interface / entry point
# ------------------------------------------------------------
# - Defines all CLI arguments for training, testing and resume
# - Builds the Aurora_trainer with SoftVQ/LoRA/codebook options
# - Dispatches to trainer.main_process() based on --mode
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type = str, help = "train/testing/resume", required=True, choices=['train', 'testing', 'resume'])
    parser.add_argument('--root_dir', type = str, help = "root dir path of the dataset", required=True)
    parser.add_argument('--leadtime', type = int, default=6)
    parser.add_argument('--rollout_step', type = int, default=1)
    parser.add_argument('--file_prefix', type = str, default = None)
    parser.add_argument('--checkpoint_path', type = str, default = None, help='optional for only_test mode (will use official model if not provided)')
    parser.add_argument('--train_split', type = str, help = "train/test", default="test")
    parser.add_argument('--batch_size', type = int, default=1)
    parser.add_argument('--num_workers', type = int, default=8)
    parser.add_argument('--epochs', type = int, default=5)
    parser.add_argument('--r', type = int, default=None)
    parser.add_argument('--lora_alpha', type = int, default=None)
    parser.add_argument('--peft_method', type = str, choices=['lora', 'dora'],default=None)
    parser.add_argument('--scheduler_type', type = str, choices=['cosine', 'cosine_warmup', 'cosine_warmrestarts', 'warmup', 'step', 'exponential'], default='cosine',)
    parser.add_argument('--warmup_ratio', type = float, default=0.2)

    # SoftVQ
    parser.add_argument('--codebook_size', type=int, default=64)
    parser.add_argument('--reco_weight', type=float, default=5.0)
    parser.add_argument('--softvq_entropy_weight', type=float, default=1.0)
    parser.add_argument('--softvq_tau', type=float, default=0.05)
    # Fix: argparse type=bool doesn't work correctly. Use str_to_bool function instead.
    def str_to_bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    parser.add_argument('--enable_dynamic_weights', type=str_to_bool, default=True)
    parser.add_argument('--softvq_chunk_size_tokens', type=int, default=1024)
    parser.add_argument('--softvq_num_codebooks', type=int, default=1)
    parser.add_argument('--softvq_show_usage', type=str_to_bool, default=True)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--lora_checkpoint_path', type=str, default=None)
    parser.add_argument('--kmeans_path', type=str, default=None)

    # Codebook/optimizer specific
    parser.add_argument('--lr_codebook', type=float, default=1e-3, help='Learning rate for codebook')
    parser.add_argument('--weight_decay_codebook', type=float, default=1e-5, help='Weight decay for codebook')
    parser.add_argument('--adam_beta2', type=float, default=0.98)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--dead_code_steps', type=int, default=3000)
    parser.add_argument('--enable_monitoring', type=str_to_bool, default=True, help='Enable enhanced monitoring and analysis')
    parser.add_argument('--hybrid_init_ratio', type=float, default=0.0, help='Random initialization ratio: 0.0 = 100% K-means (0% random), 1.0 = 100% random (0% K-means)')

    # L_align parameters
    parser.add_argument('--align_use', type=str_to_bool, default=False, help='Master switch for align loss functionality. When False, completely disables align loss. Teacher model: microsoft/aurora/aurora-0.25-pretrained.ckpt')
    parser.add_argument('--align_weight', type=float, default=0.1, help='Weight for L_align loss (λ_align)')
    parser.add_argument('--align_proj_dim', type=int, default=256, help='Projection MLP hidden dimension (default: embed_dim)')

    # PQ (Product Quantization) parameters
    parser.add_argument('--use_pq', type=str_to_bool, default=True, help='Use Pressure Level PQ Adapter instead of single codebook')
    parser.add_argument('--pq_num_subspaces', type=int, default=2, help='Number of sub codebooks for PQ (default: 14, must divide e_dim evenly)')
    # Note: pq_level_mapping is complex, can be added later if needed

    args = parser.parse_args()

    # set the peft_config based on method selection
    peft_config = None
    if args.peft_method is not None and args.r is not None and args.lora_alpha is not None:
        # PEFT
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

    trainer = Aurora_trainer(
        args.train_split, args.leadtime, peft_config, args.checkpoint_path, args.root_dir,
        args.mode, args.rollout_step, args.epochs, args.file_prefix, args.scheduler_type,
        args.warmup_ratio, args.batch_size, args.num_workers,
        codebook_size=args.codebook_size,
        reco_weight=args.reco_weight, softvq_entropy_weight=args.softvq_entropy_weight,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lora_checkpoint_path=args.lora_checkpoint_path,
        kmeans_path=args.kmeans_path,
        lr_codebook=args.lr_codebook,
        weight_decay_codebook=args.weight_decay_codebook, adam_beta2=args.adam_beta2,
        ema_decay=args.ema_decay, dead_code_steps=args.dead_code_steps,
        enable_dynamic_weights=args.enable_dynamic_weights,
        enable_monitoring=args.enable_monitoring,
        softvq_tau=args.softvq_tau,
        softvq_chunk_size_tokens=args.softvq_chunk_size_tokens,
        softvq_num_codebooks=args.softvq_num_codebooks,
        softvq_show_usage=args.softvq_show_usage,
        hybrid_init_ratio=args.hybrid_init_ratio,
        align_weight=args.align_weight,
        align_proj_dim=args.align_proj_dim,
        align_use=args.align_use,
        use_pq=args.use_pq,
        pq_num_subspaces=args.pq_num_subspaces,
        pq_level_mapping=None  # Can be extended later to support custom mappings
    )

    if args.mode=="train":
        assert args.file_prefix is not None, "Please enter the file_prefix!"
        trainer.main_process()
    elif args.mode=="testing":
        # assert args.checkpoint_path is not None, "Please enter the checkpoint path!"
        trainer.main_process()
    elif args.mode=="resume":
        assert args.checkpoint_path is not None, "Resume mode requires --checkpoint_path to be specified!"
        assert args.file_prefix is not None, "Please enter the file_prefix!"
        trainer.main_process()
    else:
        print(f"not support this mode: {args.mode}")

    print("All Done.")