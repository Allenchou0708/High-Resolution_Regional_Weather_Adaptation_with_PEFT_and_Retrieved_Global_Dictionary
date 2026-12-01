import sys
import argparse
import random
import logging
import os
import gc
from collections import deque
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
    from aurora.model.aurora_vq import AuroraSmallWithVQ, AuroraWithVQ
    VQ_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Aurora VQ model not available due to import error: {e}")
    AuroraSmallWithVQ = None
    AuroraWithVQ = None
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
from aurora.utils.codebook_analyzer import CodebookAnalyzer, TrainingMonitor
from aurora.utils.schedulers import (
    CosineAnnealingWarmupLR,
    CosineAnnealingWarmRestartsWithWarmup,
    WarmupLR,
)

from aurora.utils.metrics import my_rmse_val
from dataset import (
    ERA5_Global_Crop,
    Global_ERA5,
    Global_ERA5_1year,
    Global_ERA5_month,
    resolve_region_bounds,
)
from recall_eval import (
    DEFAULT_RECALL_K_LIST,
    evaluate_partitions_recall_protocol,
    evaluate_recall_from_pools,
    parse_recall_seeds,
)
from collections import defaultdict
import wandb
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
#   (5) dataset & dataloader setup for ERA5 (Global_ERA5_month / _1year / Global_ERA5)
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

    ERA5_DATASET_REGISTRY = {
        'month': Global_ERA5_month,
        '1year': Global_ERA5_1year,
        '5year': Global_ERA5,
    }

    @classmethod
    def resolve_era5_dataset_class(cls, era5_dataset: str):
        key = str(era5_dataset).lower()
        if key not in cls.ERA5_DATASET_REGISTRY:
            valid = ', '.join(sorted(cls.ERA5_DATASET_REGISTRY))
            raise ValueError(f"Unsupported era5_dataset={era5_dataset!r}. Choose from: {valid}")
        return cls.ERA5_DATASET_REGISTRY[key]

    def __init__(self, train_split, leadtime, peft_config, checkpoint_path, root_dir, mode, rollout_step, epochs, file_prefix, scheduler_type, warmup_ratio, batch_size, num_workers, codebook_size, reco_weight, softvq_entropy_weight, gradient_accumulation_steps, lora_checkpoint_path, kmeans_path, lr_codebook, weight_decay_codebook, adam_beta2, ema_decay, dead_code_steps, enable_dynamic_weights, enable_monitoring, softvq_tau, softvq_chunk_size_tokens, softvq_num_codebooks, softvq_show_usage, hybrid_init_ratio, align_weight, align_proj_dim, align_use, commit_weight=0.0, enable_recall_eval=True, recall_max_ref=16384, recall_max_query=4096, recall_max_batches=30, recall_seeds="20260508", recall_ref_ratio=0.8, rag_min_perplexity=800.0, rag_min_coverage=0.90, recall_early_stop_patience=1, enable_rag_early_stop=True, step_eval_interval=1000, metric_log_interval=100, perplexity_stop_window=50, era5_dataset='month', aurorabig=False, lora_peft_method=None, lora_r=None, lora_alpha=None, region=None, lat_min=None, lat_max=None, lon_min=None, lon_max=None):
        self.train_split = train_split
        self.leadtime=leadtime
        self.mode = mode
        self.aurorabig = aurorabig
        self.rollout_step=rollout_step
        self.epochs = epochs
        self.epoch = 0
        self.peft_config = peft_config
        self.scheduler_type = scheduler_type
        self.warmup_ratio = warmup_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.era5_dataset = str(era5_dataset).lower()
        self._era5_dataset_class = self.resolve_era5_dataset_class(self.era5_dataset)
        self.region = region
        self.region_bounds = resolve_region_bounds(
            region=region, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max
        )
        if self.region_bounds is not None:
            self.lat_min = self.region_bounds["lat_min"]
            self.lat_max = self.region_bounds["lat_max"]
            self.lon_min = self.region_bounds["lon_min"]
            self.lon_max = self.region_bounds["lon_max"]
        else:
            self.lat_min = self.lat_max = self.lon_min = self.lon_max = None
        self.lora_checkpoint_path = lora_checkpoint_path
        self.lora_peft_method = (lora_peft_method or "lora_full_dec").lower() if lora_checkpoint_path else None
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.kmeans_path = kmeans_path
        self.hybrid_init_ratio = hybrid_init_ratio  # Ratio for hybrid init (0.5 = 50% K-means + 50% Random)
        self.codebook_size = codebook_size
        self.reco_weight = reco_weight
        self.softvq_entropy_weight = softvq_entropy_weight
        self.commit_weight = float(commit_weight)
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.align_use = align_use  # Master switch for align loss functionality
        # Hardcoded teacher model settings (public Aurora checkpoint, non-VQ)
        self.align_teacher_repo = "microsoft/aurora"
        self.align_teacher_checkpoint = "aurora-0.25-pretrained.ckpt"
        self.align_weight = align_weight
        self.align_proj_dim = align_proj_dim

        # Official (non-VQ) Aurora baseline for testing comparison
        # - When mode == "testing", we optionally run an additional forward pass
        #   through the original Aurora model (no SoftVQAdapter or new params)
        #   on the SAME test dataset, to export an "OFFICIAL" RMSE column.
        self.enable_official_baseline = (self.mode == "testing")
        self.official_model = None
        self._official_metrics_for_rmse = None

        # codebook/optimizer specific configs
        self.lr_codebook = lr_codebook if lr_codebook is not None else 2e-3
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
        # Per-epoch VQ stats (aligned 1:1 with reco/vq/latent/lr inside train_epoch)
        self.epoch_perplexities = []  # Mean perplexity over batches in epoch (nan if unavailable)
        self.epoch_coverages = []  # Fraction of codebook used ≥1x in epoch: unique_indices / codebook_size
        # Codebook recall@K (Testing A: teacher=z_proj, student=z_q)
        self.enable_recall_eval = bool(enable_recall_eval)
        self.recall_max_ref = int(recall_max_ref)
        self.recall_max_query = int(recall_max_query)
        self.recall_max_batches = int(recall_max_batches)
        self.recall_seeds = parse_recall_seeds(recall_seeds)
        self.recall_ref_ratio = float(recall_ref_ratio)
        self.epoch_recall_at_1 = []
        self.epoch_recall_at_10 = []
        self.epoch_recall_at_50 = []
        self.val_loader = None

        # RAG-oriented early stopping & checkpoint selection
        self.rag_min_perplexity = float(rag_min_perplexity)
        self.rag_min_coverage = float(rag_min_coverage)
        self.recall_early_stop_patience = int(recall_early_stop_patience)
        self.enable_rag_early_stop = bool(enable_rag_early_stop)
        self.step_eval_interval = int(step_eval_interval)
        self.metric_log_interval = int(metric_log_interval)
        self.perplexity_stop_window = int(perplexity_stop_window)
        self._best_rag_recall_at_10 = -1.0
        self._best_rag_epoch = None
        self._best_rag_step = None
        self._last_distribution_step = None
        self._stop_training = False
        self._recent_perplexities = deque(maxlen=max(1, self.perplexity_stop_window))
        self._step_eval_perp_sum = 0.0
        self._step_eval_perp_count = 0
        self._metric_log_perp_sum = 0.0
        self._metric_log_perp_count = 0
        self._metric_log_reco_sum = 0.0
        self._metric_log_reco_count = 0
        self._metric_log_vq_sum = 0.0
        self._metric_log_vq_count = 0
        self._metric_log_used_sum = 0.0
        self._metric_log_used_count = 0
        self.step_recall_at_10 = []
        self.step_recall_at_steps = []
        # Step-interval metrics (primary reporting unit; one entry per metric_log_interval)
        self.step_metric_steps = []
        self.step_metric_reco_losses = []
        self.step_metric_vq_losses = []
        self.step_metric_perplexities = []
        self.step_metric_coverages = []
        self.step_metric_used_codes = []
        self.step_metric_recall_at_1 = []
        self.step_metric_recall_at_10 = []
        self.step_metric_recall_at_50 = []

        # Wandb will be initialized in main_process after logger is set up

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
    # Wandb setup: initialize wandb for experiment tracking
    # --------------------------------------------------------
    def _setup_wandb(self):
        """Initialize wandb for experiment tracking"""
        try:
            self.wandb = wandb.init(
                entity="30033allen-national-chengchi-university",
                project="Aurora_Stage1",
                name=f"{self.file_prefix}",
                config={
                    "mode": self.mode,
                    "codebook_size": self.codebook_size,
                    "reco_weight": self.reco_weight,
                    "softvq_entropy_weight": self.softvq_entropy_weight,
                    "softvq_tau": self.softvq_tau,
                    "lr_codebook": self.lr_codebook,
                    "weight_decay_codebook": self.weight_decay_codebook,
                    "adam_beta2": self.adam_beta2,
                    "ema_decay": self.ema_decay,
                    "dead_code_steps": self.dead_code_steps,
                    "scheduler_type": self.scheduler_type,
                    "warmup_ratio": self.warmup_ratio,
                    "batch_size": self.batch_size,
                    "epochs": self.epochs,
                    "era5_dataset": self.era5_dataset,
                    "region": self.region,
                    "lat_min": self.lat_min,
                    "lat_max": self.lat_max,
                    "lon_min": self.lon_min,
                    "lon_max": self.lon_max,
                    "leadtime": self.leadtime,
                    "rollout_step": self.rollout_step,
                },
            )
        except Exception as e:
            self.logger.warning(f"Failed to initialize wandb: {e}")
            self.wandb = None

    # --------------------------------------------------------
    # LR scheduler factory: choose schedule type by name
    # --------------------------------------------------------
    def _create_scheduler(self, optimizer, total_steps):
        if self.scheduler_type in ["none", "constant"]:
            return None
        if self.scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.epochs)
        elif self.scheduler_type == "cosine_warmup":
            # Mainstream cosine schedule with a linear warmup phase.
            # - warmup_steps: derived only from warmup_ratio
            # - effective_total_steps: full training length (no project-specific scaling)
            # - min_lr: small fraction of base LR (non-zero to keep training stable)
            warmup_steps = int(total_steps * self.warmup_ratio)
            warmup_steps = max(1, min(warmup_steps, max(1, total_steps - 2)))

            effective_total_steps = max(warmup_steps + 2, min(total_steps, total_steps))

            # min_lr must stay below base LR (avoid reverse LR climb when lr_codebook is small)
            min_lr = max(float(self.lr_codebook) * 0.05, 1e-7)
            return CosineAnnealingWarmupLR(
                optimizer,
                warmup_steps,
                effective_total_steps,
                min_lr=min_lr,
            )
        elif self.scheduler_type == "cosine_warmrestarts":
            # CosineWarmRestarts: T0=5% of total steps, T_mult=2, with warmup
            warmup_steps = int(total_steps * self.warmup_ratio)
            T_0 = int(total_steps * 0.05)  # T0 = 5% of total steps
            T_mult = 2
            eta_min = max(float(self.lr_codebook) * 0.05, 1e-7)
            return CosineAnnealingWarmRestartsWithWarmup(optimizer, warmup_steps, T_0, T_mult=T_mult, eta_min=eta_min)
        elif self.scheduler_type == "warmup":
            warmup_steps = int(total_steps * self.warmup_ratio)
            return WarmupLR(optimizer, warmup_steps)
        elif self.scheduler_type == "step":
            # Decay half-way through training by default (so step schedule is meaningful for short runs).
            step_size = max(1, int(self.epochs // 2))
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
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

        if not VQ_AVAILABLE:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if self.aurorabig:
            if AuroraWithVQ is None:
                raise ImportError("AuroraWithVQ (13B) is not available. Please check your imports.")
            if log_flag: self.logger.info("Using Aurora 13B (512-dim) backbone with SoftVQ quantizer (encoder -> SoftVQ -> backbone -> decoder).")
        else:
            if AuroraSmallWithVQ is None:
                raise ImportError("AuroraSmallWithVQ is not available. Please check your imports.")
            if log_flag: self.logger.info("Using AuroraSmall (256-dim) backbone with SoftVQ quantizer (encoder -> SoftVQ -> backbone -> decoder).")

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
        # Select model class based on aurorabig flag
        if self.aurorabig:
            ModelClass = AuroraWithVQ
        else:
            ModelClass = AuroraSmallWithVQ

        self.model = ModelClass(
            codebook_size=self.codebook_size,
            vq_sigma=0.0,
            use_lora=False,
            autocast=True,
            enable_align_loss=self.align_use,
            align_proj_dim=self.align_proj_dim,
            align_teacher_model=align_teacher_model,
            align_target_dim=align_target_dim,
        ).to('cpu')  # to CPU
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

        # to GPU
        if load_weights and self.checkpoint_path:
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            torch.cuda.empty_cache()
            gc.collect()
        elif load_weights and self.mode != "testing" and self.checkpoint_path is None:
            if self.aurorabig:
                checkpoint_name = "aurora-0.25-pretrained.ckpt"
            else:
                checkpoint_name = "aurora-0.25-small-pretrained.ckpt"
            self.model.load_checkpoint("microsoft/aurora", checkpoint_name)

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

        if not VQ_AVAILABLE:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if self.aurorabig:
            if AuroraWithVQ is None:
                raise ImportError("AuroraWithVQ (13B) is not available. Please check your imports.")
            if log_flag: self.logger.info("Using Aurora 13B (512-dim) backbone with SoftVQ quantizer for PEFT (encoder -> SoftVQ -> backbone -> decoder).")
        else:
            if AuroraSmallWithVQ is None:
                raise ImportError("AuroraSmallWithVQ is not available. Please check your imports.")
            if log_flag: self.logger.info("Using AuroraSmall (256-dim) backbone with SoftVQ quantizer for PEFT (encoder -> SoftVQ -> backbone -> decoder).")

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
        # Select model class based on aurorabig flag
        if self.aurorabig:
            ModelClass = AuroraWithVQ
        else:
            ModelClass = AuroraSmallWithVQ

        self.model = ModelClass(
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
        if log_flag:
            if self.aurorabig:
                checkpoint_name = "aurora-0.25-pretrained.ckpt"
            else:
                checkpoint_name = "aurora-0.25-small-pretrained.ckpt"
            self.model.load_checkpoint("microsoft/aurora", checkpoint_name)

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

            # Restore epoch first (needed for global_step estimation if missing)
            if 'epoch' in checkpoint:
                # Resume mode: continue from checkpoint's epoch (no +1)
                # Testing mode: start from checkpoint's epoch + 1 (for inference)
                if self.mode == "resume":
                    self.epoch = checkpoint['epoch']  # Resume from the same epoch
                else:
                    self.epoch = checkpoint['epoch'] + 1

            # Restore global_step (needed for scheduler state verification)
            if 'global_step' in checkpoint:
                self.global_step = int(checkpoint['global_step'])
                if log_flag:
                    self.logger.info(f"Restored global_step: {self.global_step}")
            else:
                if hasattr(self, 'train_loader') and len(self.train_loader) > 0:
                    # epoch is 0-indexed and represents last completed epoch
                    # So total steps = (epoch + 1) * batches_per_epoch
                    estimated_steps = int(self.epoch + 1) * len(self.train_loader)
                    self.global_step = estimated_steps
                    if log_flag:
                        self.logger.warning(f"Checkpoint missing global_step, estimated from epoch: {self.global_step} (epoch {self.epoch+1} * {len(self.train_loader)} batches)")
                else:
                    if log_flag:
                        self.logger.warning(f"Checkpoint missing global_step and cannot estimate. Starting from global_step=0")

            # Restore optimizer state (must be after model state_dict is loaded)
            if hasattr(self, 'optimizer') and 'optimizer_state_dict' in checkpoint:
                optimizer_state_dict = checkpoint['optimizer_state_dict']
                # Check if optimizer state is not empty
                if optimizer_state_dict and len(optimizer_state_dict) > 0:
                    try:
                        self.optimizer.load_state_dict(optimizer_state_dict)
                        if log_flag:
                            self.logger.info("Restored optimizer state")
                            # Verify optimizer state was actually loaded
                            has_state = any(
                                len(self.optimizer.state.get(p, {})) > 0
                                for group in self.optimizer.param_groups
                                for p in group['params']
                            )
                            if not has_state:
                                self.logger.warning("Optimizer state_dict loaded but optimizer.state is still empty. This may indicate a parameter mismatch.")
                    except Exception as e:
                        if log_flag:
                            self.logger.error(f"Failed to restore optimizer state: {e}")
                            self.logger.warning("Continuing with fresh optimizer state (may affect training continuity)")
                            # Log parameter group mismatch details
                            if 'param_groups' in str(e) or 'state' in str(e):
                                self.logger.warning("  This error often indicates parameter group mismatch between saved and current optimizer.")
                                self.logger.warning(f"  Current optimizer has {len(self.optimizer.param_groups)} param groups with {sum(len(g['params']) for g in self.optimizer.param_groups)} params")
                                if optimizer_state_dict and 'param_groups' in optimizer_state_dict:
                                    saved_groups = len(optimizer_state_dict.get('param_groups', []))
                                    self.logger.warning(f"  Saved checkpoint has {saved_groups} param groups")
                else:
                    if log_flag:
                        self.logger.warning("Checkpoint contains empty optimizer state. Starting with fresh optimizer state.")
            # Note: GradScaler removed (using FP32), so skip scaler loading
            # if hasattr(self, 'scaler') and 'scaler_state_dict' in checkpoint:
            #     self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

            # Restore scheduler state (must be after optimizer and global_step are restored)
            if hasattr(self, 'scheduler') and 'scheduler_state_dict' in checkpoint:
                try:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    if log_flag:
                        self.logger.info("Restored scheduler state")
                        # Verify scheduler state consistency for warmup schedulers
                        if self.mode == "resume" and self.scheduler_type in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                            # For warmup schedulers, verify they can use global_step correctly
                            if hasattr(self.scheduler, 'last_epoch'):
                                if log_flag:
                                    self.logger.info(f"Scheduler last_epoch: {self.scheduler.last_epoch}, global_step: {self.global_step}")
                except Exception as e:
                    if log_flag:
                        self.logger.error(f"Failed to restore scheduler state: {e}")
                        self.logger.warning("Continuing with fresh scheduler state (may affect learning rate schedule)")

            # Restore training/validation losses
            if 'mean_training_losses' in checkpoint:
                self.mean_training_losses = checkpoint['mean_training_losses']
            if 'mean_validating_losses' in checkpoint:
                self.mean_validating_losses = checkpoint['mean_validating_losses']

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
    # columns are OFFICIAL / VQ_OFF / VQ_ON (if available),
    # matching and extending the original baseline CSV row structure.
    # --------------------------------------------------------
    def _metric_rmse(self, log_flag, vq_off_metrics=None, official_metrics=None):
        # Currently my_rmse_val returns "total RMSE accumulated over batch/time within one rollout step",
        # here we divide by test sample count to get average RMSE per sample.
        total_sample = len(self.test_dataset)

        # ---------------- OFFICIAL (non-VQ Aurora) ----------------
        metric_step_official = None
        if official_metrics is not None and len(official_metrics) > 0:
            step_idx = 0
            if (
                step_idx < len(official_metrics)
                and official_metrics[step_idx]
                and "my_rmse" in official_metrics[step_idx]
            ):
                metric_step_official = {}
                for key in self.vars["surf_vars"]:
                    metric_step_official[key] = (
                        official_metrics[step_idx]["my_rmse"]["surf_vars"][key].item()
                        / total_sample
                    )
                for key in self.vars["atmos_vars"]:
                    for idx, level in enumerate(self.atmos_levels):
                        metric_step_official[f"{key}_{level}"] = (
                            official_metrics[step_idx]["my_rmse"]["atmos_vars"][key][
                                idx
                            ].item()
                            / total_sample
                        )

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
        if metric_step_official is not None and len(metric_step_official) > 0:
            data_for_df["OFFICIAL"] = metric_step_official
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
        # Use official baseline metrics if they were collected during testing.
        official_metrics = getattr(self, "_official_metrics_for_rmse", None)
        self._metric_rmse(
            log_flag,
            vq_off_metrics=vq_off_metrics,
            official_metrics=official_metrics,
        )

    # --------------------------------------------------------
    # Initialize OFFICIAL (non-VQ) Aurora model for baseline testing.
    # This loads the public Aurora checkpoint with NO SoftVQAdapter.
    # --------------------------------------------------------
    def _init_official_model_for_testing(self, log_flag):
        if not self.enable_official_baseline:
            return
        if hasattr(self, "official_model") and self.official_model is not None:
            return

        try:
            if log_flag:
                self.logger.info(
                    f"Initializing OFFICIAL Aurora model for baseline testing "
                    f"from {self.align_teacher_repo}/{self.align_teacher_checkpoint}"
                )
            official_model = Aurora(use_lora=False, autocast=False)
            official_model.load_checkpoint(
                self.align_teacher_repo, self.align_teacher_checkpoint
            )
            official_model.eval()
            for p in official_model.parameters():
                p.requires_grad = False
            self.official_model = official_model.to(self.device)
        except Exception as e:
            self.logger.error(
                f"Failed to initialize OFFICIAL Aurora baseline model: {e}"
            )
            self.official_model = None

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
                kmeans_path = str(self.kmeans_path)
                if kmeans_path.lower().endswith(".npz"):
                    npz_data = np.load(kmeans_path, allow_pickle=True)
                    if "centers" in npz_data:
                        kmeans = np.asarray(npz_data["centers"], dtype=np.float32)
                    else:
                        raise KeyError(f"NPZ missing 'centers' key: {kmeans_path}")
                    if log_flag:
                        lora_tag = str(npz_data["lora_tag"].tolist()) if "lora_tag" in npz_data else "unknown"
                        self.logger.info(
                            f"[K-means Init] Loaded NPZ centers from {kmeans_path} (lora_tag={lora_tag})"
                        )
                else:
                    kmeans = np.load(kmeans_path)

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

        # Initialize wandb for training mode (after logger is set up)
        if self.mode == "train":
            self._setup_wandb()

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

            self._setup_global_era5_loaders()

            self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)
            # SoftVQ: uses entropy as quantization loss; weight controlled by softvq_entropy_weight
            # L_align: semantic alignment loss, weight controlled by align_weight
            self.criterion = AuroraVQLoss(
                reco_weight=self.reco_weight,
                vq_weight=self.softvq_entropy_weight,
                align_weight=self.align_weight if self.align_use else 0.0,
                commit_weight=self.commit_weight,
            )
            if log_flag:
                self.logger.info(
                    f"Commit loss weight: {self.commit_weight} (compares z_proj vs z_q, not encoder output)"
                )
                self.logger.info(
                    f"RAG objective: max recall@10 | hard stop: perplexity<{self.rag_min_perplexity:.0f} "
                    f"(rolling window={self.perplexity_stop_window}) "
                    f"| lightweight metrics every {self.metric_log_interval} steps "
                    f"(Reco/Perp/Coverage/Used) "
                    f"| recall eval + distribution PNG every {self.step_eval_interval} steps "
                    f"or recall drop below best | soft warn: coverage<{self.rag_min_coverage:.0%} "
                    f"| recall early-stop patience={self.recall_early_stop_patience} recall-eval interval(s)"
                )
                self.logger.info(
                    f"Total Loss = {self.reco_weight}*reco + {self.softvq_entropy_weight}*entropy "
                    f"+ {self.commit_weight}*commit (tau={self.softvq_tau})"
                )

            if log_flag: self.logger.info(f"Using scheduler: {self.scheduler_type}")
            if log_flag: self.logger.info(f"Codebook LR: {self.lr_codebook}")

            # Quick VQ sanity at training start (finetune mode)
            try:
                if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                    cb = self.model.aurora_vq.softvq.embedding
                    if cb.dim() == 3:
                        codebook_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                    else:
                        codebook_size = int(cb.shape[0])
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
                    patch = int(getattr(self.model, "patch_size", 4))
                    label_batch = label_batch.crop(patch)
                    with torch.inference_mode():
                        label_norm_init = label_batch.normalise(surf_stats=self.model.surf_stats)
                        _, loss_dict_init = self.criterion(pred_init, label_norm_init, vq_loss_t, vq_stats)
                        vq_loss_init = float(loss_dict_init.get('vq_loss', 0.0))
                        reco_loss_init = float(loss_dict_init.get('reco_loss', 0.0))
                    perplexity_init = self._perplexity_from_stats(vq_stats)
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
                if self._stop_training:
                    if log_flag:
                        self.logger.info(
                            f"Training stopped early at epoch {self.epoch+1}, global_step={self.global_step}"
                        )
                    break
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

                if self.enable_recall_eval and self.step_eval_interval <= 0:
                    if log_flag:
                        self.logger.info(f"Computing codebook recall@K for epoch {self.epoch+1}...")
                    recall_result = self._compute_codebook_recall()
                    if recall_result is not None:
                        gr = recall_result["global"]["recall"]
                        self.epoch_recall_at_1.append(float(gr["recall@1"]))
                        self.epoch_recall_at_10.append(float(gr["recall@10"]))
                        self.epoch_recall_at_50.append(float(gr["recall@50"]))
                        self._update_best_rag_checkpoint(log_flag)
                    elif log_flag:
                        self.logger.warning(f"Failed to compute recall for epoch {self.epoch+1}")

                self.save_model_checkpoint(log_flag)
                self._write_epoch_summary(log_flag)

                if self._stop_training:
                    break

                # Epoch-end collapse check only (recall/perplexity early stop handled per step interval)
                try:
                    vq_stats_for_check = None
                    if hasattr(self, 'last_train_vq_aggregate') and self.last_train_vq_aggregate:
                        vq_stats_for_check = {
                            'perplexity': self.last_train_vq_aggregate.get('perplexity', None),
                            'vq_loss': self.last_train_vq_aggregate.get('vq_loss', None),
                        }

                    should_stop, reason = self._should_early_stop(vq_stats=vq_stats_for_check)
                    if should_stop:
                        if log_flag:
                            self.logger.error(f"[Early Stop] {reason}")
                            self.logger.error("Stopping training to prevent further degradation.")
                            self._log_rag_best_use_hint(log_flag)
                        break
                except Exception as e:
                    if log_flag:
                        self.logger.warning(f"Failed to check early stopping: {e}")

            self._write_epoch_summary(log_flag)
            self._log_rag_best_use_hint(log_flag)
            try:
                self._generate_codebook_report_md(log_flag)
            except Exception:
                pass

        elif self.mode == "resume":
            # Resume training mode: continue training from checkpoint
            if not self.checkpoint_path:
                raise ValueError("Resume mode requires --checkpoint_path to be specified")

            if log_flag: self.logger.info(f"=== Resume Training Mode ===")
            if log_flag: self.logger.info(f"Loading checkpoint from: {self.checkpoint_path}")

            # 1. Load model architecture (don't load weights, will load from checkpoint)
            if log_flag: self.logger.info("Using codebook-only training mode")
            self._load_model(log_flag, load_optimizer_state=False, load_weights=False)

            self.model = self.model.to(self.device)

            # 2. LoRA merge and freeze (only if LoRA checkpoint provided)
            if self.lora_checkpoint_path is not None:
                self._merge_lora_and_freeze(log_flag)

            # 3. Setup optimizer and scheduler (must setup before loading state)
            # Include VQ-related parameters and alignment projection
            vq_params = [p for n, p in self.model.named_parameters() if p.requires_grad and ("aurora_vq" in n or "align_projection" in n)]
            param_groups = []
            if vq_params:
                param_groups.append({
                    'params': vq_params,
                    'lr': self.lr_codebook,
                    'weight_decay': self.weight_decay_codebook
                })

            beta2 = self.adam_beta2 if self.adam_beta2 is not None else 0.95
            self.optimizer = torch.optim.AdamW(param_groups, betas=(0.9, beta2))

            self._setup_global_era5_loaders()

            # Setup scheduler
            self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)

            # Setup criterion
            self.criterion = AuroraVQLoss(
                reco_weight=self.reco_weight,
                vq_weight=self.softvq_entropy_weight,
                align_weight=self.align_weight if self.align_use else 0.0,
                commit_weight=self.commit_weight,
            )
            if log_flag:
                self.logger.info(
                    f"Commit loss weight: {self.commit_weight} (compares z_proj vs z_q, not encoder output)"
                )

            # 4. Load checkpoint (including model weights, optimizer state, scheduler state, etc.)
            self._load_checkpoint(log_flag)

            # 4.5. Load epoch-level statistics from summary file (if available)
            self._load_epoch_summary(log_flag)

            # 4.5.1. Verify epoch statistics consistency with checkpoint epoch
            # checkpoint['epoch'] is the last completed epoch (0-indexed)
            # So we should have (checkpoint['epoch'] + 1) epochs of statistics
            expected_epoch_count = self.epoch + 1
            if len(self.epoch_reco_losses) > 0:  # Only verify if statistics were loaded
                if len(self.epoch_reco_losses) != expected_epoch_count:
                    if len(self.epoch_reco_losses) > expected_epoch_count:
                        # Too many statistics: truncate to match checkpoint
                        if log_flag:
                            self.logger.warning(
                                f"Epoch statistics mismatch: checkpoint epoch={self.epoch+1}, "
                                f"but found {len(self.epoch_reco_losses)} epochs of statistics. "
                                f"Truncating to match checkpoint."
                            )
                        self.epoch_reco_losses = self.epoch_reco_losses[:expected_epoch_count]
                        self.epoch_vq_losses = self.epoch_vq_losses[:expected_epoch_count]
                        self.epoch_latent_l2_diffs = self.epoch_latent_l2_diffs[:expected_epoch_count]
                        self.epoch_lrs = self.epoch_lrs[:expected_epoch_count]
                        if len(self.epoch_perplexities) > expected_epoch_count:
                            self.epoch_perplexities = self.epoch_perplexities[:expected_epoch_count]
                        if len(self.epoch_coverages) > expected_epoch_count:
                            self.epoch_coverages = self.epoch_coverages[:expected_epoch_count]
                        if len(self.epoch_rmse_values) > expected_epoch_count:
                            self.epoch_rmse_values = self.epoch_rmse_values[:expected_epoch_count]
                        if len(self.epoch_recall_at_10) > expected_epoch_count:
                            self.epoch_recall_at_10 = self.epoch_recall_at_10[:expected_epoch_count]
                        if len(self.epoch_recall_at_1) > expected_epoch_count:
                            self.epoch_recall_at_1 = self.epoch_recall_at_1[:expected_epoch_count]
                        if len(self.epoch_recall_at_50) > expected_epoch_count:
                            self.epoch_recall_at_50 = self.epoch_recall_at_50[:expected_epoch_count]
                    else:
                        # Too few statistics: warn but don't truncate (may be incomplete summary file)
                        if log_flag:
                            self.logger.warning(
                                f"Epoch statistics incomplete: checkpoint epoch={self.epoch+1}, "
                                f"but found only {len(self.epoch_reco_losses)} epochs of statistics. "
                                f"This may indicate an incomplete summary file. Continuing with available statistics."
                            )
                else:
                    if log_flag:
                        self.logger.info(
                            f"Epoch statistics verified: checkpoint epoch={self.epoch+1}, "
                            f"found {len(self.epoch_reco_losses)} epochs of statistics (match ✓)"
                        )

            # 4.6. If checkpoint missing global_step, estimate from epoch and train_loader
            if self.global_step == 0 and hasattr(self, 'train_loader') and len(self.train_loader) > 0:
                # epoch is 0-indexed and represents last completed epoch
                # So total steps = (epoch + 1) * batches_per_epoch
                estimated_steps = int(self.epoch + 1) * len(self.train_loader)
                self.global_step = estimated_steps
                if log_flag:
                    self.logger.warning(f"Checkpoint missing global_step, estimated from epoch: {self.global_step} (epoch {self.epoch+1} * {len(self.train_loader)} batches)")

            # 5. Update SoftVQ parameters to ensure CLI parameters take effect
            # Update tau and other SoftVQ parameters if they exist
            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                if hasattr(self.model.aurora_vq.softvq, 'tau'):
                    self.model.aurora_vq.softvq.tau = self.softvq_tau
                if hasattr(self.model.aurora_vq, 'chunk_size_tokens'):
                    self.model.aurora_vq.chunk_size_tokens = self.softvq_chunk_size_tokens
                if log_flag:
                    self.logger.info(f"Updated SoftVQ parameters: tau={self.softvq_tau}, chunk_size_tokens={self.softvq_chunk_size_tokens}")

            # 6. Update criterion's vq_weight (ensure CLI parameters take effect)
            if hasattr(self, 'criterion') and hasattr(self.criterion, 'vq_weight'):
                self.criterion.vq_weight = self.softvq_entropy_weight
                if log_flag:
                    self.logger.info(f"Updated criterion vq_weight: {self.softvq_entropy_weight}")

            # 7. Load codebook if kmeans_path provided (after loading checkpoint, to allow override)
            if self.kmeans_path is not None:
                if log_flag: self.logger.info("Loading k-means codebook (will override checkpoint codebook)")
                self._load_codebook(log_flag)

            # 8. Initialize codebook trackers (after loading checkpoint)
            self._init_codebook_trackers()

            # 9. For step-based schedulers, verify scheduler state is correct
            if hasattr(self, 'scheduler') and self.scheduler is not None:
                # For warmup schedulers, they use global_step internally
                # For epoch-based schedulers, they use last_epoch
                if self.scheduler_type in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                    # These schedulers step per batch, so they should use global_step
                    if log_flag:
                        self.logger.info(f"Scheduler state restored. Current global_step: {self.global_step} (scheduler will use this for warmup schedulers)")
                        # Verify that scheduler's internal step matches global_step for warmup schedulers
                        # Note: Some warmup schedulers may store step count internally
                        if hasattr(self.scheduler, 'last_epoch'):
                            # For warmup schedulers, last_epoch might represent the step count
                            expected_step_for_warmup = self.global_step
                            if log_flag:
                                self.logger.info(f"Scheduler last_epoch: {self.scheduler.last_epoch}, expected step: {expected_step_for_warmup}")
                elif hasattr(self.scheduler, 'last_epoch'):
                    # These schedulers step per epoch
                    # For epoch-based schedulers, last_epoch should match the number of completed epochs
                    # checkpoint['epoch'] is 0-indexed, so completed epochs = epoch + 1
                    expected_last_epoch = self.epoch + 1
                    if log_flag:
                        self.logger.info(f"Scheduler state restored. Current scheduler last_epoch: {self.scheduler.last_epoch} (expected: {expected_last_epoch} for {self.epoch+1} completed epochs)")
                        # Verify consistency
                        if self.scheduler.last_epoch != expected_last_epoch:
                            if log_flag:
                                self.logger.warning(
                                    f"Scheduler last_epoch ({self.scheduler.last_epoch}) doesn't match checkpoint epoch ({expected_last_epoch}). "
                                    f"This may cause incorrect learning rate scheduling. Attempting to correct..."
                                )
                            # Try to correct scheduler state if possible
                            # Note: This is scheduler-dependent, so we log a warning but don't force correction
                            # The scheduler.load_state_dict() should have restored the correct state
                            # If there's a mismatch, it might be due to scheduler implementation differences

            if log_flag:
                self.logger.info("=" * 60)
                self.logger.info("RESUME MODE STATE VERIFICATION")
                self.logger.info("=" * 60)
                self.logger.info(f"Resumed from epoch {self.epoch+1} (0-indexed: {self.epoch}), global_step: {self.global_step}")
                self.logger.info(f"Previous training losses: {self.mean_training_losses[-5:] if len(self.mean_training_losses) > 0 else 'N/A'}")

                # Verify optimizer state
                if hasattr(self, 'optimizer'):
                    current_lr = self.optimizer.param_groups[0]['lr'] if len(self.optimizer.param_groups) > 0 else 'N/A'
                    self.logger.info(f"Optimizer LR: {current_lr}")
                    # Check if optimizer has state (momentum, etc.)
                    has_optimizer_state = any(len(group['params']) > 0 and any(self.optimizer.state.get(p) is not None for p in group['params']) for group in self.optimizer.param_groups)
                    self.logger.info(f"Optimizer state restored: {has_optimizer_state}")

                # Verify scheduler state
                if hasattr(self, 'scheduler') and self.scheduler is not None:
                    if hasattr(self.scheduler, 'last_epoch'):
                        self.logger.info(f"Scheduler last_epoch: {self.scheduler.last_epoch}")
                    if hasattr(self.scheduler, 'base_lrs'):
                        self.logger.info(f"Scheduler base_lrs: {self.scheduler.base_lrs}")
                    if self.scheduler_type in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                        self.logger.info(f"Warmup scheduler will use global_step: {self.global_step} for next step")

                # Verify epoch statistics
                self.logger.info(f"Epoch statistics: reco_losses={len(self.epoch_reco_losses)}, vq_losses={len(self.epoch_vq_losses)}, rmse_values={len(self.epoch_rmse_values)}")

                self.logger.info(f"SoftVQ Parameters: tau={self.softvq_tau}, entropy_weight={self.softvq_entropy_weight}")
                if self.align_use:
                    self.logger.info(f"Total Loss (SoftVQ+L_align) = {self.reco_weight} * reco_loss + {self.softvq_entropy_weight} * entropy_loss + {self.align_weight} * align_loss (tau:{self.softvq_tau})")
                else:
                    self.logger.info(f"Total Loss (SoftVQ) = {self.reco_weight} * reco_loss + {self.softvq_entropy_weight} * entropy_loss (tau:{self.softvq_tau})")
                self.logger.info(f"Using scheduler: {self.scheduler_type}")
                self.logger.info(f"Codebook LR: {self.lr_codebook}")
                if self.enable_dynamic_weights:
                    self.logger.info(f"Dynamic weights enabled: Will respect user-specified parameters (tau, entropy_weight)")
                else:
                    self.logger.info(f"Dynamic weights disabled: Using fixed parameters from CLI")
                self.logger.info("=" * 60)

            # 10. Continue training from next epoch after checkpoint
            # checkpoint['epoch'] is the last completed epoch, so we start from epoch + 1
            start_epoch = self.epoch + 1
            if start_epoch >= self.epochs:
                if log_flag:
                    self.logger.warning(f"Checkpoint epoch {self.epoch+1} >= total epochs {self.epochs}. No more training needed.")
                return

            # Final verification before starting training
            if log_flag:
                self.logger.info("=" * 60)
                self.logger.info("READY TO RESUME TRAINING")
                self.logger.info("=" * 60)
                self.logger.info(f"Will start from epoch {start_epoch+1} (0-indexed: {start_epoch})")
                self.logger.info(f"Current global_step: {self.global_step}")
                self.logger.info(f"Expected batches per epoch: {len(self.train_loader)}")

                # Verify critical states for training continuity
                if hasattr(self, 'optimizer') and len(self.optimizer.param_groups) > 0:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    self.logger.info(f"Current learning rate: {current_lr}")

                    # Verify optimizer has state (momentum, etc.)
                    param_group = self.optimizer.param_groups[0]
                    has_state = any(len(self.optimizer.state.get(p, {})) > 0 for p in param_group['params'])
                    self.logger.info(f"Optimizer has state (momentum/etc.): {has_state}")

                    if not has_state:
                        self.logger.warning("Optimizer state is empty! Training may not be continuous.")

                # Verify scheduler state
                if hasattr(self, 'scheduler') and self.scheduler is not None:
                    if self.scheduler_type in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                        self.logger.info(f"Scheduler type: {self.scheduler_type} (warmup, uses global_step)")
                        self.logger.info(f"  Next scheduler step will use global_step: {self.global_step}")
                    else:
                        self.logger.info(f"Scheduler type: {self.scheduler_type} (epoch-based)")
                        if hasattr(self.scheduler, 'last_epoch'):
                            self.logger.info(f"  Scheduler last_epoch: {self.scheduler.last_epoch}")
                            if self.scheduler.last_epoch == self.epoch + 1:
                                self.logger.info("  ✓ Scheduler state matches checkpoint epoch")
                            else:
                                self.logger.warning(f"cheduler last_epoch ({self.scheduler.last_epoch}) != checkpoint epoch ({self.epoch+1})")

                # Verify model state
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                self.logger.info(f"Model trainable parameters: {trainable_params:,}")

                # Verify epoch statistics
                if len(self.epoch_reco_losses) > 0:
                    self.logger.info(f"Epoch statistics: {len(self.epoch_reco_losses)} epochs loaded")
                    if len(self.epoch_reco_losses) == self.epoch + 1:
                        self.logger.info("  ✓ Epoch statistics match checkpoint epoch")
                    else:
                        self.logger.warning(f"Epoch statistics count ({len(self.epoch_reco_losses)}) != checkpoint epoch ({self.epoch+1})")

                self.logger.info("=" * 60)
                self.logger.info("CRITICAL: Ensure the following match original training:")
                self.logger.info(f"  1. Starting epoch: {start_epoch+1} (should be epoch 2 if checkpoint is epoch 1)")
                self.logger.info(f"  2. Global step: {self.global_step} (should be batches_per_epoch * completed_epochs)")
                self.logger.info(f"  3. Learning rate: {current_lr if hasattr(self, 'optimizer') and len(self.optimizer.param_groups) > 0 else 'N/A'}")
                self.logger.info(f"  4. Optimizer state: {'Restored' if has_state else 'Empty (may cause inconsistency)'}")
                self.logger.info("=" * 60)

            for epoch in range(start_epoch, self.epochs):
                self.epoch = epoch
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1}/{self.epochs} start (Resumed)")
                self.train_epoch()
                if log_flag: self.logger.info(f"Training Epoch {self.epoch+1} finished")
                if self._stop_training:
                    if log_flag:
                        self.logger.info(
                            f"Training stopped early at epoch {self.epoch+1}, global_step={self.global_step}"
                        )
                    break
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

                if self.enable_recall_eval and self.step_eval_interval <= 0:
                    if log_flag:
                        self.logger.info(f"Computing codebook recall@K for epoch {self.epoch+1}...")
                    recall_result = self._compute_codebook_recall()
                    if recall_result is not None:
                        gr = recall_result["global"]["recall"]
                        self.epoch_recall_at_1.append(float(gr["recall@1"]))
                        self.epoch_recall_at_10.append(float(gr["recall@10"]))
                        self.epoch_recall_at_50.append(float(gr["recall@50"]))
                        self._update_best_rag_checkpoint(log_flag)
                    elif log_flag:
                        self.logger.warning(f"Failed to compute recall for epoch {self.epoch+1}")

                self.save_model_checkpoint(log_flag)
                self._write_epoch_summary(log_flag)

                if self._stop_training:
                    break

                try:
                    vq_stats_for_check = None
                    if hasattr(self, 'last_train_vq_aggregate') and self.last_train_vq_aggregate:
                        vq_stats_for_check = {
                            'perplexity': self.last_train_vq_aggregate.get('perplexity', None),
                            'vq_loss': self.last_train_vq_aggregate.get('vq_loss', None),
                        }

                    should_stop, reason = self._should_early_stop(vq_stats=vq_stats_for_check)
                    if should_stop:
                        if log_flag:
                            self.logger.error(f"[Early Stop] {reason}")
                            self.logger.error("Stopping training to prevent further degradation.")
                            self._log_rag_best_use_hint(log_flag)
                        break
                except Exception as e:
                    if log_flag:
                        self.logger.warning(f"Failed to check early stopping: {e}")

                # Epoch-based schedulers (cosine, step, exponential) should be called per epoch
                # Warmup schedulers (cosine_warmup, warmup, cosine_warmrestarts) are called per batch in train_epoch()
                if self.scheduler is not None and self.scheduler_type not in ["cosine_warmup", "warmup", "cosine_warmrestarts"]:
                    self.scheduler.step()

            self._write_epoch_summary(log_flag)
            self._log_rag_best_use_hint(log_flag)
            try:
                self._generate_codebook_report_md(log_flag)
            except Exception:
                pass

            if log_flag: self.logger.info("Resume training completed.")

        if self.mode == "testing":
            if self.checkpoint_path:
                if log_flag: self.logger.info("Loading model for inference")
                self._load_model(log_flag, load_optimizer_state=False, load_weights=False)
            else:
                if log_flag: self.logger.info("Using official pretrained weights for testing")
                self._load_model(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            if self.lora_checkpoint_path is not None:
                self._merge_lora_and_freeze(log_flag)

            if self.checkpoint_path:
                self._load_checkpoint(log_flag)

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

            self.test_dataset = self._make_era5_dataset('test')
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
            # After RMSE CSV is written, generate a standalone
            # markdown report summarizing codebook usage & diversity.
            self._generate_codebook_report_md(log_flag)

    # --------------------------------------------------------
    # Checkpoint saver:
    # Persist model/optimizer/scheduler state, losses and global_step
    # so that training can be resumed and metrics analysed offline.
    # --------------------------------------------------------
    def save_model_checkpoint(self, log_flag, suffix=None):
        if suffix:
            saved_model_name = os.path.join(self.saved_model_dir, f"{self.file_prefix}_{suffix}.pth")
        else:
            saved_model_name = os.path.join(self.saved_model_dir, f"{self.file_prefix}_{self.epoch+1}.pth")
        epoch = int(self.epoch)
        mean_training_losses = [float(loss) for loss in self.mean_training_losses]
        mean_validating_losses = [float(loss) for loss in self.mean_validating_losses]

        # Verify optimizer state before saving
        optimizer_state_dict = None
        if hasattr(self, 'optimizer') and self.optimizer is not None:
            try:
                optimizer_state_dict = self.optimizer.state_dict()
                # Check if optimizer has actual state (not just empty dict)
                has_state = any(
                    len(self.optimizer.state.get(p, {})) > 0
                    for group in self.optimizer.param_groups
                    for p in group['params']
                )
                if not has_state and log_flag:
                    self.logger.warning(f"Saving checkpoint with empty optimizer state at epoch {epoch+1}. This may cause issues when resuming.")
            except Exception as e:
                if log_flag:
                    self.logger.error(f"Failed to get optimizer state_dict: {e}")

        model_state = self.model.state_dict()
        stage1_vq_proj_keys = [
            k for k in model_state
            if k.startswith("aurora_vq.pre_ln.") or k.startswith("aurora_vq.pre_proj.")
        ]
        checkpoint = {
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer_state_dict if optimizer_state_dict is not None else {},
            # Note: GradScaler removed (using FP32), so skip scaler saving
            # 'scaler_state_dict': self.scaler.state_dict(),
            'epoch': epoch,
            'scheduler_state_dict': self.scheduler.state_dict() if hasattr(self, 'scheduler') and self.scheduler is not None else {},
            'mean_training_losses': mean_training_losses,
            'mean_validating_losses': mean_validating_losses,
            'global_step': int(self.global_step),  # Save global_step for resume
            'stage1_feature_space': 'pre_ln_pre_proj_l2',
            'stage1_vq_proj_keys': stage1_vq_proj_keys,
            'lora_checkpoint_path': self.lora_checkpoint_path,
            'kmeans_path': self.kmeans_path,
            'codebook_size': int(self.codebook_size),
            'softvq_tau': float(self.softvq_tau),
            'commit_weight': float(self.commit_weight),
            'reco_weight': float(self.reco_weight),
            'softvq_entropy_weight': float(self.softvq_entropy_weight),
        }

        # Verify global_step is reasonable
        if hasattr(self, 'train_loader') and len(self.train_loader) > 0:
            expected_steps = (epoch + 1) * len(self.train_loader)
            if abs(self.global_step - expected_steps) > len(self.train_loader) and log_flag:
                self.logger.warning(
                    f"Global step mismatch: saved={self.global_step}, expected≈{expected_steps} "
                    f"(epoch {epoch+1} × {len(self.train_loader)} batches). "
                    f"This may cause issues when resuming."
                )

        torch.save(checkpoint, saved_model_name)
        if log_flag:
            self.logger.info(f"save model as {saved_model_name}")
            self.logger.info(f"  Saved: epoch={epoch+1}, global_step={self.global_step}, optimizer_state={'valid' if optimizer_state_dict and any(len(self.optimizer.state.get(p, {})) > 0 for group in self.optimizer.param_groups for p in group['params']) else 'empty'}")
            if stage1_vq_proj_keys:
                self.logger.info(
                    f"  Stage1 VQ projection saved ({len(stage1_vq_proj_keys)} keys: pre_ln + pre_proj + embedding)"
                )
            else:
                self.logger.warning("  Stage1 VQ projection keys (pre_ln/pre_proj) not found in checkpoint")

    # --------------------------------------------------------
    # Training loop (single epoch):
    # Iterates over train_loader, builds Aurora Batch objects,
    # computes reconstruction/VQ/align losses, updates optimizer,
    # tracks codebook coverage and logs aggregate statistics.
    # --------------------------------------------------------
    def train_epoch(self):
        self.model.train()
        self._stop_training = False
        total_loss = 0
        num_batches = 0
        grad_log_interval = 200  # steps; lightweight gradient health check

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

        # every 10 batch clean memory
        for batch_idx, (train_input, train_label) in enumerate(tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, ncols=100)):
            perplexity_batch = None
            if batch_idx % 10 == 0:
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

            # Align label to Aurora patch_size crop (regional H/W often not multiples of 4)
            patch = int(getattr(self.model, "patch_size", 4))
            label = label.crop(patch)

            # No gradient accumulation: reset grads every batch
            self.optimizer.zero_grad(set_to_none=True)

            try:
                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    # Forward pass through Aurora+SoftVQ
                    pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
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
                            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                                cb = self.model.aurora_vq.softvq.embedding
                                if cb.dim() == 3:
                                    cb_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                                else:
                                    cb_size = int(cb.shape[0])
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

            # Gradient health check: confirm VQ params actually receive gradients
            try:
                if (self.global_step % grad_log_interval == 0) or (batch_idx == 0):
                    grad_norms = {}
                    for n, p in self.model.named_parameters():
                        if not p.requires_grad:
                            continue
                        if ("aurora_vq.pre_ln" in n) or ("aurora_vq.pre_proj" in n) or ("aurora_vq.softvq.embedding" in n):
                            if p.grad is None:
                                grad_norms[n] = None
                            else:
                                g = p.grad.detach()
                                grad_norms[n] = float(g.norm().item())
                    if hasattr(self, "logger"):
                        show = []
                        for k in sorted(grad_norms.keys()):
                            v = grad_norms[k]
                            show.append(f"{k}={('None' if v is None else f'{v:.3e}')}")
                        self.logger.info(f"[GradCheck step={self.global_step}] " + " | ".join(show))
            except Exception:
                pass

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
                    self._metric_log_reco_sum += reco_loss_val
                    self._metric_log_reco_count += 1
                    self._metric_log_vq_sum += vq_loss_val
                    self._metric_log_vq_count += 1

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
                    try:
                        if isinstance(vq_stats, dict):
                            indices_tensor = None
                            for key in ['min_encoding_indices', 'indices', 'used_indices']:
                                if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                                    indices_tensor = vq_stats[key]
                                    break
                            if indices_tensor is not None:
                                used_n = len(set(indices_tensor.detach().to('cpu').reshape(-1).tolist()))
                                self._metric_log_used_sum += float(used_n)
                                self._metric_log_used_count += 1
                    except Exception:
                        pass
                    agg_count += 1
                # free vq_stats as early as possible
                try:
                    del vq_stats
                except Exception:
                    pass

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            if perplexity_batch is not None:
                self._metric_log_perp_sum += float(perplexity_batch)
                self._metric_log_perp_count += 1
                self._step_eval_perp_sum += float(perplexity_batch)
                self._step_eval_perp_count += 1

            stop_reason = self._check_step_perplexity_stop(perplexity_batch, log_flag=True)
            if stop_reason:
                self._stop_training = True
                if hasattr(self, 'logger'):
                    self.logger.error("Stopping training to prevent further degradation.")
                    self._log_rag_best_use_hint(True)
                break

            should_stop, _reason = self._maybe_log_metrics_and_eval(log_flag=True)
            if should_stop:
                self._stop_training = True
                if hasattr(self, 'logger'):
                    self.logger.error("Stopping training to prevent further degradation.")
                    self._log_rag_best_use_hint(True)
                break

            del train_input, train_label, input, label, pred, loss
            torch.cuda.empty_cache()
            gc.collect()

        if num_batches > 0:
            self.global_train_loss = total_loss / num_batches
        else:
            self.global_train_loss = 0.0

        # Epoch coverage log; final distribution snapshot if not already saved at step boundary
        self._coverage_finalize_epoch(log_flag=True)
        if (
            self.enable_monitoring
            and self.step_eval_interval > 0
            and self.global_step > 0
            and self.global_step % self.step_eval_interval != 0
        ):
            try:
                self._save_codebook_distribution_snapshot(log_flag=True)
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
                f"[Train Aggregate Epoch {self.epoch+1} end / global_step={self.global_step}] "
                f"Total={avg_total:.4f}, VQ Loss={avg_vq_loss:.4f}, Reco Loss={avg_reco_loss:.4f}, "
                f"Perplexity={avg_perplexity:.2f}{align_str} "
                f"(epoch-level; fine-grained metrics logged every {self.metric_log_interval} steps)"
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

            # Per-epoch perplexity (same batches as agg_count) and codebook coverage (unique codes / K)
            if not (avg_perplexity != avg_perplexity):
                self.epoch_perplexities.append(float(avg_perplexity))
            else:
                self.epoch_perplexities.append(float('nan'))
            epoch_used_cov = (
                len(self._current_epoch_indices)
                if hasattr(self, '_current_epoch_indices') and self._current_epoch_indices is not None
                else 0
            )
            self.epoch_coverages.append(float(epoch_used_cov) / float(max(1, self.codebook_size)))

            # Log to wandb
            if hasattr(self, 'wandb') and self.wandb is not None:
                try:
                    # Get coverage information
                    epoch_used = len(self._current_epoch_indices) if hasattr(self, '_current_epoch_indices') else 0
                    coverage_ratio = epoch_used / max(1, self.codebook_size)

                    # Get RMSE if available
                    current_rmse = self.epoch_rmse_values[-1] if len(self.epoch_rmse_values) > 0 else None

                    # Get latent L2 diff if available
                    current_l2_diff = self.epoch_latent_l2_diffs[-1] if len(self.epoch_latent_l2_diffs) > 0 else None

                    # Get similarity analysis if available
                    high_sim_pairs = 0
                    avg_similarity = 0.0
                    if hasattr(self, '_similarity_analysis_results') and 'similarity_analysis' in self._similarity_analysis_results:
                        sim_analysis = self._similarity_analysis_results['similarity_analysis']
                        high_sim_pairs = sim_analysis.get('high_similarity_pairs', 0)
                        avg_similarity = sim_analysis.get('mean_similarity', 0.0)

                    wandb_log_dict = {
                        "epoch": self.epoch + 1,
                        "train/total_loss": avg_total,
                        "train/reco_loss": avg_reco_loss,
                        "train/vq_loss": avg_vq_loss,
                        "train/perplexity": avg_perplexity if not (avg_perplexity != avg_perplexity) else None,
                        "train/learning_rate": current_lr,
                        "train/coverage_ratio": coverage_ratio,
                        "train/used_codes": epoch_used,
                        "train/latent_l2_diff": current_l2_diff if current_l2_diff is not None else None,
                        "train/high_similarity_pairs": high_sim_pairs,
                        "train/avg_similarity": avg_similarity,
                    }

                    # Add RMSE if available
                    if current_rmse is not None:
                        wandb_log_dict["train/rmse"] = current_rmse

                    # Add align_loss if available
                    if self.align_use and sum_align_loss > 0:
                        wandb_log_dict["train/align_loss"] = avg_align_loss

                    # Remove None values
                    wandb_log_dict = {k: v for k, v in wandb_log_dict.items() if v is not None}

                    self.wandb.log(wandb_log_dict)
                except Exception as e:
                    self.logger.warning(f"Failed to log to wandb: {e}")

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

    def _era5_time_splits(self):
        """Year/month splits for regional crop, matching Global_ERA5_* scopes."""
        if self.era5_dataset == "month":
            return True, {
                "train": ["202201"],
                "val": ["202301"],
                "test": ["202301"],
            }, None
        if self.era5_dataset == "1year":
            return False, None, {
                "train": ["2023"],
                "val": ["2024"],
                "test": ["2024"],
            }
        if self.era5_dataset == "5year":
            return False, None, {
                "train": ["2019", "2020", "2021", "2022", "2023"],
                "val": ["2024"],
                "test": ["2024"],
            }
        raise ValueError(f"Unsupported era5_dataset={self.era5_dataset!r}")

    def _make_era5_dataset(self, split: str):
        if self.region_bounds is not None:
            use_month, month_splits, year_splits = self._era5_time_splits()
            return ERA5_Global_Crop(
                split=split,
                root=self.root_dir,
                leadtime=self.leadtime,
                step=self.rollout_step,
                lat_min=self.lat_min,
                lat_max=self.lat_max,
                lon_min=self.lon_min,
                lon_max=self.lon_max,
                use_month=use_month,
                month_splits=month_splits,
                year_splits=year_splits,
            )
        return self._era5_dataset_class(
            split=split,
            root=self.root_dir,
            leadtime=self.leadtime,
            step=self.rollout_step,
        )

    # --------------------------------------------------------
    # Global ERA5 train/val dataloaders (val used for RMSE + recall probes)
    # --------------------------------------------------------
    def _setup_global_era5_loaders(self):
        try:
            torch.multiprocessing.set_start_method('forkserver', force=True)
            tud.set_sharing_strategy('file_system')
        except Exception:
            pass
        cpu_cnt = os.cpu_count() or 4
        optim_workers = max(0, min(self.num_workers, max(1, cpu_cnt - 0)))
        use_persistent = bool(optim_workers > 2)
        prefetch = 1 if optim_workers > 0 else None
        mp_ctx = 'forkserver' if optim_workers > 0 else None
        common = dict(
            batch_size=self.batch_size,
            pin_memory=True,
            num_workers=optim_workers,
            worker_init_fn=self.worker_init_fn,
            persistent_workers=use_persistent,
            prefetch_factor=prefetch,
            drop_last=True,
            multiprocessing_context=mp_ctx,
        )
        self.train_dataset = self._make_era5_dataset('train')
        self.val_dataset = self._make_era5_dataset('val')
        self.train_loader = DataLoader(self.train_dataset, shuffle=True, **common)
        self.val_loader = DataLoader(self.val_dataset, shuffle=False, **common)
        if hasattr(self, 'logger'):
            crop_msg = ""
            if self.region_bounds is not None:
                crop_msg = (
                    f" | regional crop"
                    f"{f' ({self.region})' if self.region else ''}"
                    f" lat[{self.lat_min}, {self.lat_max}]"
                    f" lon[{self.lon_min}, {self.lon_max}]"
                    f" spatial={getattr(self.train_dataset, 'spatial_shape', None)}"
                )
            self.logger.info(
                f"ERA5 dataset scope: {self.era5_dataset} "
                f"({type(self.train_dataset).__name__}) | "
                f"train={len(self.train_dataset)} val={len(self.val_dataset)} samples"
                f"{crop_msg}"
            )

    def _input_batch_from_train_sample(self, train_input):
        current_times = [
            datetime.strptime(t, '%Y%m%d%H') for t in train_input["time"]
        ]
        static_vars = {k: train_input["static_vars"][k][0] for k in self.vars["static_vars"]}
        lat = train_input["lat"][0]
        lon = train_input["lon"][0]
        self.atmos_levels = tuple(int(level) for level in train_input["atmos_levels"][0])
        return Batch(
            surf_vars=train_input["surf_vars"],
            static_vars=static_vars,
            atmos_vars=train_input["atmos_vars"],
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=current_times,
                atmos_levels=self.atmos_levels,
            ),
        ).to(self.device)

    # --------------------------------------------------------
    # Codebook recall@K (Testing A on val loader)
    # Teacher = z_proj (pre-quantization); Student = z_q (SoftVQ output)
    # --------------------------------------------------------
    def _compute_codebook_recall(self, max_batches=None, loader_name="val"):
        if not self.enable_recall_eval:
            return None

        loader = None
        if hasattr(self, 'val_loader') and self.val_loader is not None:
            loader = self.val_loader
            loader_name = "val"
        elif hasattr(self, 'train_loader') and self.train_loader is not None:
            loader = self.train_loader
            loader_name = "train (fallback)"

        if loader is None:
            if hasattr(self, 'logger'):
                self.logger.warning("No dataloader available for recall evaluation")
            return None

        max_batches = int(self.recall_max_batches if max_batches is None else max_batches)
        max_pool = int(self.recall_max_ref) + int(self.recall_max_query)
        num_levels = 4
        if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'num_usage_buckets'):
            num_levels = int(self.model.aurora_vq.num_usage_buckets) or 4

        global_unq: list[torch.Tensor] = []
        global_q: list[torch.Tensor] = []
        n_global = 0
        level_unq: list[list[torch.Tensor]] = [[] for _ in range(num_levels)]
        level_q: list[list[torch.Tensor]] = [[] for _ in range(num_levels)]
        n_level = [0] * num_levels
        k_list = list(DEFAULT_RECALL_K_LIST)

        was_training = self.model.training
        self.model.eval()
        bi = 0

        with torch.inference_mode():
            for batch_idx, batch_pair in enumerate(
                tqdm(
                    loader,
                    desc=f"SoftVQ Recall ({loader_name})",
                    leave=False,
                    ncols=100,
                )
            ):
                if batch_idx >= max_batches:
                    break
                train_input = batch_pair[0] if isinstance(batch_pair, (list, tuple)) else batch_pair
                try:
                    input_batch = self._input_batch_from_train_sample(train_input)
                except Exception:
                    continue

                with torch.autocast(device_type="cuda", dtype=torch.float32):
                    _pred, _vq_loss, vq_stats = self.model.forward(
                        input_batch, leadtime=self.leadtime
                    )

                if not isinstance(vq_stats, dict):
                    continue
                z_proj = vq_stats.get("z_proj")
                z_q = vq_stats.get("z_q")
                if z_proj is None or z_q is None:
                    continue

                z_proj_3d = z_proj.detach().float().cpu()
                z_q_3d = z_q.detach().float().cpu()
                B, L, D = z_proj_3d.shape
                z_proj_flat = z_proj_3d.reshape(-1, D)
                z_q_flat = z_q_3d.reshape(-1, D)

                if n_global < max_pool:
                    take = min(z_proj_flat.shape[0], max_pool - n_global)
                    if take > 0:
                        global_unq.append(z_proj_flat[:take])
                        global_q.append(z_q_flat[:take])
                        n_global += take

                patch_count = max(1, L // num_levels)
                for lid in range(num_levels):
                    if n_level[lid] >= max_pool:
                        continue
                    start = lid * patch_count
                    end = L if lid == num_levels - 1 else (lid + 1) * patch_count
                    u_part = z_proj_3d[:, start:end, :].reshape(-1, D)
                    q_part = z_q_3d[:, start:end, :].reshape(-1, D)
                    take = min(u_part.shape[0], max_pool - n_level[lid])
                    if take > 0:
                        level_unq[lid].append(u_part[:take])
                        level_q[lid].append(q_part[:take])
                        n_level[lid] += take

                bi += 1
                del input_batch, _pred, _vq_loss, vq_stats
                if batch_idx % 5 == 0:
                    torch.cuda.empty_cache()

        if was_training:
            self.model.train()
        else:
            self.model.eval()

        if n_global == 0:
            if hasattr(self, 'logger'):
                self.logger.warning("Recall evaluation: no tokens collected")
            return None

        unq_all = torch.cat(global_unq, dim=0)
        q_all = torch.cat(global_q, dim=0)
        global_result = evaluate_recall_from_pools(
            unq_all,
            q_all,
            seeds=self.recall_seeds,
            max_ref=self.recall_max_ref,
            max_query=self.recall_max_query,
            ref_ratio=self.recall_ref_ratio,
            k_list=k_list,
        )

        level_pools: list[tuple[torch.Tensor, torch.Tensor]] = []
        for lid in range(num_levels):
            if n_level[lid] > 0:
                level_pools.append((torch.cat(level_unq[lid], dim=0), torch.cat(level_q[lid], dim=0)))
            else:
                level_pools.append((torch.empty(0, D), torch.empty(0, D)))

        level_results, _, _, level_macro, _ = evaluate_partitions_recall_protocol(
            level_pools,
            seeds=self.recall_seeds,
            max_ref=self.recall_max_ref,
            max_query=self.recall_max_query,
            ref_ratio=self.recall_ref_ratio,
            k_list=k_list,
        )

        if hasattr(self, 'logger'):
            self.logger.info("=" * 72)
            self.logger.info(
                f"[Testing A: Codebook Recall / {loader_name}] "
                f"over {bi} batches, n_tokens={global_result['n_tokens']} "
                f"(ref={global_result['ref_pool']}, qry={global_result['qry_pool']})"
            )
            gr = global_result["recall"]
            self.logger.info(
                f"  GLOBAL: r@1={gr['recall@1']:.4f} "
                f"r@10={gr['recall@10']:.4f} r@50={gr['recall@50']:.4f}"
            )
            for lid, lr in enumerate(level_results):
                r = lr["recall"]
                self.logger.info(
                    f"  L{lid}: r@1={r['recall@1']:.4f} "
                    f"r@10={r['recall@10']:.4f} r@50={r['recall@50']:.4f} "
                    f"(n={lr['n_tokens']})"
                )
            self.logger.info(
                f"  LEVEL_MACRO: r@1={level_macro['recall@1']:.4f} "
                f"r@10={level_macro['recall@10']:.4f} r@50={level_macro['recall@50']:.4f}"
            )
            self.logger.info("=" * 72)

        return {
            "global": global_result,
            "per_level": level_results,
            "level_macro": level_macro,
            "n_batches": bi,
        }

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
    # Load epoch-level summary from file (for resume mode)
    # - Reads summary file and restores epoch statistics
    # --------------------------------------------------------
    def _load_epoch_summary(self, log_flag):
        """Load epoch-level summary from summary file for resume mode.

        This method attempts to restore epoch statistics (reco_loss, vq_loss, etc.)
        from the summary file to maintain continuity when resuming training.
        """
        try:
            summary_path = os.path.join(self.log_dir, f"{self.file_prefix}_summary.md")
            if not os.path.exists(summary_path):
                if log_flag:
                    self.logger.info(f"Summary file not found: {summary_path}. Starting with empty epoch statistics.")
                return

            with open(summary_path, "r", encoding='utf-8') as f:
                content = f.read()

            # Parse summary file (simple format: key: [val1, val2, ...])
            import re
            patterns = {
                'step_reco_loss': r'step_reco_loss:\s*\[(.*?)\]',
                'step_vq_loss': r'step_vq_loss:\s*\[(.*?)\]',
                'step_perplexity': r'step_perplexity:\s*\[(.*?)\]',
                'step_coverage': r'step_coverage:\s*\[(.*?)\]',
                'step_used_codes': r'step_used_codes:\s*\[(.*?)\]',
                'step_recall_at_1': r'step_recall_at_1:\s*\[(.*?)\]',
                'step_recall_at_10': r'step_recall_at_10:\s*\[(.*?)\]',
                'step_recall_at_50': r'step_recall_at_50:\s*\[(.*?)\]',
                'reco_loss': r'reco_loss:\s*\[(.*?)\]',
                'vq_loss': r'vq_loss:\s*\[(.*?)\]',
                'latent_l2_diff': r'latent_l2_diff:\s*\[(.*?)\]',
                'lr': r'lr:\s*\[(.*?)\]',
                'rmse': r'rmse:\s*\[(.*?)\]',
                'perplexity': r'perplexity:\s*\[(.*?)\]',
                'coverage': r'coverage:\s*\[(.*?)\]',
                'recall_at_1': r'recall_at_1:\s*\[(.*?)\]',
                'recall_at_10': r'recall_at_10:\s*\[(.*?)\]',
                'recall_at_50': r'recall_at_50:\s*\[(.*?)\]',
            }

            step_intervals_match = re.search(r'step_intervals:\s*\[(.*?)\]', content, re.DOTALL)
            if step_intervals_match:
                steps_str = step_intervals_match.group(1).strip()
                if steps_str:
                    self.step_metric_steps = [
                        int(float(s.strip())) for s in steps_str.split(',') if s.strip()
                    ]
                    if log_flag:
                        self.logger.info(
                            f"Restored step_intervals: {len(self.step_metric_steps)} values from summary file"
                        )

            def _parse_float_list(values_str):
                values = []
                for v in values_str.split(','):
                    v = v.strip()
                    if not v:
                        continue
                    low = v.lower()
                    if low == 'nan' or low == '+nan' or low == '-nan':
                        values.append(float('nan'))
                        continue
                    try:
                        values.append(float(v))
                    except ValueError:
                        continue
                return values

            for key, pattern in patterns.items():
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    values_str = match.group(1).strip()
                    if values_str:
                        values = _parse_float_list(values_str)

                        if values:
                            if key == 'step_reco_loss':
                                self.step_metric_reco_losses = values
                            elif key == 'step_vq_loss':
                                self.step_metric_vq_losses = values
                            elif key == 'step_perplexity':
                                self.step_metric_perplexities = values
                            elif key == 'step_coverage':
                                self.step_metric_coverages = values
                            elif key == 'step_used_codes':
                                self.step_metric_used_codes = values
                            elif key == 'step_recall_at_1':
                                self.step_metric_recall_at_1 = values
                            elif key == 'step_recall_at_10':
                                self.step_metric_recall_at_10 = values
                                self.step_recall_at_10 = list(values)
                            elif key == 'step_recall_at_50':
                                self.step_metric_recall_at_50 = values
                            elif key == 'reco_loss':
                                self.epoch_reco_losses = values
                            elif key == 'vq_loss':
                                self.epoch_vq_losses = values
                            elif key == 'latent_l2_diff':
                                self.epoch_latent_l2_diffs = values
                            elif key == 'lr':
                                self.epoch_lrs = values
                            elif key == 'rmse':
                                self.epoch_rmse_values = values
                            elif key == 'perplexity':
                                self.epoch_perplexities = values
                            elif key == 'coverage':
                                self.epoch_coverages = values
                            elif key == 'recall_at_1':
                                self.epoch_recall_at_1 = values
                            elif key == 'recall_at_10':
                                self.epoch_recall_at_10 = values
                            elif key == 'recall_at_50':
                                self.epoch_recall_at_50 = values

                            if log_flag:
                                self.logger.info(f"Restored {key}: {len(values)} values from summary file")

            if (
                len(self.step_metric_steps) > 0
                and len(self.step_recall_at_10) == len(self.step_metric_steps)
            ):
                self.step_recall_at_steps = list(self.step_metric_steps)

            # Backward compatibility: old summaries without perplexity/coverage
            nreco = len(self.epoch_reco_losses)
            if nreco > 0:
                if len(self.epoch_perplexities) == 0:
                    self.epoch_perplexities = [float('nan')] * nreco
                    if log_flag:
                        self.logger.info("No perplexity in summary; padded with nan to match reco_loss epochs.")
                if len(self.epoch_coverages) == 0:
                    self.epoch_coverages = [float('nan')] * nreco
                    if log_flag:
                        self.logger.info("No coverage in summary; padded with nan to match reco_loss epochs.")

            # Verify consistency: core train-epoch lists should have the same length (or be empty)
            non_empty_lists = [lst for lst in [
                self.epoch_reco_losses, self.epoch_vq_losses,
                self.epoch_latent_l2_diffs, self.epoch_lrs,
                self.epoch_perplexities, self.epoch_coverages,
            ] if len(lst) > 0]

            if len(non_empty_lists) > 1:
                lengths = [len(lst) for lst in non_empty_lists]
                if len(set(lengths)) > 1:
                    if log_flag:
                        lens_map = {
                            'reco_loss': len(self.epoch_reco_losses),
                            'vq_loss': len(self.epoch_vq_losses),
                            'latent_l2_diff': len(self.epoch_latent_l2_diffs),
                            'lr': len(self.epoch_lrs),
                            'perplexity': len(self.epoch_perplexities),
                            'coverage': len(self.epoch_coverages),
                        }
                        self.logger.warning(f"Inconsistent epoch statistics lengths: {lens_map}")
                        self.logger.warning("Using minimum length to ensure consistency.")
                        min_len = min(lengths)
                        self.epoch_reco_losses = self.epoch_reco_losses[:min_len] if len(self.epoch_reco_losses) > min_len else self.epoch_reco_losses
                        self.epoch_vq_losses = self.epoch_vq_losses[:min_len] if len(self.epoch_vq_losses) > min_len else self.epoch_vq_losses
                        self.epoch_latent_l2_diffs = self.epoch_latent_l2_diffs[:min_len] if len(self.epoch_latent_l2_diffs) > min_len else self.epoch_latent_l2_diffs
                        self.epoch_lrs = self.epoch_lrs[:min_len] if len(self.epoch_lrs) > min_len else self.epoch_lrs
                        self.epoch_perplexities = self.epoch_perplexities[:min_len] if len(self.epoch_perplexities) > min_len else self.epoch_perplexities
                        self.epoch_coverages = self.epoch_coverages[:min_len] if len(self.epoch_coverages) > min_len else self.epoch_coverages

            if log_flag:
                self.logger.info(f"Epoch statistics restored: {len(self.epoch_reco_losses)} epochs of data")

        except Exception as e:
            if log_flag:
                self.logger.warning(f"Failed to load epoch summary from file: {e}")
                import traceback
                self.logger.warning(traceback.format_exc())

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
        - step_intervals: global_step at each step_eval_interval checkpoint (primary)
        - step_reco_loss / step_perplexity / step_coverage / step_recall_at_*: one value per interval
        - reco_loss / perplexity / ... (epoch-level, secondary; may be empty when step eval is enabled)
        """
        try:
            summary_dir = self.log_dir
            os.makedirs(summary_dir, exist_ok=True)
            summary_path = os.path.join(summary_dir, f"{self.file_prefix}_summary.md")

            has_step_data = len(self.step_metric_steps) > 0
            has_epoch_data = len(self.epoch_reco_losses) > 0
            if not has_step_data and not has_epoch_data:
                if log_flag:
                    self.logger.warning("No step-interval or epoch data to write to summary file yet.")
                return

            def _fmt_float_list(vals):
                """Format list for summary file; nan -> nan for readable reload."""
                parts = []
                for x in vals:
                    if isinstance(x, float) and (x != x):
                        parts.append('nan')
                    else:
                        parts.append(repr(float(x)))
                return '[' + ', '.join(parts) + ']'

            with open(summary_path, "w", encoding='utf-8') as f:
                f.write(f"# Training Summary: {self.file_prefix}\n")
                f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Metric log interval: {self.metric_log_interval} steps\n")
                f.write(f"# Recall eval + distribution PNG interval: {self.step_eval_interval} steps\n")
                f.write(f"# Global step: {self.global_step}\n\n")

                if has_step_data:
                    f.write("## Step-interval metrics (primary)\n\n")
                    f.write(f"step_intervals: {self.step_metric_steps}\n")
                    f.write(f"step_reco_loss: {_fmt_float_list(self.step_metric_reco_losses)}\n")
                    f.write(f"step_vq_loss: {_fmt_float_list(self.step_metric_vq_losses)}\n")
                    f.write(f"step_perplexity: {_fmt_float_list(self.step_metric_perplexities)}\n")
                    f.write(f"step_coverage: {_fmt_float_list(self.step_metric_coverages)}\n")
                    if len(self.step_metric_used_codes) > 0:
                        f.write(f"step_used_codes: {_fmt_float_list(self.step_metric_used_codes)}\n")
                    if any(
                        not (isinstance(x, float) and x != x)
                        for x in self.step_metric_recall_at_10
                    ):
                        f.write(f"step_recall_at_1: {_fmt_float_list(self.step_metric_recall_at_1)}\n")
                        f.write(f"step_recall_at_10: {_fmt_float_list(self.step_metric_recall_at_10)}\n")
                        f.write(f"step_recall_at_50: {_fmt_float_list(self.step_metric_recall_at_50)}\n")
                    f.write("\n")

                if has_epoch_data:
                    n = len(self.epoch_reco_losses)
                    perp = list(self.epoch_perplexities)
                    cov = list(self.epoch_coverages)
                    while len(perp) < n:
                        perp.append(float('nan'))
                    while len(cov) < n:
                        cov.append(float('nan'))
                    perp = perp[:n]
                    cov = cov[:n]
                    self.epoch_perplexities = perp
                    self.epoch_coverages = cov

                    f.write("## Epoch-level metrics (secondary)\n\n")
                    f.write(f"epochs_completed: {n}\n")
                    f.write(f"reco_loss: {self.epoch_reco_losses}\n")
                    f.write(f"vq_loss: {self.epoch_vq_losses}\n")
                    f.write(f"latent_l2_diff: {self.epoch_latent_l2_diffs}\n")
                    f.write(f"lr: {self.epoch_lrs}\n")
                    f.write(f"perplexity: {_fmt_float_list(perp)}\n")
                    f.write(f"coverage: {_fmt_float_list(cov)}\n")
                    if len(self.epoch_rmse_values) > 0:
                        f.write(f"rmse: {self.epoch_rmse_values}\n")
                    rec1 = list(self.epoch_recall_at_1)
                    rec10 = list(self.epoch_recall_at_10)
                    rec50 = list(self.epoch_recall_at_50)
                    while len(rec1) < n:
                        rec1.append(float('nan'))
                    while len(rec10) < n:
                        rec10.append(float('nan'))
                    while len(rec50) < n:
                        rec50.append(float('nan'))
                    if any(len(x) > 0 for x in (self.epoch_recall_at_1, self.epoch_recall_at_10, self.epoch_recall_at_50)):
                        f.write(f"recall_at_1: {_fmt_float_list(rec1[:n])}\n")
                        f.write(f"recall_at_10: {_fmt_float_list(rec10[:n])}\n")
                        f.write(f"recall_at_50: {_fmt_float_list(rec50[:n])}\n")
                    f.write("\n")

                if self._best_rag_step is not None:
                    f.write(f"best_rag_step: {self._best_rag_step}\n")
                    f.write(f"best_rag_recall_at_10: {self._best_rag_recall_at_10}\n")
                if self._best_rag_epoch is not None:
                    f.write(f"best_rag_epoch: {self._best_rag_epoch}\n")

            if log_flag:
                self.logger.info(f"Training summary saved to: {summary_path}")
                if has_step_data:
                    self.logger.info(
                        f"  Step metrics ({self.metric_log_interval}-step): "
                        f"{len(self.step_metric_steps)} points "
                        f"(latest step={self.step_metric_steps[-1]})"
                    )
                    if len(self.step_metric_recall_at_10) > 0:
                        valid_recall = [
                            x for x in self.step_metric_recall_at_10
                            if not (isinstance(x, float) and x != x)
                        ]
                        if valid_recall:
                            self.logger.info(
                                f"  Recall@10 (step-interval): latest={valid_recall[-1]:.4f}"
                            )
                if has_epoch_data:
                    self.logger.info(
                        f"  Epoch aggregates: {len(self.epoch_reco_losses)} epoch(s) completed"
                    )
                if self._best_rag_step is not None:
                    self.logger.info(
                        f"  RAG Best: step={self._best_rag_step}, "
                        f"recall@10={self._best_rag_recall_at_10:.4f} -> "
                        f"{self.file_prefix}_best_rag.pth"
                    )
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

                # Align label to Aurora patch_size crop (regional H/W often not multiples of 4)
                patch = int(getattr(self.model, "patch_size", 4))
                label = label.crop(patch)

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
                            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                                cb = self.model.aurora_vq.softvq.embedding
                                if cb.dim() == 3:
                                    cb_size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                                else:
                                    cb_size = int(cb.shape[0])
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

            # Log to wandb
            if hasattr(self, 'wandb') and self.wandb is not None:
                try:
                    # Get coverage information
                    epoch_used = len(self._current_epoch_indices) if hasattr(self, '_current_epoch_indices') else 0
                    coverage_ratio = epoch_used / max(1, self.codebook_size)

                    wandb_log_dict = {
                        "epoch": self.epoch + 1,
                        "val/total_loss": self.global_val_loss if not (self.global_val_loss != self.global_val_loss) else None,
                        "val/reco_loss": avg_reco_loss,
                        "val/vq_loss": avg_vq_loss,
                        "val/perplexity": avg_perplexity if not (avg_perplexity != avg_perplexity) else None,
                        "val/coverage_ratio": coverage_ratio,
                        "val/used_codes": epoch_used,
                    }

                    # Remove None values
                    wandb_log_dict = {k: v for k, v in wandb_log_dict.items() if v is not None}

                    self.wandb.log(wandb_log_dict)
                except Exception as e:
                    self.logger.warning(f"Failed to log validation metrics to wandb: {e}")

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

        # Initialize OFFICIAL baseline metrics (non-VQ Aurora)
        official_metrics = None
        if self.enable_official_baseline:
            # Lazily construct official Aurora model once
            self._init_official_model_for_testing(log_flag=True)
            if hasattr(self, "official_model") and self.official_model is not None:
                official_metrics = [{} for _ in range(self.rollout_step)]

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

                    preds_official = None
                    if official_metrics is not None and self.official_model is not None:
                        with torch.autocast(device_type="cuda", dtype=torch.float32):
                            preds_official = [
                                pred
                                for pred in rollout(
                                    self.official_model,
                                    input,
                                    steps=self.rollout_step,
                                    leadtime=self.leadtime,
                                )
                            ]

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

                        # OFFICIAL baseline metrics (non-VQ Aurora)
                        if preds_official is not None:
                            pred_official = preds_official[step]
                            step_metric_dict_official = {}
                            step_metric_dict_official.update(
                                my_rmse_val(pred_official, label, self.vars)
                            )

                            for i in step_metric_dict_official.keys():
                                if not official_metrics[step]:
                                    official_metrics[step] = step_metric_dict_official
                                else:
                                    for k in self.vars["surf_vars"]:
                                        official_metrics[step][i]["surf_vars"][k] += (
                                            step_metric_dict_official[i]["surf_vars"][k]
                                        )
                                    for k in self.vars["atmos_vars"]:
                                        official_metrics[step][i]["atmos_vars"][k] += (
                                            step_metric_dict_official[i]["atmos_vars"][k]
                                        )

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
                    if preds_official is not None:
                        del preds_official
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
                        num_workers=self.num_workers,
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
        # Persist OFFICIAL metrics for later CSV generation
        self._official_metrics_for_rmse = official_metrics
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
    # RAG-oriented monitoring: constraints, recall early stop
    # --------------------------------------------------------
    def _get_latest_rag_metrics(self, vq_stats=None):
        perplexity = None
        if isinstance(vq_stats, dict) and vq_stats.get('perplexity') is not None:
            perplexity = float(vq_stats['perplexity'])
        elif hasattr(self, 'last_train_vq_aggregate') and self.last_train_vq_aggregate:
            p = self.last_train_vq_aggregate.get('perplexity')
            if p is not None and not (isinstance(p, float) and np.isnan(p)):
                perplexity = float(p)
        elif self.epoch_perplexities:
            p = self.epoch_perplexities[-1]
            if p is not None and not (isinstance(p, float) and np.isnan(p)):
                perplexity = float(p)

        coverage = None
        if self.epoch_coverages:
            c = self.epoch_coverages[-1]
            if c is not None and not (isinstance(c, float) and np.isnan(c)):
                coverage = float(c)
        elif hasattr(self, '_current_epoch_indices') and self._current_epoch_indices is not None:
            coverage = len(self._current_epoch_indices) / max(1, self.codebook_size)
        return perplexity, coverage

    def _check_rag_constraints(self, vq_stats=None):
        """Split RAG constraints into hard (perplexity) vs soft (coverage).

        Hard violations trigger early stop; soft violations are logged as warnings only.
        """
        perplexity, coverage = self._get_latest_rag_metrics(vq_stats)
        hard_violations = []
        soft_violations = []
        if perplexity is not None and perplexity < self.rag_min_perplexity:
            hard_violations.append(
                f"perplexity={perplexity:.2f} < {self.rag_min_perplexity:.0f}"
            )
        if coverage is not None and coverage < self.rag_min_coverage:
            soft_violations.append(
                f"coverage={coverage:.1%} < {self.rag_min_coverage:.0%}"
            )
        return hard_violations, soft_violations, perplexity, coverage

    def _log_rag_soft_warnings(self, soft_violations, log_flag=True, context=""):
        if not (soft_violations and log_flag and hasattr(self, 'logger')):
            return
        ctx = f" {context}" if context else ""
        self.logger.warning(
            f"[RAG Soft]{ctx} Epoch {self.epoch+1}: {', '.join(soft_violations)} "
            f"(warning only, training continues)"
        )

    def _log_rag_best_use_hint(self, log_flag=True):
        if not (log_flag and hasattr(self, 'logger')):
            return
        if self._best_rag_step is not None:
            self.logger.info(
                f"[RAG Best] Use checkpoint: {self.file_prefix}_best_rag.pth "
                f"(step={self._best_rag_step}, recall@10={self._best_rag_recall_at_10:.4f})"
            )
        elif self._best_rag_epoch is not None:
            self.logger.info(
                f"[RAG Best] Use checkpoint: {self.file_prefix}_best_rag.pth "
                f"(epoch={self._best_rag_epoch}, recall@10={self._best_rag_recall_at_10:.4f})"
            )

    def _check_recall_early_stop(self):
        """Stop when recall@10 drops below the best seen step-interval eval (RAG primary metric)."""
        return self._check_step_recall_early_stop()

    def _check_step_recall_early_stop(self):
        """Stop when recall@10 drops below the best seen step-interval eval."""
        if not (self.enable_rag_early_stop and self.enable_recall_eval):
            return False, None
        if len(self.step_recall_at_10) < 2:
            return False, None

        best_prev = max(self.step_recall_at_10[:-1])
        current = float(self.step_recall_at_10[-1])
        if current >= best_prev - 1e-6:
            return False, None

        drop_intervals = 0
        for i in range(len(self.step_recall_at_10) - 1, 0, -1):
            prev_best = max(self.step_recall_at_10[:i])
            if self.step_recall_at_10[i] < prev_best - 1e-6:
                drop_intervals += 1
            else:
                break

        if drop_intervals >= self.recall_early_stop_patience:
            step_label = (
                self.step_recall_at_steps[-1]
                if len(self.step_recall_at_steps) == len(self.step_recall_at_10)
                else self.global_step
            )
            return True, (
                f"recall@10={current:.4f} < best={best_prev:.4f} at step {step_label} "
                f"(dropped for {drop_intervals} eval interval(s) of "
                f"{self.step_eval_interval} steps, patience={self.recall_early_stop_patience})"
            )
        return False, None

    def _record_step_interval_metrics(self, interval_perp, recall_result=None, coverage=None, log_flag=True):
        """Record one metric-log interval aggregate (primary reporting unit)."""
        step = int(self.global_step)
        interval_reco = (
            self._metric_log_reco_sum / self._metric_log_reco_count
            if self._metric_log_reco_count > 0 else None
        )
        interval_vq = (
            self._metric_log_vq_sum / self._metric_log_vq_count
            if self._metric_log_vq_count > 0 else None
        )
        interval_used = (
            self._metric_log_used_sum / self._metric_log_used_count
            if self._metric_log_used_count > 0 else None
        )

        self.step_metric_steps.append(step)
        self.step_metric_reco_losses.append(
            float(interval_reco) if interval_reco is not None else float('nan')
        )
        self.step_metric_vq_losses.append(
            float(interval_vq) if interval_vq is not None else float('nan')
        )
        self.step_metric_perplexities.append(
            float(interval_perp) if interval_perp is not None else float('nan')
        )
        self.step_metric_coverages.append(
            float(coverage) if coverage is not None else float('nan')
        )
        self.step_metric_used_codes.append(
            float(interval_used) if interval_used is not None else float('nan')
        )

        if recall_result is not None:
            gr = recall_result["global"]["recall"]
            self.step_metric_recall_at_1.append(float(gr["recall@1"]))
            r10 = float(gr["recall@10"])
            self.step_metric_recall_at_10.append(r10)
            self.step_metric_recall_at_50.append(float(gr["recall@50"]))
            self.step_recall_at_10.append(r10)
            self.step_recall_at_steps.append(step)
        else:
            self.step_metric_recall_at_1.append(float('nan'))
            self.step_metric_recall_at_10.append(float('nan'))
            self.step_metric_recall_at_50.append(float('nan'))

        if log_flag and hasattr(self, 'logger'):
            reco_str = f"{interval_reco:.4f}" if interval_reco is not None else "n/a"
            vq_str = f"{interval_vq:.4f}" if interval_vq is not None else "n/a"
            perp_str = f"{interval_perp:.2f}" if interval_perp is not None else "n/a"
            cov_str = f"{coverage:.1%}" if coverage is not None else "n/a"
            used_str = f"{interval_used:.0f}" if interval_used is not None else "n/a"
            recall_str = ""
            if recall_result is not None and len(self.step_metric_recall_at_10) > 0:
                recall_str = f", Recall@10={self.step_metric_recall_at_10[-1]:.4f}"
            self.logger.info(
                f"[Train Aggregate Step {step}] Reco={reco_str}, VQ={vq_str}, "
                f"Perp={perp_str}, Coverage={cov_str}, Used={used_str}{recall_str}"
            )

        self._metric_log_perp_sum = 0.0
        self._metric_log_perp_count = 0
        self._metric_log_reco_sum = 0.0
        self._metric_log_reco_count = 0
        self._metric_log_vq_sum = 0.0
        self._metric_log_vq_count = 0
        self._metric_log_used_sum = 0.0
        self._metric_log_used_count = 0

    def _flush_metric_log(self, recall_result=None, coverage=None, log_flag=True, write_summary=True):
        """Flush lightweight metrics accumulated over metric_log_interval."""
        if self._metric_log_perp_count == 0 and recall_result is None:
            return
        interval_perp = (
            self._metric_log_perp_sum / self._metric_log_perp_count
            if self._metric_log_perp_count > 0 else None
        )
        if coverage is None:
            coverage = self._get_step_coverage()
        self._record_step_interval_metrics(
            interval_perp,
            recall_result=recall_result,
            coverage=coverage,
            log_flag=log_flag,
        )
        if write_summary:
            try:
                self._write_epoch_summary(log_flag=False)
            except Exception:
                pass

    def _maybe_log_metrics_and_eval(self, log_flag=True):
        """100-step: Reco/Perp/Coverage/Used; step_eval_interval: recall + distribution PNG."""
        is_metric = self.metric_log_interval > 0 and self.global_step % self.metric_log_interval == 0
        is_recall = self.step_eval_interval > 0 and self.global_step % self.step_eval_interval == 0
        if is_recall:
            return self._run_step_level_eval(log_flag=log_flag)
        if is_metric:
            self._flush_metric_log(log_flag=log_flag)
        return False, None

    def _check_recall_early_stop_legacy_epoch(self):
        """Legacy epoch-based recall stop (used only when step_eval_interval <= 0)."""
        if not (self.enable_rag_early_stop and self.enable_recall_eval):
            return False, None
        if len(self.epoch_recall_at_10) < 2:
            return False, None

        best_prev = max(self.epoch_recall_at_10[:-1])
        current = self.epoch_recall_at_10[-1]
        if current >= best_prev - 1e-6:
            return False, None

        drop_epochs = 0
        for i in range(len(self.epoch_recall_at_10) - 1, 0, -1):
            prev_best = max(self.epoch_recall_at_10[:i])
            if self.epoch_recall_at_10[i] < prev_best - 1e-6:
                drop_epochs += 1
            else:
                break

        if drop_epochs >= self.recall_early_stop_patience:
            return True, (
                f"recall@10={current:.4f} < best={best_prev:.4f} "
                f"for {drop_epochs} epoch(s) (patience={self.recall_early_stop_patience})"
            )
        return False, None

    def _get_step_coverage(self):
        if hasattr(self, '_current_epoch_indices') and self._current_epoch_indices is not None:
            return float(len(self._current_epoch_indices)) / float(max(1, self.codebook_size))
        return None

    def _check_step_perplexity_stop(self, perplexity_batch, log_flag=True):
        """Stop immediately when rolling-mean perplexity falls below rag_min_perplexity."""
        if not self.enable_rag_early_stop or perplexity_batch is None:
            return None
        self._recent_perplexities.append(float(perplexity_batch))
        min_samples = min(10, self.perplexity_stop_window)
        if len(self._recent_perplexities) < min_samples:
            return None
        avg_recent = sum(self._recent_perplexities) / len(self._recent_perplexities)
        if avg_recent < self.rag_min_perplexity:
            reason = (
                f"RAG perplexity constraint violated at step {self.global_step}: "
                f"rolling_mean={avg_recent:.2f} < {self.rag_min_perplexity:.0f} "
                f"(window={len(self._recent_perplexities)})"
            )
            if log_flag and hasattr(self, 'logger'):
                self.logger.error(f"[Early Stop] {reason}")
            return reason
        return None

    def _run_step_level_eval(self, log_flag=True):
        """Every step_eval_interval: val recall@K, distribution PNG, best_rag checkpoint."""
        eval_perp = None
        if self._step_eval_perp_count > 0:
            eval_perp = self._step_eval_perp_sum / self._step_eval_perp_count

        coverage = self._get_step_coverage()
        recall_at_10 = None
        recall_result = None

        if self.enable_recall_eval:
            if log_flag and hasattr(self, 'logger'):
                self.logger.info(
                    f"Computing step-level recall@K at global_step={self.global_step}..."
                )
            recall_result = self._compute_codebook_recall()
            if recall_result is not None:
                gr = recall_result["global"]["recall"]
                recall_at_10 = float(gr["recall@10"])
                self._update_best_rag_checkpoint(
                    log_flag,
                    recall_at_10=recall_at_10,
                    perplexity=eval_perp,
                    coverage=coverage,
                    at_step=self.global_step,
                )
            elif log_flag and hasattr(self, 'logger'):
                self.logger.warning(
                    f"Step-level recall evaluation failed at global_step={self.global_step}"
                )

        if self.enable_monitoring:
            self._save_codebook_distribution_snapshot(log_flag=log_flag)

        self._flush_metric_log(
            recall_result=recall_result,
            coverage=coverage,
            log_flag=True,
            write_summary=True,
        )

        if log_flag and hasattr(self, 'logger'):
            perp_str = f"{eval_perp:.2f}" if eval_perp is not None else "n/a"
            recall_str = f"{recall_at_10:.4f}" if recall_at_10 is not None else "n/a"
            cov_str = f"{coverage:.1%}" if coverage is not None else "n/a"
            self.logger.info(
                f"[Step Eval] step={self.global_step} eval_window_perp={perp_str} "
                f"(last {self.step_eval_interval} steps) recall@10={recall_str} coverage={cov_str}"
            )

        self._step_eval_perp_sum = 0.0
        self._step_eval_perp_count = 0

        if eval_perp is not None and eval_perp < self.rag_min_perplexity:
            reason = (
                f"RAG perplexity constraint violated at step {self.global_step}: "
                f"eval_window_mean={eval_perp:.2f} < {self.rag_min_perplexity:.0f} "
                f"(window={self.step_eval_interval} steps)"
            )
            if log_flag and hasattr(self, 'logger'):
                self.logger.error(f"[Early Stop] {reason}")
            return True, reason

        recall_stop, recall_reason = self._check_step_recall_early_stop()
        if recall_stop:
            if log_flag and hasattr(self, 'logger'):
                self.logger.error(f"[Early Stop] Recall-based: {recall_reason}")
            return True, f"Recall-based early stop: {recall_reason}"

        return False, None

    def _update_best_rag_checkpoint(
        self,
        log_flag=True,
        recall_at_10=None,
        perplexity=None,
        coverage=None,
        at_step=None,
    ):
        """Save checkpoint when recall@10 hits a new high (coverage is soft constraint only)."""
        if not self.enable_recall_eval:
            return

        if recall_at_10 is None:
            if len(self.step_recall_at_10) > 0:
                recall_at_10 = float(self.step_recall_at_10[-1])
            elif len(self.epoch_recall_at_10) > 0:
                recall_at_10 = float(self.epoch_recall_at_10[-1])
            else:
                return

        if perplexity is None or coverage is None:
            _, soft_violations, perp_metric, cov_metric = self._check_rag_constraints()
            if perplexity is None:
                perplexity = perp_metric
            if coverage is None:
                coverage = cov_metric
        else:
            _, soft_violations, _, _ = self._check_rag_constraints(
                vq_stats={'perplexity': perplexity}
            )
            if coverage is not None and coverage < self.rag_min_coverage:
                soft_violations = soft_violations or []
                if not any('coverage=' in v for v in soft_violations):
                    soft_violations = list(soft_violations) + [
                        f"coverage={coverage:.1%} < {self.rag_min_coverage:.0%}"
                    ]

        self._log_rag_soft_warnings(
            soft_violations, log_flag=log_flag, context=" best-checkpoint"
        )

        current_recall = float(recall_at_10)
        if current_recall <= self._best_rag_recall_at_10 + 1e-6:
            return

        self._best_rag_recall_at_10 = current_recall
        self._best_rag_epoch = int(self.epoch + 1)
        self._best_rag_step = int(at_step) if at_step is not None else int(self.global_step)
        self.save_model_checkpoint(log_flag, suffix="best_rag")
        if log_flag and hasattr(self, 'logger'):
            perp_str = f"{perplexity:.2f}" if perplexity is not None else "n/a"
            cov_str = f"{coverage:.1%}" if coverage is not None else "n/a"
            step_str = (
                f"step={self._best_rag_step}"
                if self._best_rag_step is not None else f"epoch={self._best_rag_epoch}"
            )
            soft_note = (
                f" (soft: {', '.join(soft_violations)})"
                if soft_violations else ""
            )
            self.logger.info(
                f"[RAG Best] {step_str} recall@10={current_recall:.4f} "
                f"perplexity={perp_str} coverage={cov_str}{soft_note} "
                f"-> {self.file_prefix}_best_rag.pth"
            )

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

            # 1. Check coverage (codebook usage)
            current_coverage = None
            if hasattr(self, '_current_epoch_indices') and self._current_epoch_indices is not None:
                current_coverage = len(self._current_epoch_indices) / max(1, self.codebook_size)
                if current_coverage < 0.30:  # Less than 30% coverage (stricter than before)
                    collapse_indicators.append(f"Low coverage: {current_coverage:.1%} (< 30%)")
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
            # Get perplexity first for combined judgment
            perplexity = None
            if vq_stats is not None:
                perplexity = self._perplexity_from_stats(vq_stats)

            if hasattr(self, 'epoch_vq_losses') and len(self.epoch_vq_losses) > 0:
                current_vq_loss = self.epoch_vq_losses[-1]
                # Modified: VQ Loss threshold changed from 0.01 to 0.0025
                # Only trigger if Perplexity is also low (< 500), indicating true collapse
                if current_vq_loss < 0.0025:
                    # Check if Perplexity is also low (true collapse) or high (good state)
                    rag_perp_floor = float(getattr(self, 'rag_min_perplexity', 800.0))
                    if perplexity is not None and perplexity < rag_perp_floor:
                        # Both VQ Loss low AND Perplexity low = true collapse
                        collapse_indicators.append(
                            f"VQ Loss too low: {current_vq_loss:.6f} (< 0.0025) with low Perplexity: "
                            f"{perplexity:.2f} (< {rag_perp_floor:.0f})"
                        )
                    elif perplexity is not None and perplexity >= rag_perp_floor:
                        # VQ Loss low but Perplexity high = good state (codebook diversity maintained)
                        # Don't add as collapse indicator, just log as info
                        self.logger.info(
                            f"[Codebook Status] VQ Loss low ({current_vq_loss:.6f} < 0.0025) but "
                            f"Perplexity high ({perplexity:.2f} >= {rag_perp_floor:.0f}) - codebook diversity maintained"
                        )
                    else:
                        # Perplexity not available, use conservative approach
                        collapse_indicators.append(f"VQ Loss too low: {current_vq_loss:.6f} (< 0.0025)")

            # 4. Check similarity if available
            high_similarity_pairs = 0
            if hasattr(self, '_similarity_analysis_results') and 'similarity_analysis' in self._similarity_analysis_results:
                high_similarity_pairs = self._similarity_analysis_results['similarity_analysis'].get('high_similarity_pairs', 0)
                if high_similarity_pairs > (self.codebook_size * 0.1):  # More than 10% high similarity pairs
                    collapse_indicators.append(f"High similarity pairs: {high_similarity_pairs} (> {int(self.codebook_size * 0.1)})")

            # Determine if collapse is detected
            # Modified: Use combined Perplexity + VQ Loss judgment
            # Critical collapse: Perplexity < 10 (severe collapse) OR (VQ Loss < 0.0025 AND Perplexity < 500)
            critical_collapse = False
            if perplexity is not None and perplexity < 10.0:
                # Very low perplexity = severe collapse
                critical_collapse = True
            elif hasattr(self, 'epoch_vq_losses') and len(self.epoch_vq_losses) > 0:
                current_vq_loss = self.epoch_vq_losses[-1]
                if current_vq_loss < 0.0025:
                    rag_perp_floor = float(getattr(self, 'rag_min_perplexity', 800.0))
                    # VQ Loss low: only collapse if Perplexity is also low
                    if perplexity is None or perplexity < rag_perp_floor:
                        critical_collapse = True
                    # If Perplexity >= rag_perp_floor, don't treat as collapse (good state)

            if critical_collapse or len(collapse_indicators) >= 2:
                self.logger.error(
                    f"[Codebook Collapse Detected] {' | '.join(collapse_indicators)}"
                )
                return True

            # Log warning if approaching collapse
            if len(collapse_indicators) == 1:
                self.logger.warning(
                    f"[Codebook Collapse Warning] {' | '.join(collapse_indicators)}"
                )

            return False

        except Exception as e:
            self.logger.warning(f"Failed to check codebook collapse: {e}")
            return False


    def _should_early_stop(self, vq_stats=None):
        """Early stop on perplexity collapse or recall regression only.

        Coverage below rag_min_coverage is a soft warning and does not stop training.
        """
        if self.enable_rag_early_stop:
            hard_violations, soft_violations, _, _ = self._check_rag_constraints(vq_stats=vq_stats)
            self._log_rag_soft_warnings(soft_violations, log_flag=True)
            if hard_violations:
                return True, f"RAG perplexity constraint violated: {' | '.join(hard_violations)}"

        # Recall@10 regression (primary RAG metric; step-interval when step eval enabled)
        if self.step_eval_interval > 0:
            recall_stop, recall_reason = self._check_step_recall_early_stop()
        else:
            recall_stop, recall_reason = self._check_recall_early_stop_legacy_epoch()
        if recall_stop:
            return True, f"Recall-based early stop: {recall_reason}"

        # Codebook collapse detection (perplexity + VQ loss combined)
        if self._check_codebook_collapse(vq_stats=vq_stats):
            return True, "Codebook collapse detected - stopping to prevent further degradation"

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
                # min_encoding_indices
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
    @staticmethod
    def _is_backbone_layer_lora_checkpoint(state_dict):
        """Per-layer PEFT wraps each Swin block: backbone.*.base_model.model...lora_."""
        return any(
            ("backbone.encoder_layers." in k or "backbone.decoder_layers." in k)
            and ".base_model.model." in k
            and "lora_" in k
            for k in state_dict.keys()
        )

    @staticmethod
    def _is_global_lora_checkpoint(state_dict):
        """Whole-model PEFT: base_model.model.backbone...lora_ (repo_1225 peft_method=lora)."""
        return any(k.startswith("base_model.model.") and "lora_" in k for k in state_dict.keys())

    def _resolve_lora_hparams(self, checkpoint, log_flag):
        r, alpha = self.lora_r, self.lora_alpha
        if checkpoint is not None and isinstance(checkpoint, dict) and checkpoint.get("peft_config") is not None:
            peft_cfg = checkpoint["peft_config"]
            r = getattr(peft_cfg, "r", r) or r
            alpha = getattr(peft_cfg, "lora_alpha", alpha) or alpha
            if log_flag:
                self.logger.info(f"LoRA hparams from checkpoint peft_config: r={r}, alpha={alpha}")
        if r is None or alpha is None:
            raise ValueError(
                "LoRA merge requires --r and --lora_alpha (must match Aurora_trainer fine-tune), "
                "or a checkpoint that stores peft_config."
            )
        return int(r), int(alpha)

    def _global_lora_config_for_merge(self, checkpoint, log_flag):
        """Build / reuse LoraConfig for whole-model PEFT merge (peft_method=lora)."""
        if self.peft_config is not None:
            return self.peft_config
        peft_cfg = None
        if isinstance(checkpoint, dict):
            peft_cfg = checkpoint.get("peft_config")
        if peft_cfg is not None:
            if log_flag:
                self.logger.info("Using peft_config embedded in LoRA checkpoint for global merge")
            return peft_cfg
        r, alpha = self._resolve_lora_hparams(checkpoint, log_flag)
        if log_flag:
            self.logger.info(f"Constructing global LoraConfig for merge: r={r}, alpha={alpha}")
        return LoraConfig(
            target_modules=["proj", "qkv"],
            inference_mode=False,
            r=r,
            lora_alpha=alpha,
            lora_dropout=0.1,
            use_rslora=True,
        )

    def _apply_backbone_layer_lora(self, model, log_flag, unfreeze_perceiver_decoder=False, r=128, lora_alpha=256):
        """Per-layer LoRA on Swin backbone (same layout as repo_1225 Aurora_trainer lora_full_dec)."""
        common_kwargs = dict(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=0.1,
            inference_mode=False,
        )
        # PEFT compatibility: older versions (e.g. 0.7.0) don't support `use_rslora`.
        try:
            encoder_lora = LoraConfig(
                target_modules=["qkv", "proj"],
                layers_pattern="encoder_layers",
                use_rslora=True,
                **common_kwargs,
            )
            decoder_lora = LoraConfig(
                target_modules=["qkv", "proj", "fc1", "fc2", "lin1", "lin2"],
                layers_pattern="decoder_layers",
                use_rslora=True,
                **common_kwargs,
            )
        except TypeError as e:
            if "use_rslora" not in str(e):
                raise
            if log_flag:
                self.logger.warning(
                    "Current PEFT doesn't support LoraConfig(use_rslora=...). Falling back to standard LoRA config."
                )
            encoder_lora = LoraConfig(
                target_modules=["qkv", "proj"],
                layers_pattern="encoder_layers",
                **common_kwargs,
            )
            decoder_lora = LoraConfig(
                target_modules=["qkv", "proj", "fc1", "fc2", "lin1", "lin2"],
                layers_pattern="decoder_layers",
                **common_kwargs,
            )

        for i, layer in enumerate(model.backbone.encoder_layers):
            model.backbone.encoder_layers[i] = get_peft_model(layer, encoder_lora)

        for i, layer in enumerate(model.backbone.decoder_layers):
            model.backbone.decoder_layers[i] = get_peft_model(layer, decoder_lora)

        if unfreeze_perceiver_decoder:
            trainable_dec = sum(p.numel() for p in model.decoder.parameters())
            if log_flag:
                self.logger.info(
                    f"Perceiver3DDecoder trainable for merge load: {trainable_dec:,} parameters"
                )

        return model

    def _merge_backbone_layer_lora_adapters(self, log_flag):
        merged_enc = merged_dec = 0
        for i, layer in enumerate(self.model.backbone.encoder_layers):
            if hasattr(layer, "merge_and_unload"):
                self.model.backbone.encoder_layers[i] = layer.merge_and_unload()
                merged_enc += 1
        for i, layer in enumerate(self.model.backbone.decoder_layers):
            if hasattr(layer, "merge_and_unload"):
                self.model.backbone.decoder_layers[i] = layer.merge_and_unload()
                merged_dec += 1
        if log_flag:
            self.logger.info(
                f"Merged per-layer LoRA adapters: encoder_layers={merged_enc}, decoder_layers={merged_dec}"
            )

    def _merge_lora_and_freeze(self, log_flag):
        """Merge LoRA checkpoint and freeze non-VQ modules for VQ-only training."""
        if self.lora_checkpoint_path is None:
            return

        if log_flag:
            self.logger.info(f"Merging LoRA checkpoint: {self.lora_checkpoint_path}")

        # Some LoRA checkpoints were saved with newer PEFT that includes `LoraRuntimeConfig`.
        # If your current PEFT version doesn't have that class, torch.load() fails during pickle
        # deserialization before we even reach model weights.
        try:
            ckpt = torch.load(self.lora_checkpoint_path, map_location="cpu", weights_only=False)
        except AttributeError as e:
            if "LoraRuntimeConfig" not in str(e):
                raise
            if log_flag:
                self.logger.warning(
                    "LoRA checkpoint needs PEFT.LoraRuntimeConfig but current PEFT doesn't have it. "
                    "Injecting a dummy LoraRuntimeConfig to allow loading checkpoint."
                )
            import peft.tuners.lora.config as lora_config

            if not hasattr(lora_config, "LoraRuntimeConfig"):
                from dataclasses import dataclass

                @dataclass
                class LoraRuntimeConfig:
                    # Field(s) are only here so the deserialized object has the expected attributes.
                    ephemeral_gpu_offload: bool = False

                lora_config.LoraRuntimeConfig = LoraRuntimeConfig

            ckpt = torch.load(self.lora_checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError("LoRA checkpoint must contain model_state_dict")

        layer_lora = self._is_backbone_layer_lora_checkpoint(state_dict)
        global_lora = self._is_global_lora_checkpoint(state_dict)
        method = (self.lora_peft_method or "").lower()

        # Prefer explicit --lora_peft_method; otherwise infer from checkpoint key layout.
        use_global = method in ("lora", "dora") or (global_lora and not layer_lora)
        use_layer = method in ("lora_full_dec", "lora_bb_dec") or (layer_lora and not use_global)

        if use_layer:
            method = method if method in ("lora_full_dec", "lora_bb_dec") else "lora_full_dec"
            unfreeze_decoder = method == "lora_full_dec"
            r, alpha = self._resolve_lora_hparams(ckpt, log_flag)

            if log_flag:
                self.logger.info(
                    f"Per-layer LoRA merge ({method}): r={r}, alpha={alpha}, unfreeze_decoder={unfreeze_decoder}"
                )

            self._apply_backbone_layer_lora(
                self.model,
                log_flag,
                unfreeze_perceiver_decoder=unfreeze_decoder,
                r=r,
                lora_alpha=alpha,
            )
            load_res = self.model.load_state_dict(state_dict, strict=False)
            missing = getattr(load_res, "missing_keys", load_res[0] if isinstance(load_res, tuple) else [])
            unexpected = getattr(load_res, "unexpected_keys", load_res[1] if isinstance(load_res, tuple) else [])
            if log_flag:
                self.logger.info(
                    f"Loaded LoRA checkpoint into adapter model: missing={len(missing)}, unexpected={len(unexpected)}"
                )
                if missing:
                    self.logger.warning(f"Missing keys (sample): {list(missing)[:8]}")
                if unexpected:
                    self.logger.warning(f"Unexpected keys (sample): {list(unexpected)[:8]}")

            self._merge_backbone_layer_lora_adapters(log_flag)
            if log_flag:
                self.logger.info("Per-layer LoRA merged into Aurora+SoftVQ backbone")

        elif use_global:
            peft_cfg = self._global_lora_config_for_merge(ckpt, log_flag)
            if log_flag:
                self.logger.info(
                    f"Detected global PEFT LoRA checkpoint; attaching adapters and merging "
                    f"(r={getattr(peft_cfg, 'r', '?')}, alpha={getattr(peft_cfg, 'lora_alpha', '?')})..."
                )

            self.model = get_peft_model(self.model, peft_cfg)
            load_res = self.model.load_state_dict(state_dict, strict=False)
            if log_flag:
                missing = getattr(load_res, "missing_keys", [])
                unexpected = getattr(load_res, "unexpected_keys", [])
                self.logger.info(f"PEFT load: missing={len(missing)}, unexpected={len(unexpected)}")
                if missing:
                    self.logger.warning(f"Missing keys (sample): {list(missing)[:8]}")
                if unexpected:
                    self.logger.warning(f"Unexpected keys (sample): {list(unexpected)[:8]}")

            if hasattr(self.model, "merge_and_unload"):
                self.model = self.model.merge_and_unload()
                if log_flag:
                    self.logger.info("Global LoRA checkpoint merged successfully")
        else:
            if log_flag:
                self.logger.info("Loading checkpoint as dense weights (no LoRA adapter merge)")
            load_res = self.model.load_state_dict(state_dict, strict=False)
            if log_flag:
                missing = getattr(load_res, "missing_keys", [])
                unexpected = getattr(load_res, "unexpected_keys", [])
                self.logger.info(f"Dense load: missing={len(missing)}, unexpected={len(unexpected)}")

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
            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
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
            if not (hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq')):
                return 0
            if self._code_last_used_step is None:
                return 0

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
        except Exception:
            return 0

    def _ema_update_codebook(self):
        """Update EMA snapshot of codebook for monitoring/analysis purposes.

        修正：EMA snapshot 只用於監控和分析，不再直接覆蓋 codebook。
        這樣可以確保梯度更新不會被 EMA 平滑抵消，codebook 可以正常學習。
        """
        try:
            if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq') and self._ema_embedding is not None:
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
                if hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq'):
                    cb = self.model.aurora_vq.softvq.embedding
                    if cb.dim() == 3:
                        size = int(cb.shape[1])  # [num_codebooks, n_e, e_dim]
                    else:
                        size = int(cb.shape[0])
                    self._code_usage_counts = torch.zeros(size, dtype=torch.long)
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
            if not (hasattr(self.model, 'aurora_vq') and hasattr(self.model.aurora_vq, 'softvq')):
                return {}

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
    # Testing-time codebook report (markdown):
    # After testing a checkpoint, generate a standalone .md
    # summary with usage_ratio, entropy, top-k usage share,
    # and similarity stats. This helps evaluate codebook
    # richness beyond RMSE.
    # --------------------------------------------------------
    def _generate_codebook_report_md(self, log_flag=False):
        try:
            # Prefer trainer-aggregated counts; fallback to AuroraVQ adapter usage_count
            counts_tensor = None
            if self._code_usage_counts is not None:
                counts_tensor = self._code_usage_counts
            else:
                try:
                    if hasattr(self.model, "aurora_vq"):
                        avq = self.model.aurora_vq
                        if hasattr(avq, "usage_count") and avq.usage_count is not None:
                            counts_tensor = avq.usage_count
                        elif hasattr(avq, "softvq") and hasattr(avq.softvq, "usage_count"):
                            counts_tensor = avq.softvq.usage_count
                except Exception:
                    counts_tensor = None

            if counts_tensor is None:
                if log_flag and hasattr(self, "logger"):
                    self.logger.info("No code usage counts available (trainer/SoftVQ). Skipping codebook report.")
                return

            counts = counts_tensor.cpu().numpy()
            total_usage = int(counts.sum())
            if total_usage == 0:
                if log_flag and hasattr(self, "logger"):
                    self.logger.info("Total code usage is zero. Skipping codebook report.")
                return

            # Basic usage statistics
            usage_report = self._generate_usage_frequency_report(log_flag=False) or {}
            used_codes = usage_report.get("used_codes", int((counts > 0).sum()))
            usage_ratio = usage_report.get("usage_ratio", used_codes / len(counts))

            # Entropy of usage histogram
            probs = counts / float(total_usage)
            usage_entropy = float(-(probs * np.log(probs + 1e-12)).sum())

            # Top-k usage share
            sorted_counts = np.sort(counts)[::-1]

            def top_share(k):
                k = min(k, len(sorted_counts))
                return float(sorted_counts[:k].sum() / total_usage) if k > 0 else 0.0

            top10_share = top_share(10)
            top50_share = top_share(50)

            # Similarity statistics (if available)
            sim_stats = self._analyze_code_similarity(log_flag=False) or {}

            # Per-level usage buckets (if AuroraVQ adapter exposes them)
            level_usage = None
            try:
                vq_layer = None
                if hasattr(self.model, "aurora_vq"):
                    vq_layer = self.model.aurora_vq
                if vq_layer is not None and hasattr(vq_layer, "usage_buckets"):
                    level_usage = vq_layer.usage_buckets.detach().cpu().numpy()
            except Exception:
                level_usage = None

            # Prepare markdown report path
            report_path = os.path.join(
                self.metric_dir, f"{self.file_prefix}_codebook_report.md"
            )

            with open(report_path, "w", encoding="utf-8") as f:
                f.write(f"# Codebook Report for `{self.file_prefix}`\n\n")

                if len(self.step_metric_steps) > 0:
                    f.write(
                        f"## 訓練歷程（每 {self.metric_log_interval} step：Reco/Perp/Coverage/Used；"
                        f"每 {self.step_eval_interval} step：recall + distribution PNG）\n\n"
                    )
                    f.write("| Step | Reco | Perplexity | Coverage | Used | Recall@10 |\n")
                    f.write("|------|------|------------|----------|------|----------|\n")
                    for i, step in enumerate(self.step_metric_steps):
                        reco = self.step_metric_reco_losses[i] if i < len(self.step_metric_reco_losses) else float('nan')
                        perp = self.step_metric_perplexities[i] if i < len(self.step_metric_perplexities) else float('nan')
                        cov = self.step_metric_coverages[i] if i < len(self.step_metric_coverages) else float('nan')
                        used = self.step_metric_used_codes[i] if i < len(self.step_metric_used_codes) else float('nan')
                        r10 = self.step_metric_recall_at_10[i] if i < len(self.step_metric_recall_at_10) else float('nan')
                        reco_s = f"{reco:.4f}" if not (isinstance(reco, float) and reco != reco) else "n/a"
                        perp_s = f"{perp:.2f}" if not (isinstance(perp, float) and perp != perp) else "n/a"
                        cov_s = f"{cov:.1%}" if not (isinstance(cov, float) and cov != cov) else "n/a"
                        used_s = f"{used:.0f}" if not (isinstance(used, float) and used != used) else "n/a"
                        r10_s = f"{r10:.4f}" if not (isinstance(r10, float) and r10 != r10) else "n/a"
                        f.write(f"| {step} | {reco_s} | {perp_s} | {cov_s} | {used_s} | {r10_s} |\n")
                    f.write("\n")

                if self._best_rag_step is not None:
                    f.write("## RAG Best Checkpoint\n\n")
                    f.write(f"- **best_rag_step**: {self._best_rag_step}\n")
                    f.write(f"- **best_rag_recall@10**: {self._best_rag_recall_at_10:.4f}\n")
                    f.write(f"- **checkpoint**: `{self.file_prefix}_best_rag.pth`\n\n")

                if self.enable_monitoring and hasattr(self, 'analyzer'):
                    f.write("## Codebook Distribution PNG\n\n")
                    f.write(
                        f"- **目錄**: `{self.analyzer.output_dir}`\n"
                        f"- **檔名**: `codebook_distribution_step_<N>.png` "
                        f"（每 {self.step_eval_interval} step；訓練結束若未落在整數倍也會補一張）\n\n"
                    )

                f.write("## 基本資訊\n\n")
                f.write(f"- **codebook_size**: {len(counts)}\n")
                f.write(f"- **total_usage**: {total_usage}\n")
                f.write(f"- **used_codes**: {used_codes}\n")
                f.write(f"- **usage_ratio**: {usage_ratio:.3f}\n")
                f.write(f"- **usage_entropy**: {usage_entropy:.3f}\n")
                f.write(f"- **mean_usage**: {usage_report.get('mean_usage', 0):.2f}\n")
                f.write(f"- **std_usage**: {usage_report.get('std_usage', 0):.2f}\n\n")

                f.write("## Top-k 使用情況\n\n")
                f.write(f"- **Top‑10 share**: {top10_share*100:.2f}%\n")
                f.write(f"- **Top‑50 share**: {top50_share*100:.2f}%\n")
                f.write(
                    f"- **max_usage (code {usage_report.get('max_usage_idx', -1)} )**: {usage_report.get('max_usage', 0)}\n"
                )
                f.write(
                    f"- **min_usage (code {usage_report.get('min_usage_idx', -1)} )**: {usage_report.get('min_usage', 0)}\n\n"
                )

                # List top-10 codes
                top_k = min(10, len(sorted_counts))
                f.write("### Top‑10 codes by usage\n\n")
                if top_k > 0:
                    top_indices = np.argsort(counts)[::-1][:top_k]
                    f.write("| Rank | Code ID | Usage | Share (%) |\n")
                    f.write("|------|---------|-------|-----------|\n")
                    for rank, cid in enumerate(top_indices, start=1):
                        c = counts[cid]
                        share = 100.0 * c / total_usage
                        f.write(f"| {rank} | {cid} | {int(c)} | {share:.2f} |\n")
                    f.write("\n")
                else:
                    f.write("無有效使用的 code。\n\n")

                # Per-level usage & diversity (if available)
                if level_usage is not None and level_usage.ndim == 2 and level_usage.shape[1] == len(counts):
                    f.write("## 各 Level 的使用度與多樣性\n\n")
                    num_levels = level_usage.shape[0]
                    for lvl in range(num_levels):
                        c_lvl = level_usage[lvl]
                        total_lvl = int(c_lvl.sum())
                        if total_lvl == 0:
                            f.write(f"- **Level {lvl}**: total_usage=0（未被使用）\n")
                            continue
                        used_lvl = int((c_lvl > 0).sum())
                        usage_ratio_lvl = used_lvl / float(len(c_lvl))
                        probs_lvl = c_lvl / float(total_lvl)
                        entropy_lvl = float(-(probs_lvl * np.log(probs_lvl + 1e-12)).sum())
                        # top-10 share 於該 level
                        sorted_lvl = np.sort(c_lvl)[::-1]
                        k = min(10, len(sorted_lvl))
                        top10_share_lvl = float(sorted_lvl[:k].sum() / total_lvl) if k > 0 else 0.0
                        f.write(
                            f"- **Level {lvl}**: total_usage={total_lvl}, "
                            f"used_codes={used_lvl}/{len(c_lvl)} "
                            f"(coverage={usage_ratio_lvl:.3f}), "
                            f"entropy={entropy_lvl:.3f}, "
                            f"Top‑10 share={top10_share_lvl*100:.2f}%\n"
                        )
                    f.write("\n")

                # Similarity section
                if sim_stats:
                    f.write("## 相似度統計（codebook 多樣性）\n\n")
                    f.write(f"- **mean_similarity**: {sim_stats.get('mean_similarity', 0):.3f}\n")
                    f.write(f"- **std_similarity**: {sim_stats.get('std_similarity', 0):.3f}\n")
                    f.write(f"- **max_similarity**: {sim_stats.get('max_similarity', 0):.3f}\n")
                    f.write(f"- **high_similarity_pairs(>0.9)**: {sim_stats.get('high_similarity_pairs', 0)}\n")
                    f.write(f"- **moderate_similarity_pairs(0.7–0.9)**: {sim_stats.get('moderate_similarity_pairs', 0)}\n")
                    f.write(f"- **low_similarity_pairs(≤0.7)**: {sim_stats.get('low_similarity_pairs', 0)}\n\n")
                else:
                    f.write("## 相似度統計\n\n")
                    f.write("目前無可用的 codebook 相似度統計。\n\n")

                # Per-variable / type usage (說明限制)
                f.write("## 按變數 / 類型的使用情況（說明）\n\n")
                f.write(
                    "- 目前 Aurora encoder 將所有變數共同嵌入同一組 latent tokens，中間沒有保留「token 對應到哪個變數/層級」的顯式標籤。\n"
                )
                f.write(
                    "- 因此在 Stage1 架構下，無法在不改 encoder 的前提下，**準確統計**「某個 code 主要被哪些變數 / 層級激活」或「每個變數類型主用哪些 codes」。\n"
                )
                f.write(
                    "- 若要支援這類分析，需要在 encoder 或 VQ adapter 中保留 per-token 的變數索引，並在更新 usage 時按變數分桶累積。\n"
                )
                f.write(
                    "- 在此版本中，report 僅提供 **全體使用度 / 多樣性**（usage_ratio、entropy、top‑k 使用 share、相似度）作為 codebook 豐富度的主要指標。\n"
                )

            if log_flag and hasattr(self, "logger"):
                self.logger.info(f"Codebook report saved at {report_path}")

        except Exception as e:
            if log_flag and hasattr(self, "logger"):
                self.logger.warning(f"Failed to generate codebook report md: {e}")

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

    def _save_codebook_distribution_snapshot(self, log_flag=True):
        """Save lightweight codebook distribution PNG (no val dataloader pass)."""
        if not self.enable_monitoring or not hasattr(self, 'analyzer'):
            return None
        step = int(self.global_step)
        if self._last_distribution_step == step:
            return None
        usage_counts = None
        if hasattr(self, '_code_usage_counts') and self._code_usage_counts is not None:
            usage_counts = self._code_usage_counts
        was_training = self.model.training
        try:
            result = self.analyzer.plot_distribution_snapshot(
                self.model, step=step, usage_counts=usage_counts
            )
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()
        if result is not None:
            self._last_distribution_step = step
            if log_flag and hasattr(self, 'logger'):
                self.logger.info(
                    f"[Codebook Distribution] saved at step={step}: {result['path']}"
                )
        return result

    def _perform_codebook_analysis(self, batch_idx):
        """Deprecated: use _save_codebook_distribution_snapshot at step_eval_interval."""
        return self._save_codebook_distribution_snapshot(log_flag=True)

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
    parser.add_argument(
        '--era5_dataset',
        type=str,
        choices=['month', '1year', '5year'],
        default='month',
        help=(
            'ERA5 dataset scope: month=Global_ERA5_month (dev, 202201 train), '
            '1year=Global_ERA5_1year (2023), 5year=Global_ERA5 (2019-2023 train). '
            'With --region / --lat_* --lon_*, uses ERA5_Global_Crop with the same time span.'
        ),
    )
    parser.add_argument(
        '--region',
        type=str,
        default=None,
        choices=['taiwan', 'east', 'central', 'west'],
        help='Named regional crop (ERA5 lon 0-360). Overrides default global training.',
    )
    parser.add_argument('--lat_min', type=float, default=None, help='Min latitude for spatial crop')
    parser.add_argument('--lat_max', type=float, default=None, help='Max latitude for spatial crop')
    parser.add_argument('--lon_min', type=float, default=None, help='Min longitude for spatial crop (0-360)')
    parser.add_argument('--lon_max', type=float, default=None, help='Max longitude for spatial crop (0-360)')
    parser.add_argument('--batch_size', type = int, default=1)
    parser.add_argument('--num_workers', type = int, default=8)
    parser.add_argument('--epochs', type = int, default=1)
    parser.add_argument('--r', type = int, default=None)
    parser.add_argument('--lora_alpha', type = int, default=None)
    parser.add_argument('--peft_method', type = str, choices=['lora', 'dora'], default=None,
                        help='Global PEFT on full model (legacy). For repo_1225 lora_full_dec checkpoints use --lora_peft_method instead.')
    parser.add_argument(
        '--lora_peft_method',
        type=str,
        choices=['lora', 'dora', 'lora_bb_dec', 'lora_full_dec'],
        default='lora_full_dec',
        help='How to interpret --lora_checkpoint_path from Aurora_trainer (default: lora_full_dec).',
    )
    parser.add_argument('--scheduler_type', type = str, choices=['none', 'constant', 'cosine', 'cosine_warmup', 'cosine_warmrestarts', 'warmup', 'step', 'exponential'], default='cosine',)
    # Default warmup_ratio tuned for codebook stability; for Aurora 13B the trainer further scales warmup internally.
    parser.add_argument('--warmup_ratio', type = float, default=0.2)

    # SoftVQ
    parser.add_argument('--codebook_size', type=int, default=64)
    parser.add_argument('--reco_weight', type=float, default=0.03,
                        help='Reconstruction loss weight (lower for RAG-oriented codebook training)')
    parser.add_argument('--softvq_entropy_weight', type=float, default=550.0,
                        help='Entropy loss weight for SoftVQ anti-collapse regularization')
    parser.add_argument('--softvq_tau', type=float, default=0.85)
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
    parser.add_argument('--lr_codebook', type=float, default=2e-3, help='Learning rate for codebook')
    parser.add_argument('--weight_decay_codebook', type=float, default=1e-5, help='Weight decay for codebook')
    parser.add_argument('--adam_beta2', type=float, default=0.98)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--dead_code_steps', type=int, default=3000)
    parser.add_argument('--enable_monitoring', type=str_to_bool, default=True, help='Enable enhanced monitoring and analysis')
    parser.add_argument('--hybrid_init_ratio', type=float, default=0.0, help='Random initialization ratio: 0.0 = 100% K-means (0% random), 1.0 = 100% random (0% K-means)')
    parser.add_argument('--commit_weight', type=float, default=0.0,
                        help='Commitment loss weight between z_proj and z_q (0 = disabled, RAG default)')

    # Codebook recall@K evaluation (Testing A, epoch-end on val loader)
    parser.add_argument('--enable_recall_eval', type=str_to_bool, default=True,
                        help='Run recall@K probe after each epoch (default: true)')
    parser.add_argument('--recall_max_ref', type=int, default=16384,
                        help='Max reference pool size for recall@K')
    parser.add_argument('--recall_max_query', type=int, default=4096,
                        help='Max query pool size for recall@K')
    parser.add_argument('--recall_max_batches', type=int, default=30,
                        help='Max val batches to collect tokens for recall')
    parser.add_argument('--recall_seeds', type=str, default='20260508',
                        help='Comma-separated RNG seeds for recall ref/query split')
    parser.add_argument('--recall_ref_ratio', type=float, default=0.8,
                        help='Fraction of pooled tokens used as reference bank')

    # RAG-oriented early stopping & checkpoint selection
    parser.add_argument('--rag_min_perplexity', type=float, default=800.0,
                        help='Minimum epoch-mean perplexity for RAG-feasible codebook (8192 codes)')
    parser.add_argument('--rag_min_coverage', type=float, default=0.90,
                        help='Soft coverage warning threshold (unique codes / codebook_size); does not hard-stop')
    parser.add_argument('--recall_early_stop_patience', type=int, default=1,
                        help='Stop after recall@10 drops below best for this many step-eval intervals')
    parser.add_argument('--enable_rag_early_stop', type=str_to_bool, default=True,
                        help='Enable RAG constraint + recall-based early stopping')
    parser.add_argument('--step_eval_interval', type=int, default=1000,
                        help='Run recall@K eval and best_rag checkpoint every N global steps (0=disable)')
    parser.add_argument('--metric_log_interval', type=int, default=100,
                        help='Log reco/perp/coverage/used aggregates every N global steps for curve plotting')
    parser.add_argument('--perplexity_stop_window', type=int, default=50,
                        help='Rolling window (batches) for immediate perplexity-based early stop')

    # L_align parameters
    parser.add_argument('--align_use', type=str_to_bool, default=False, help='Master switch for align loss functionality. When False, completely disables align loss. Teacher model: microsoft/aurora/aurora-0.25-pretrained.ckpt')
    parser.add_argument('--align_weight', type=float, default=0.1, help='Weight for L_align loss (λ_align)')
    parser.add_argument('--align_proj_dim', type=int, default=256, help='Projection MLP hidden dimension (default: embed_dim)')
    parser.add_argument('--Aurorabig', type=str_to_bool, default=False, help='Use Aurora 13B (512-dim) model instead of AuroraSmall (256-dim). Default: False (uses AuroraSmall)')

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
        commit_weight=args.commit_weight,
        enable_recall_eval=args.enable_recall_eval,
        recall_max_ref=args.recall_max_ref,
        recall_max_query=args.recall_max_query,
        recall_max_batches=args.recall_max_batches,
        recall_seeds=args.recall_seeds,
        recall_ref_ratio=args.recall_ref_ratio,
        rag_min_perplexity=args.rag_min_perplexity,
        rag_min_coverage=args.rag_min_coverage,
        recall_early_stop_patience=args.recall_early_stop_patience,
        enable_rag_early_stop=args.enable_rag_early_stop,
        step_eval_interval=args.step_eval_interval,
        metric_log_interval=args.metric_log_interval,
        perplexity_stop_window=args.perplexity_stop_window,
        era5_dataset=args.era5_dataset,
        aurorabig=args.Aurorabig,
        lora_peft_method=args.lora_peft_method,
        lora_r=args.r,
        lora_alpha=args.lora_alpha,
        region=args.region,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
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