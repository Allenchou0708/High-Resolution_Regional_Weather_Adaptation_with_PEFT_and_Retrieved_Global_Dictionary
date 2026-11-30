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
            # entropy loss (per chunk) - 現在已經在 compute_entropy_loss 中修正了符號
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
    def __init__(self, train_split, leadtime, peft_config=None, checkpoint_path=None, root_dir=None, mode=None, rollout_step=None, epochs=None, file_prefix=None, scheduler_type="cosine", warmup_ratio=None, batch_size=None, num_workers=None, weight_decay=None, codebook_size=512, gradient_accumulation_steps=1, codebook_path=None, lora_checkpoint_path=None, lr=2e-4):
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
        self.use_full_finetune = (peft_config is None)

        # VQDConv - use codebook_size instead of vq_dconv_atoms
        self.use_vq_dconv = True
        self.vq_dconv_atoms = codebook_size

        if mode not in ["train", "testing"]:
            raise ValueError(f"Unsupported mode: {mode}. Use 'train' or 'testing'")

        self.use_full_finetune = (peft_config is None)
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
        ).to('cpu')  # to CPU first for memory efficiency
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

        # Load weights if provided
        if load_weights and self.checkpoint_path:
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            gc.collect()

        # Load external codebook if provided (first stage codebook)
        if self.codebook_path is not None:
            self._load_codebook(log_flag)

        # 注意：不在此處調用 _freeze_non_dconv_params，因為：
        # 1. 在 PEFT 模式下，load_model_peft 會正確調用 _freeze_lora_and_vqdconv
        # 2. 在 LoRA merge 模式下，_merge_lora_and_freeze 會正確處理凍結策略
        # 3. 在 full fine-tuning 模式下，應該保持所有參數可訓練
        self._count_params(log_flag)

        # Move model to GPU after all initialization
        if torch.cuda.is_available():
            self.model = self.model.to('cuda')
            if log_flag:
                print(f"Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            if log_flag:
                print("CUDA not available, using CPU")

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
                    # 直接載入到 SoftVectorQuantizer 的 embedding 參數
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
        """Helper method to find codebook tensor in checkpoint"""
        # Try different possible keys for codebook
        possible_keys = [
            'aurora_vq.embedding.weight',
            'model.aurora_vq.embedding.weight',
            'embedding.weight',
            'codebook'
        ]

        for key in possible_keys:
            if key in checkpoint:
                return checkpoint[key]

        # If not found, return None
        return None

    def _freeze_non_dconv_params(self, log_flag):
        """
        A. 解凍並訓練的參數（實現區域適應和知識融合）：
           1. LoRA/DoRA 參數：提供對區域性數據的動態、低秩適應能力
           2. VQDConv 融合權重：學習如何平衡輸入特徵與碼本先驗的貢獻度
           3. VQDConv 卷積模組參數：學習如何將輸入特徵映射到碼本空間並檢索知識
           4. VQ 殘差連接縮放因子：調整量化後特徵與殘差連接的強度

        B. 凍結的參數（保持全球知識和階段一訓練結果）：
           1. Swin Transformer Backbone 核心權重：保持全球資料的隱式先驗
           2. Encoder/Decoder 權重：保持特徵表示的穩定性
           3. SoftVQ 碼本權重：保持階段一訓練的靜態全球知識
        """
        freeze_cnt = 0
        train_cnt = 0
        lora_params = 0
        vqdconv_params = 0
        softvq_params = 0
        vq_scale_params = 0
        frozen_backbone_params = 0
        frozen_encoder_decoder_params = 0
        frozen_codebook_params = 0

        for name, param in self.model.named_parameters():
            param_count = param.numel()

            if ("lora" in name or "dora" in name or "adapter" in name):
                # 1. LoRA/DoRA：Swin Transformer Backbone 的動態適應能力
                param.requires_grad = True
                train_cnt += param_count
                lora_params += param_count

            elif ("vq_dconv" in name or "raw_alpha" in name):
                # 2. VQDConv 融合權重和卷積模組參數：知識平衡和檢索邏輯
                param.requires_grad = True
                train_cnt += param_count
                vqdconv_params += param_count

            elif ("vq_scale" in name):
                # 4. VQ 殘差連接縮放因子：調整量化後特徵與殘差連接的強度
                param.requires_grad = True
                train_cnt += param_count
                vq_scale_params += param_count

            elif ("softvq" in name and "embedding.weight" not in name):
                # 3. SoftVQ 非碼本參數（如 tau, entropy_loss_ratio 等）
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
            self.logger.info(f"  - VQ scale: {vq_scale_params:,}")
            self.logger.info(f"  - SoftVQ non-codebook: {softvq_params:,}")

    def _freeze_lora_and_vqdconv(self, log_flag):
        """
        與 _freeze_non_dconv_params 保持一致的參數解凍與凍結策略：
        訓練 LoRA/DoRA、VQDConv、VQ 縮放因子和 SoftVQ 非碼本參數
        """
        freeze_cnt = 0
        train_cnt = 0

        lora_params = 0
        vqdconv_params = 0
        softvq_params = 0
        vq_scale_params = 0
        frozen_backbone_params = 0
        frozen_encoder_decoder_params = 0
        frozen_codebook_params = 0

        for name, param in self.model.named_parameters():
            param_count = param.numel()

            if ("lora" in name or "dora" in name or "adapter" in name):
                # LoRA/DoRA 參數：Swin Transformer Backbone 的動態適應能力
                param.requires_grad = True
                train_cnt += param_count
                lora_params += param_count

            elif ("vq_dconv" in name or "raw_alpha" in name):
                # VQDConv 融合權重和卷積模組參數：知識平衡和檢索邏輯
                param.requires_grad = True
                train_cnt += param_count
                vqdconv_params += param_count

            elif ("vq_scale" in name):
                # VQ 殘差連接縮放因子：調整量化後特徵與殘差連接的強度
                param.requires_grad = True
                train_cnt += param_count
                vq_scale_params += param_count

            elif ("softvq" in name and "embedding.weight" not in name):
                # SoftVQ 非碼本參數（如 tau, entropy_loss_ratio 等）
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
            self.logger.info(f"  - VQ scale: {vq_scale_params:,}")
            self.logger.info(f"  - SoftVQ non-codebook: {softvq_params:,}")

    def load_model_peft(self, log_flag, load_optimizer_state=False):
        if log_flag: self.logger.info("Initializing Aurora model for PEFT fine-tuning.")

        if not VQ_AVAILABLE or AuroraSmallWithVQ is None:
            raise ImportError("Aurora VQ model is not available due to dependency issues. Please install basicsr.")
        if log_flag: self.logger.info("Using Aurora backbone with SoftVQ quantizer for PEFT (encoder -> SoftVQ -> backbone -> decoder).")
        self.model = AuroraSmallWithVQ(
            codebook_size=self.codebook_size,
            vq_sigma=self.vq_sigma,
            use_lora=False,
            autocast=False,
            use_vq_dconv=True,  # Enable VQDConv for raw_alpha training
            vq_dconv_atoms=self.codebook_size,  # Match first stage codebook_size
        )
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

        if log_flag: self.logger.info("loading checkpoint model")
        if log_flag: self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        if log_flag: self.logger.info(f"Applying new LoRA with r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
        self.model = get_peft_model(self.model, self.peft_config)

        # only train LoRA/DoRA and VQ DConv/raw_alpha
        self._freeze_lora_and_vqdconv(log_flag)

        self.model.configure_activation_checkpointing()

        if self.mode != "testing":
            self._count_params(log_flag)

        # Note: Optimizer/scheduler state loading is now handled in _load_checkpoint_model
        # This method only handles model architecture initialization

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

            # Use strict=True for PEFT mode (like old version), strict=False for full-finetune mode
            if self.use_full_finetune:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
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
                    # 直接載入到 SoftVectorQuantizer 的 embedding 參數
                    self.model.aurora_vq.softvq.embedding.copy_(codebook_tensor)

                if log_flag:
                    self.logger.info(f"Successfully loaded first stage codebook with shape: {codebook_tensor.shape}")
                    self.logger.info(f"Codebook statistics: mean={codebook_tensor.mean():.4f}, std={codebook_tensor.std():.4f}, min={codebook_tensor.min():.4f}, max={codebook_tensor.max():.4f}")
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
        # In second stage, only LoRA/DoRA and SoftVQ parameters are trainable
        # (other parameters are frozen)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.lr, weight_decay=self.weight_decay)

        if log_flag:
            self.logger.info(f"Second stage training: {len(trainable_params)} trainable params (LoRA+SoftVQ only)")

        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            pass

    def _init_model_for_testing(self, log_flag):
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

        # 2) load codebook if provided
        if self.codebook_path:
            if log_flag: self.logger.info(f"[testing] Loading first stage codebook: {self.codebook_path}")
            self._load_codebook(log_flag)

        # 3) if have old LoRA checkpoint to merge
        if self.lora_checkpoint_path is not None and self.peft_config is not None:
            if log_flag: self.logger.info(f"[testing] Merging old LoRA checkpoint: {self.lora_checkpoint_path}")
            # attach adapters then load
            self.model = get_peft_model(self.model, self.peft_config)
            try:
                ckpt = torch.load(self.lora_checkpoint_path, map_location='cpu')
                state_dict = ckpt.get('model_state_dict', ckpt)
                self.model.load_state_dict(state_dict, strict=False)
                if hasattr(self.model, 'merge_and_unload'):
                    self.model = self.model.merge_and_unload()
                    if log_flag: self.logger.info("[testing] Old LoRA merged successfully")
            except Exception as e:
                if log_flag: self.logger.warning(f"[testing] Old LoRA merge failed: {e}")

        # 4) attach fresh LoRA for current evaluation stage, if peft_config provided
        if self.peft_config is not None:
            if log_flag: self.logger.info("[testing] Attaching fresh LoRA adapters for evaluation stage")
            self.model = get_peft_model(self.model, self.peft_config)

        # 5) load final checkpoint_path weights (trained stage) while on CPU
        if self.checkpoint_path:
            if log_flag: self.logger.info(f"[testing] Loading final trained checkpoint: {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
        else:
            if log_flag: self.logger.warning("[testing] No checkpoint_path provided; using current model weights")

        # 6) freeze policy aligns with train: LoRA + VQ DConv only (no optimizer here)
        self._freeze_lora_and_vqdconv(log_flag)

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
            if self.lora_checkpoint_path is not None:
                if log_flag: self.logger.info("Using base model for LoRA merge (skip attaching PEFT before merge)")
                self._load_model(log_flag, load_optimizer_state=False)
            else:
                if self.use_full_finetune:
                    if log_flag: self.logger.info("Using full fine-tuning mode")
                    self._load_model(log_flag, load_optimizer_state=False)
                else:
                    if log_flag: self.logger.info("Using PEFT mode (LoRA)")
                    self.load_model_peft(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            # LoRA merge
            if self.lora_checkpoint_path is not None:
                self._merge_lora_and_freeze(log_flag)
                self._setup_grouped_lr(log_flag)
            else:
                # 如果沒有 lora_checkpoint_path，仍需要設定凍結和建立 optimizer
                if self.peft_config is not None:
                    self._freeze_lora_and_vqdconv(log_flag)
                self._setup_grouped_lr(log_flag)

            # Dataset setup
            self.train_dataset = Raw_ERA5(split='train', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            # self.val_dataset   = Raw_ERA5(split='val', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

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
                pin_memory=False,
                num_workers=optim_workers,
                worker_init_fn=self.worker_init_fn,
                persistent_workers=use_persistent,
                prefetch_factor=prefetch,
                drop_last=True,
                multiprocessing_context='forkserver' if optim_workers > 0 else None,
            )
            # self.val_loader = DataLoader(
            #     self.val_dataset,
            #     batch_size=self.batch_size,
            #     shuffle=False,
            #     pin_memory=False,
            #     num_workers=optim_workers,
            #     persistent_workers=use_persistent,
            #     prefetch_factor=prefetch,
            #     drop_last=True,
            #     multiprocessing_context='forkserver' if optim_workers > 0 else None,
            # )

            self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)
            # Use default loss weights for second stage training
            self.criterion = AuroraVQLoss(
                reco_weight=1.0,  # Default reconstruction weight
                vq_weight=0.0     # VQ weight disabled in second stage (no SoftVQ training)
            )
            if log_flag:
                self.logger.info("Second stage training: Using default loss weights (VQDConv only)")
                self.logger.info("Loss configuration: Total Loss = 1.0 * reco_loss + 0.0 * vq_loss")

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

                # if log_flag: self.logger.info(f"Validating Epoch {self.epoch+1} start")
                # self.valid_epoch()
                # if log_flag: self.logger.info(f"Validating Epoch {self.epoch+1} finished")
                # self.mean_validating_losses.append(self.global_val_loss)
                # if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")

                if self.scheduler_type not in ["cosine_warmup", "warmup"]:
                    self.scheduler.step()

                # # build test loader
                # self.test_dataset = Raw_ERA5(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
                # self.test_loader = DataLoader(
                #         self.test_dataset,
                #         batch_size=32,
                #         shuffle=False,
                #         pin_memory=True,
                #         num_workers=optim_workers,
                #         persistent_workers=False,
                #         prefetch_factor=4
                # )

                # if log_flag: self.logger.info("start testing")
                # self.test_epoch()
                # if log_flag: self.logger.info("===testing complete===")
                # if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
                # if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")
                # self._generate_csv(log_flag)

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
                    persistent_workers=False,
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
                        pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                        with torch.no_grad():
                            label_norm = label.normalise(surf_stats=self.model.surf_stats)
                        total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                        loss = total_loss_batch
                else:
                    # CPU mode without autocast
                    pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                    with torch.no_grad():
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)
                    total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                    loss = total_loss_batch
                # For fair comparison, log only SmoothL1 loss (MAE-like)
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

                        self.logger.info(f"[Train Batch {batch_idx}] Total={loss.item():.3f}, Reco={reco_val:.3f}, VQ={vq_val:.3f}")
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
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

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
            avg_total = self.global_train_loss
            self.logger.info(
                f"[Train Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}"
            )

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
                        pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                        with torch.no_grad():
                            label_norm = label.normalise(surf_stats=self.model.surf_stats)
                        total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                        loss = total_loss_batch
                else:
                    # CPU mode without autocast
                    pred, vq_loss, vq_stats = self.model.forward(input, leadtime=self.leadtime)
                    with torch.no_grad():
                        label_norm = label.normalise(surf_stats=self.model.surf_stats)
                    total_loss_batch, loss_dict = self.criterion(pred, label_norm, vq_loss, vq_stats)
                    loss = total_loss_batch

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
                    if reco_loss_value is not None:
                        reco_val = float(reco_loss_value.item()) if hasattr(reco_loss_value, 'item') else float(reco_loss_value)
                        sum_reco_loss += reco_val
                    else:
                        self.logger.warning(f"[Val Batch {batch_idx}] 無法取得 reco_loss，跳過此 batch 統計")
                        continue
                    if vq_loss_value is not None:
                        vq_val = float(vq_loss_value.item()) if hasattr(vq_loss_value, 'item') else float(vq_loss_value)
                        sum_vq_loss += vq_val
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
            avg_total = self.global_val_loss
            self.logger.info(
                f"[Val Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}"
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

                # rollout deal with VQ and non-VQ output
                if torch.cuda.is_available():
                    with torch.autocast(device_type="cuda", dtype=torch.float32):
                        preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
                else:
                    # CPU mode without autocast
                    preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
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
        """Merge LoRA checkpoint and freeze non-VQDConv modules for VQDConv-only training."""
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

        # Re-attach a fresh LoRA for current stage training
        if self.peft_config is not None:
            if log_flag: self.logger.info("Attaching fresh LoRA adapters for current training stage")
            self.model = get_peft_model(self.model, self.peft_config)

        # After merge/reattach, align freeze policy with Dictionary trainers
        self._freeze_lora_and_vqdconv(log_flag)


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
    parser.add_argument('--warmup_ratio', type = float, default=0.1)
    parser.add_argument('--codebook_size', type=int, default=512)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--lora_checkpoint_path', type=str, default=None)

    # Codebook loading parameters (for second stage)
    parser.add_argument('--codebook_path', type=str, default=None)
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
        codebook_path=args.codebook_path, lora_checkpoint_path=args.lora_checkpoint_path, lr=args.lr
    )

    if args.mode == "train":
        assert args.file_prefix is not None, "Please enter the file_prefix!"
        trainer.main_process()
    elif args.mode == "testing":
        trainer.main_process()
    else:
        print(f"not support this mode: {args.mode}")

    print("All Done.")