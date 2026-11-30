import sys
import argparse
import random
import math
import logging
import os
import gc
import copy
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import csv
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import pandas as pd
from skimage.transform import resize
from peft import LoraConfig, get_peft_model
import torch.utils.data as tud
import time

from aurora.model.aurora_vq import AuroraSmallWithVQ, AuroraWithVQ, AuroraHighResWithVQ
from aurora.model.aurora import AuroraSmall
from global_context import GlobalERA5Context, GlobalERA5Forecaster



from aurora import rollout
from aurora.batch import Batch, Metadata
from aurora.utils.loss import SmoothL1Loss
from aurora.utils.metrics import my_rmse_val, my_mae_val, my_acc_val
from aurora.utils.acc import (
    normalize_climatology_uri,
    open_wb2_climatology,
    build_climatology_batch_for_acc,
    vars_config_for_acc,
)
from aurora.utils.schedulers import CosineAnnealingWarmupLR, WarmupLR

# 預裁切 WB2 ERA5 氣候態（見 phchiang/climatology_interpolation.py）；testing 預設讀此本機 Zarr 以加速。
# 改回全球請傳：--acc_climatology_zarr gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr
DEFAULT_ACC_CLIMATOLOGY_ZARR = (
    "/scratch3/users/phchiang/out/climatology/wb2_clim_usa_central.zarr"
)

from dataset import Raw_ERA5
from dataset_hrrr import HRRR

import wandb

from torch.utils.checkpoint import checkpoint

# Force reset CUDA environment to avoid conflicts
os.environ.pop("CUDA_DEVICE_ORDER", None)
os.environ.pop("CUDA_CACHE_DISABLE", None)
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)

# Set clean CUDA environment
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"




# Force CUDA initialization before any torch operations

if torch.cuda.is_available():
    torch.cuda.empty_cache()
gc.collect()

# Enable TF32 to reduce memory/compute pressure on supported GPUs
if torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

# automatic check self.args.log_flag and design logging or not
# will not write like if args.logfile logging

class LogFlagFilter(logging.Filter):
    def __init__(self, log_flag):
        super().__init__()
        self.log_flag = log_flag

    def filter(self, record):
        return self.log_flag


class Aurora_trainer:
    def __init__(self, args=None):

        # training stratagy
        self.args = args
        self.mode = args.mode
        self.gradient_accumulation_steps = args.gradient_accumulation_steps


        # paths

        self.root_dir = self.args.root_dir



        self.test_checkpoint_path = self.args.test_checkpoint_path

        if self.args.mode == "train" :
            self.file_prefix = self.args.file_prefix

        elif self.args.mode == "testing":
            # Prefer checkpoint filename for inference prefix; fallback to codebook
            if self.test_checkpoint_path:
                ckpt_name = os.path.basename(self.test_checkpoint_path)
                stem = ckpt_name[:-4] if ckpt_name.endswith('.pth') else os.path.splitext(ckpt_name)[0]
                self.file_prefix = f"test_{stem}"
            elif self.args.codebook_path:
                model_name = self.args.codebook_path.split("/")[-1][:-4]
                self.file_prefix = f"test_{model_name}"
            else:
                self.file_prefix = "test_default"
            if self.args.forecast_blending:
                self.file_prefix += "_forecast_blending"

        self.log_dir = f"{self.root_dir}/logs/{self.args.dataset}" ### need model name or it will conflate
        self.saved_model_dir = f"{self.root_dir}/weights/{self.args.dataset}/{self.file_prefix}" ### need model name or it will conflate
        self.metric_dir = f"{self.root_dir}/metrics/{self.args.dataset}/leadtime_{self.args.leadtime}/{self.file_prefix}" ### need model name or it will conflate


        self.log_file_name = os.path.join(self.log_dir, f"{self.file_prefix}.log")
        if self.args.testing_metric == "mae":
            self.metric_file_name_rmse = os.path.join(self.metric_dir, f"{self.file_prefix}_MAE.csv")
        else :
            self.metric_file_name_rmse = os.path.join(self.metric_dir, f"{self.file_prefix}_RMSE.csv")
        self.metric_file_name_acc = os.path.join(self.metric_dir, f"{self.file_prefix}_ACC.csv")
        self._create_dirs()


        self.logging_filter = LogFlagFilter(self.args.log_flag)
        self.logger = self._setup_logger()

        self.logger.setLevel(logging.INFO)
        self.logger.addFilter(LogFlagFilter(self.args.log_flag))



        # hyperparameters
        self.leadtime = args.leadtime
        self.rollout_step = args.rollout_step
        self.epochs = args.epochs
        self.scheduler_type = args.scheduler_type
        self.warmup_ratio = args.warmup_ratio
        self.batch_size = args.batch_size
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.global_step = 0
        self.epoch = 0

        # codebook settings
        self.codebook_size = args.codebook_size
        self.codebook_path = args.codebook_path
        self.lambda_rd_init = args.lambda_rd_init
        self.enable_lambda_generator = args.enable_lambda_generator
        self.codebook_projection = None # Codebook projection layer (for 13B -> Small transfer)
        self.global_context_provider = None
        self.global_forecaster = None

        # Validate lambda_rd_init is in valid range (0, 1)
        if not (0.0 < self.lambda_rd_init < 1.0):
            raise ValueError(f"lambda_rd_init must be in (0, 1), got {self.lambda_rd_init}")



        # Aurora Model setting
        self.lora_checkpoint_path = args.lora_checkpoint_path

        if self.args.freeze_aurora != True and self.args.divergence_mode == "vertical" :
            self.vars = {
                "surf_vars": ["2t", "10u", "10v", "msl"],
                "atmos_vars": ["t", "u", "v", "q", "z", "w"],
                "static_vars": ["z", "slt", "lsm"],
            }
        else :
            self.vars = {
                "surf_vars": ["2t", "10u", "10v", "msl"],
                "atmos_vars": ["t", "u", "v", "q", "z"],
                "static_vars": ["z", "slt", "lsm"],
            }

        self.vars_acc = vars_config_for_acc(self.vars)
        self.testing_acc_enabled = (
            self.args.mode == "testing"
            and not getattr(self.args, "disable_testing_acc", False)
            and (len(self.vars_acc["surf_vars"]) + len(self.vars_acc["atmos_vars"]) > 0)
        )
        self._ds_clim_testing = None

        # Dataset
        self.num_workers = args.num_workers

        self.idx2real_pressurelevel = [
            1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50
        ]

        self.selected_channel = tuple(self.args.div_channel) # horizontal

        # Stage1 Parameter
        # VQVAE settings : will not alter
        self.vq_sigma = 0.25
        self.softvq_tau = 0.25 # stage1 initialized
        self.softvq_entropy_ratio = 0.15
        # Align SoftVQ defaults with stage-1
        self.softvq_show_usage = True
        self.softvq_l2_norm = True
        self.softvq_chunk_size_tokens = 1024

        # VQDConv - use codebook_size
        self.use_vq_dconv = True
        self.vq_dconv_atoms = self.args.codebook_size


        # Record
        self.atmos_levels = []
        self.mean_training_losses = []
        self.mean_validating_losses = []
        self.global_train_loss = 0.0
        self.global_val_loss=0.0
        self.mean_metric_per_step_rmse = [{} for _ in range(self.rollout_step)]
        self.mean_metric_per_step_acc = [{} for _ in range(self.rollout_step)]
        self.scaler = GradScaler()

        # Epoch-level statistics accumulators (for epoch-end summary)
        self._epoch_feature_stats_train = []  # list of dicts from _compute_feature_concentration_stats
        self._epoch_feature_stats_val = []
        self._epoch_grad_norms_train = []  # list of gradient norms (for epoch-end summary)

        # Epoch-level code usage (train/val) for histogram & top-k summary
        self._epoch_code_usage_train = None
        self._epoch_code_usage_val = None

        # Epoch-level lambda_rd statistics (for dynamic lambda_generator analysis)
        self._epoch_lambda_rd_train = []  # list of lambda_rd values per batch (train)
        self._epoch_lambda_rd_val = []    # list of lambda_rd values per batch (val)

        if self.args.mode == "train" and self.args.dev != True:
            self._setup_wandb()

        self.statistic_div = None

    @staticmethod
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)

    def _set_seed(self, seed=42):
        sys.setrecursionlimit(100000)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _create_dirs(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        if not os.path.exists(self.saved_model_dir):
            os.makedirs(self.saved_model_dir, exist_ok=True)
        elif self.args.resume == False and self.args.mode == 'train' and self.args.dev == False :
            raise "The model name duplicate !!!!"
        if not os.path.exists(self.metric_dir):
            os.makedirs(self.metric_dir, exist_ok=True)


    def _setup_logger(self):

        if self.args.logging_mode == "test_in_file" :
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
                handlers=[
                    logging.FileHandler(self.log_file_name),
                    logging.StreamHandler()
                ]
            )

        else :
            if self.mode == "testing":
                logging.basicConfig(
                    level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    handlers=[
                        logging.StreamHandler()
                    ] # testing will not in the file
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

    def _setup_wandb(self):
        self.wandb = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity="30033allen-national-chengchi-university",
            # Set the wandb project where this run will be logged.
            project="Aurora_Stage2",
            # Track hyperparameters and run metadata.

            name= f"{self.file_prefix}",

            config={
                "mode": self.args.mode,
                "freeze_stage2": self.args.freeze_stage2,
                "freeze_aurora": self.args.freeze_aurora,
                "resume" : self.args.resume,
                "leadtime" : self.args.leadtime,
                "rollout_step": self.args.rollout_step,
                "lr": self.args.lr,
                "batch_size": self.args.batch_size,
                "weight_decay": self.args.weight_decay,
                "r": self.args.r,
                "lora_alpha": self.args.lora_alpha,
                "scheduler_type": self.args.scheduler_type,
                "warmup_ratio": self.args.warmup_ratio,
                "codebook_size": self.args.codebook_size,
                "lambda_rd_init": self.args.lambda_rd_init,
                "enable_lambda_generator": self.args.enable_lambda_generator,
                "peft_method": self.args.peft_method,
                "finetune_mode": self.args.finetune_mode,
                "aurora_model": self.args.aurora_model,
                "patch_size": self.args.patch_size,
                "dataset": self.args.dataset,
                "use_month": self.args.use_month,
                "multiresolution": self.args.multiresolution,
                "alpha_1_2": self.args.alpha_1_2,
                "alpha_1_4": self.args.alpha_1_4,
            },
        )

    # find codebook checkpoint
    def _find_codebook_tensor(self, checkpoint):
        """recursively find codebook tensor in a checkpoint dict and return codebook tensor or None

        Strategy:
          1) find codebook tensor alias keys (ex : candidate_keys).
          2) DFS each ckpt keys to find those who have ['embedding', 'codebook', 'aurora_vq'].
          3) Shape-based fallback: prefer tensors whose shape matches
             [n_e, e_dim], [e_dim, n_e], or [1, n_e, e_dim], where n_e == codebook_size.
          4) DFS each ckpt keys do Shape-based fallback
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

        # unwrap common wrappers to deeper checkpoint
        wrapped = None
        for wrap_key in ['model_state_dict', 'state_dict']:
            if wrap_key in checkpoint and isinstance(checkpoint[wrap_key], dict):
                wrapped = checkpoint[wrap_key]
                break
        search_space = wrapped if wrapped is not None else checkpoint

        # (2) yield the dict object by dfs. ex : (a, a.l1_0, a.l1_0.l2_0, a.l1_1)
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

    # initial model without ckpt
    def make_model(self, load_optimizer_state=False):
        """Load base model with official weights and load codebook.
        Note: LoRA merging will be handled separately in load_aurora_ckpt_weight.

        Args:
            log_flag: Whether to log information
            load_optimizer_state: Whether to load optimizer state (unused, kept for compatibility)
            load_weights: Whether to load official pretrained weights (default: True)
        """

        # Select model based on use_aurora_13b flag
        if self.args.aurora_model == "big":
            self.logger.info("Using Aurora Big with SoftVQ")
            model = AuroraWithVQ(
                codebook_size=self.codebook_size,
                vq_sigma=self.vq_sigma,
                use_vq_dconv=True,
                vq_dconv_atoms=self.codebook_size,
                lambda_rd=self.lambda_rd_init,
                use_lora=False,
                autocast=False,
                freeze_stage2=self.args.freeze_stage2,
                enable_lambda_generator = self.enable_lambda_generator,
                input_args = self.args
            ).to('cpu')
            self.official_checkpoint_name = "aurora-0.25-pretrained.ckpt"
        elif self.args.aurora_model == "small":
            self.logger.info("Using Aurora Small with SoftVQ ")
            model = AuroraSmallWithVQ(
                codebook_size=self.codebook_size,
                vq_sigma=self.vq_sigma,
                use_vq_dconv=True, # stage 1 stage 2 merged
                vq_dconv_atoms=self.codebook_size,
                lambda_rd=self.lambda_rd_init,
                enable_lambda_generator = self.enable_lambda_generator,
                use_lora=False,
                autocast=False,
                freeze_stage2=self.args.freeze_stage2,
                input_args = self.args
            ).to('cpu')
            self.official_checkpoint_name = "aurora-0.25-small-pretrained.ckpt"
        elif self.args.aurora_model == "highres":
            self.logger.info("Using Aurora HighRes with SoftVQ")
            model = AuroraHighResWithVQ(
                use_lora=False,
                autocast=True,
                patch_size=self.args.patch_size,
                freeze_stage2=self.args.freeze_stage2,
                input_args = self.args
            )
            self.official_checkpoint_name = "aurora-0.1-finetuned.ckpt"

        self.logger.info(f"Loading official pretrained weights: {self.official_checkpoint_name}")
        missing_key, unexpected_key = model.load_checkpoint("microsoft/aurora", self.official_checkpoint_name, strict=False)
        missing_key = [key for key in missing_key if ("mr_proj_layers" not in key) and ("vq" not in key)]
        self.logger.info(f"official missing key = {missing_key}")
        self.logger.info(f"official unexpected key = {unexpected_key}")

        if self.args.freeze_aurora != True and self.args.divergence_mode == "vertical" :
            with torch.no_grad():
                # encoder: u -> w
                self.model.encoder.atmos_token_embeds.weights.w.copy_(
                    self.model.encoder.atmos_token_embeds.weights.u
                )

                # decoder head: u -> w
                self.model.decoder.atmos_heads.w.weight.copy_(
                    self.model.decoder.atmos_heads.u.weight
                )
                self.model.decoder.atmos_heads.w.bias.copy_(
                    self.model.decoder.atmos_heads.u.bias
                )

                assert torch.allclose(
                    self.model.encoder.atmos_token_embeds.weights.w,
                    self.model.encoder.atmos_token_embeds.weights.u
                )

                assert torch.allclose(
                    self.model.decoder.atmos_heads.w.weight,
                    self.model.decoder.atmos_heads.u.weight
                )

        # RD path: use VQDConv only (no SoftVQ)
        # VQDConv codebook (D layer) will be loaded from stage1 and kept frozen
        self.logger.info("Using original RD approach: VQDConv only (no SoftVQ)")

        # Verify lambda_rd or lambda_generator is trainable

        if self.args.not_share_decoder:
            self.logger.info("Using separate decoders for multiresolution (not sharing decoder weights)")
            model.integrate_additional_decoder()
            model.copy_weights_for_additional_decoder()


        """
            Test Lambda Generator if we have Lambda Generator or Test lambda_rd
        """

        if self.enable_lambda_generator and hasattr(model, 'vq_dconv') and hasattr(model.vq_dconv, 'lambda_generator'):
            lambda_gen = model.vq_dconv.lambda_generator

            # Test lambda_generator output
            test_input = torch.randn(1, 256, 8, 8)  # test input
            with torch.no_grad():
                test_lambda = lambda_gen(test_input)


            if isinstance(test_lambda, torch.Tensor):
                if test_lambda.dim() == 2:  # (B, 1)
                    lambda_value = test_lambda.item()
                elif test_lambda.dim() == 4:  # (B, 1, H, W)
                    lambda_value = test_lambda.mean().item()
                else:
                    lambda_value = test_lambda.mean().item()
            else:
                lambda_value = float(test_lambda)

            self.logger.info(f"lambda_generator (conv) initialized: output={lambda_value:.4f} (trainable, init={self.lambda_rd_init:.4f})")

        elif hasattr(model, 'lambda_rd') and model.lambda_rd is not None:
            lambda_rd_tensor = model.lambda_rd
            if isinstance(lambda_rd_tensor, torch.Tensor):
                lambda_rd_value = torch.sigmoid(lambda_rd_tensor.detach().reshape(())).item()
                self.logger.info(f"lambda_rd initialized: {lambda_rd_value:.4f} (trainable parameter, init={self.lambda_rd_init:.4f})")

        # with open("whole_stage2_model.txt", "w") as f:
        #     for name, param in self.model.named_parameters():
        #         f.write(f"{name}\n")

        # peft if need it
        if self.args.peft_method is not None and self.args.r is not None and self.args.lora_alpha is not None:
            model = self.packaged_by_lora(model)
            # with open("aurora_vq_small_lora_slight_model.txt", "w") as f:
            #     for name, param in self.model.named_parameters():
            #         f.write(f"{name}\n")

        else :
            self.logger.info("No PEFT")

        model.configure_activation_checkpointing()
        # gradient checkpointing, not to save some forward result and recompute in the backward, to save memory

        return model

    def packaged_by_lora(self, model):
        # set the peft_config based on method selection
        if args.peft_method is not None and args.r is not None and args.lora_alpha is not None:
            if args.peft_method == 'lora_slight':
                self.logger.info("Using Lora Slight")
                peft_config = LoraConfig(
                    target_modules=["proj", "qkv"],
                    inference_mode=False,
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                )

                model = get_peft_model(model, peft_config)

            elif args.peft_method == 'dora':
                self.logger.info("Using Dora")
                peft_config = LoraConfig(
                    use_dora=True,
                    target_modules=["proj", "qkv"],
                    inference_mode=False,
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                    use_rslora=True,
                )

                model = get_peft_model(model, peft_config)

            elif self.args.peft_method == "lora_strdec":
                self.logger.info("Using Lora Stronger Backbone Decoder")
                encoder_lora = LoraConfig(
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                    inference_mode=False,
                    target_modules=["qkv", "proj"],
                    layers_pattern="encoder_layers",
                )

                decoder_lora = LoraConfig(
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                    inference_mode=False,
                    target_modules=["qkv", "proj", "fc1", "fc2", "lin1", "lin2"],
                    layers_pattern="decoder_layers",
                )

                # print(f"type of self.model.backbone.encoder_layers: {type(self.model.backbone.encoder_layers)}")
                # print(f"type of self.model.backbone.decoder_layers: {type(self.model.backbone.decoder_layers)}")
                # print(f"type of self.model.backbone.encoder_layers[0]: {type(self.model.backbone.encoder_layers[0])}")
                # print(f"type of self.model.backbone.decoder_layers[0]: {type(self.model.backbone.decoder_layers[0])}")

                for i, layer in enumerate(model.backbone.encoder_layers):
                    model.backbone.encoder_layers[i] = get_peft_model(layer, encoder_lora)

                for i, layer in enumerate(model.backbone.decoder_layers):
                    model.backbone.decoder_layers[i] = get_peft_model(layer, decoder_lora)

            elif self.args.peft_method == "lora_updec":
                self.logger.info("Using Lora Backbone Decoder with upsample")
                encoder_lora = LoraConfig(
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                    inference_mode=False,
                    target_modules=["qkv", "proj"],
                    layers_pattern="encoder_layers",
                )

                decoder_lora = LoraConfig(
                    r=self.args.r,
                    lora_alpha=self.args.lora_alpha,
                    lora_dropout=0.1,
                    inference_mode=False,
                    target_modules=["qkv", "proj", "lin1", "lin2"],
                    layers_pattern="decoder_layers",
                )

                # print(f"type of self.model.backbone.encoder_layers: {type(self.model.backbone.encoder_layers)}")
                # print(f"type of self.model.backbone.decoder_layers: {type(self.model.backbone.decoder_layers)}")
                # print(f"type of self.model.backbone.encoder_layers[0]: {type(self.model.backbone.encoder_layers[0])}")
                # print(f"type of self.model.backbone.decoder_layers[0]: {type(self.model.backbone.decoder_layers[0])}")

                for i, layer in enumerate(model.backbone.encoder_layers):
                    model.backbone.encoder_layers[i] = get_peft_model(layer, encoder_lora)

                for i, layer in enumerate(model.backbone.decoder_layers):
                    model.backbone.decoder_layers[i] = get_peft_model(layer, decoder_lora)




            else:
                raise ValueError(f"Unsupported PEFT method: {args.peft_method}")


            # with open(f"{self.args.peft_method}_model.txt", "w") as f :
            #     for name, param in model.named_parameters():
            #         f.write(name + "\n")

            return model


    # load ckpt and codebook tensor
    def load_aurora_ckpt_weight(self):
        """Merge LoRA checkpoint from repo_1022 into backbone and freeze non-VQDConv modules for Stage 2 training.
        This ensures the backbone has merged LoRA weights and no longer has independent LoRA modules.
        """

        if self.lora_checkpoint_path is not None:

            self.logger.info(f"Merging LoRA checkpoint from repo_1022: {self.lora_checkpoint_path}")

            # load checkpoint
            ckpt = torch.load(self.lora_checkpoint_path, map_location='cpu')
            state_dict = ckpt.get('model_state_dict', ckpt)

            filtered_state = {}
            skipped = []

            for k, v in state_dict.items():
                # 規則 1：直接排除你不想載的 module
                if k.startswith("vq_dconv.") or k.startswith("aurora_vq.embedding"):
                    skipped.append(k)
                    continue

                filtered_state[k] = v




            missing = []
            unexpected = []
            try:
                load_res = self.model.load_state_dict(filtered_state, strict=False)
                if isinstance(load_res, tuple) and len(load_res) == 2:
                    missing, unexpected = load_res
                elif hasattr(load_res, 'missing_keys') and hasattr(load_res, 'unexpected_keys'):
                    missing, unexpected = load_res.missing_keys, load_res.unexpected_keys
            except Exception as e:
                self.logger.warning(f"{e}!!!")
                self.logger.warning("load aurora ckpt weight Exception!!!")
                missing, unexpected = ['<load_failed>'], []

            print(f"skip param = {skipped}")
            print(f"load aurora ckpt weight missing = {missing}")
            print(f"load aurora ckpt weight unexpected = {unexpected}")

            # check LoRA checkpoint
            looks_like_lora = any(('lora_' in k or 'lora_A' in k or 'lora_B' in k) for k in filtered_state.keys())
            too_many_missing = isinstance(missing, (list, tuple)) and len(missing) > 50

            if looks_like_lora : # lora checkpoint
                self.logger.info("Finished Load lora checkpoint")

                # if freeze aurora, then convert aurora into testing mode
                if self.args.freeze_aurora :
                    if hasattr(self.model, 'merge_and_unload'):
                        self.model = self.model.merge_and_unload()
                        self.logger.info("LoRA checkpoint merged successfully into backbone (baseline solidified)")
                    else:
                        self.logger.warning("Model does not support merge_and_unload. LoRA may not be properly merged.")

            if too_many_missing :
                self.logger.warning("Load checkpoint with too many missing")


        # Load Stage 1 codebook if provided (should be loaded before LoRA merge)
        # RD: load only into VQDConv D layer
        if self.codebook_path is not None:
            self._load_codebook()


        #
        # insert coefficient generator ckpt?
        #
        if self.args.resume_checkpoint_path is not None :

            if self.args.freeze_aurora == True and self.args.freeze_stage2 == False :
                self.merge_unload_lora(self.model)

            self.load_pass_resume_ckpt(self.args.resume_checkpoint_path)


        # Stage 2: No fresh LoRA attachment needed (training VQDConv + lambda_rd)
        # self.logger.info("Stage 2: LoRA merged, skipping fresh LoRA attachment (training VQDConv + lambda_rd)")

        # Apply freeze policy: train VQDConv + lambda_rd

    # load stage1 codebook
    def _load_codebook(self):

        try:
            self.logger.info(f"Loading first stage codebook from: {self.codebook_path}")

            file_ext = os.path.splitext(self.codebook_path)[1].lower()
            codebook_tensor = None

            """
                Check if file is .npy (k-means codebook) or .pth (checkpoint)
                and get kmeans_array and codebook_tensor (trained codebook)
            """

            if file_ext == '.npy':
                # Direct .npy file (k-means codebook from k_means.py)
                self.logger.info("Detected .npy file format (k-means codebook). Loading directly...")
                kmeans_array = np.load(self.codebook_path) # codebook_size, dim
                # Convert numpy array to torch tensor
                codebook_tensor = torch.from_numpy(kmeans_array).float()

                self.logger.info(f"Loaded k-means codebook from .npy file. Shape: {codebook_tensor.shape}")
                self.logger.info(f"K-means codebook statistics: mean={kmeans_array.mean():.4f}, std={kmeans_array.std():.4f}, min={kmeans_array.min():.4f}, max={kmeans_array.max():.4f}")

                # Infer codebook source based on embedding dimension
                if codebook_tensor.shape[1] == 512:
                    self.logger.info("Detected Aurora 13B k-means codebook (e_dim=512) from decoder-stage tokens.")
                elif codebook_tensor.shape[1] == 256:
                    self.logger.info("Detected AuroraSmall k-means codebook (e_dim=256) from decoder-stage tokens.")

            else:
                # .pth checkpoint file (trained codebook from BackboneSoftVQ_trainer)
                self.logger.info("Detected .pth checkpoint file format. Extracting codebook from checkpoint...")
                checkpoint = torch.load(self.codebook_path, map_location='cpu', weights_only=False)

                # Find codebook tensor with robust search
                # try direct
                if isinstance(checkpoint, dict):
                    for container in [checkpoint.get('model_state_dict', {}), checkpoint.get('state_dict', {}), checkpoint]:
                        if not isinstance(container, dict):
                            continue

                        # Check for SoftVQ embedding (from BackboneSoftVQ_trainer)
                        if 'aurora_vq.softvq.embedding' in container and isinstance(container['aurora_vq.softvq.embedding'], torch.Tensor):
                            codebook_tensor = container['aurora_vq.softvq.embedding']
                            self.logger.info("Found codebook at: aurora_vq.softvq.embedding")
                            break
                            # torch.Size([1, 4096, 256])

                        # Check for standard VQ embedding
                        if 'aurora_vq.embedding.weight' in container and isinstance(container['aurora_vq.embedding.weight'], torch.Tensor):
                            codebook_tensor = container['aurora_vq.embedding.weight']
                            self.logger.info("Found codebook at: aurora_vq.embedding.weight")
                            break

                if codebook_tensor is None:
                    codebook_tensor = self._find_codebook_tensor(checkpoint)

            """
                load codebook_tensor into codebook
            """

            if codebook_tensor is not None and hasattr(self.model, 'vq_dconv'):

                # reshape to [n_e, e_dim] format
                emb_2d = codebook_tensor
                shape = tuple(emb_2d.shape)

                # 2026/1/21 code review can remove  shape == 3
                if len(shape) == 3 and shape[0] == 1:
                    # SoftVQ format: [1, n_e, e_dim] -> [n_e, e_dim]
                    emb_2d = emb_2d.reshape(shape[1], shape[2])
                elif len(shape) == 2:
                    pass
                else:
                    raise ValueError(f"Unsupported codebook tensor shape: {shape}")

                if emb_2d.shape[0] != self.codebook_size:
                    raise ValueError(
                        f"Codebook size mismatch: expected {self.codebook_size}, got {emb_2d.shape[0]}"
                    )

                # embedding dimension
                expected_e_dim = 256  # VQDConv channel_compression output dim
                actual_e_dim = emb_2d.shape[1] # n, dim

                if actual_e_dim == expected_e_dim:
                    # AuroraSmall (256-dim) codebook: load directly and keep frozen

                    self.logger.info(f"Detected AuroraSmall codebook (e_dim={actual_e_dim}). Loading directly without projection.")

                    # load into VQDConv D layer (codebook)
                    self.model.vq_dconv.load_codebook_weights(emb_2d)

                    self.logger.info(f"Successfully loaded AuroraSmall codebook to VQDConv D layer. shape={tuple(emb_2d.shape)}")
                    self.logger.info(f"Codebook statistics: mean={emb_2d.mean():.4f}, std={emb_2d.std():.4f}, min={emb_2d.min():.4f}, max={emb_2d.max():.4f}")
                    self.logger.info("Codebook is frozen and only used for retrieval (original RD approach)")

                elif actual_e_dim == 512: # aurora big
                    # Aurora 13B (512-dim) codebook: use dynamic projection mode
                    self.logger.info(f"Detected Aurora 13B codebook (e_dim={actual_e_dim}). Using dynamic projection mode (512 -> 256).")

                    # create projection layer: 512 -> 256
                    # use Xavier init to preserve semantics
                    self.codebook_projection = torch.nn.Linear(512, 256, bias=False)
                    torch.nn.init.xavier_uniform_(self.codebook_projection.weight, gain=1.0)

                    # attach projection layer to model (attribute for freeze_param_and_count handling)
                    self.model.codebook_projection = self.codebook_projection

                    # dynamic projection: pass original 512-d codebook with projection layer to VQDConv
                    # VQDConv applies projection dynamically on each forward
                    self.model.vq_dconv.load_codebook_weights(emb_2d, codebook_projection=self.codebook_projection)

                    self.logger.info(f"Loaded Aurora 13B codebook (shape={tuple(emb_2d.shape)}) with dynamic projection.")
                    self.logger.info(f"Original codebook statistics: mean={emb_2d.mean():.4f}, std={emb_2d.std():.4f}, min={emb_2d.min():.4f}, max={emb_2d.max():.4f}")

                    # show initial projected stats (for sanity check only)
                    with torch.no_grad():
                        emb_2d_projected = self.codebook_projection(emb_2d)
                        self.logger.info(f"Initial projected codebook statistics: mean={emb_2d_projected.mean():.4f}, std={emb_2d_projected.std():.4f}")
                    self.logger.info("Codebook projection layer is trainable and will be applied dynamically in each forward pass.")
                    self.logger.info("This allows the projection to adapt 13B semantics to Small model during training.")

                else:
                    self.logger.error(
                        f"CRITICAL: Unsupported codebook embedding dimension: {actual_e_dim}. "
                        f"Expected 256 (AuroraSmall) or 512 (Aurora 13B)."
                    )
                    raise ValueError(
                        f"Unsupported codebook embedding dimension: {actual_e_dim}. "
                        f"Expected 256 (AuroraSmall) or 512 (Aurora 13B)."
                    )
            else:
                self.logger.warning("Could not find codebook tensor in checkpoint or VQDConv not found")

        except Exception as e:
            self.logger.error(f"Failed to load first stage codebook: {e}")
            raise

    # Freeze some parameter except stage2
    def freeze_param_and_count(self):
        train_cnt = freeze_cnt = 0
        vqdconv_params = 0
        lambda_rd_params = 0
        zvq_project_layer_params = 0
        frozen_encoder_decoder_params = frozen_backbone_params = frozen_codebook_params = 0

        module_stats = {}
        meaningful_module_stats = {}

        for name, param in self.model.named_parameters():
            param_count = param.numel()
            requires = False


            # categorize each layer into group

            is_vqdconv = (
                "vq_dconv" in name and (
                    "channel_compression" in name or
                    "channel_expansion" in name or
                    "cg" in name.lower() or  # Coefficient Generator
                    "gie" in name.lower()
                    # "residual_head" in name
                )
            )

            is_lambda_generator = ("lambda_generator" in name)
            is_lambda_rd = ("lambda_rd" in name)

            # VQDConv codebook (D layer) should stay frozen (loaded from stage1, retrieval only)
            is_vqdconv_codebook = ("vq_dconv" in name and ".D." in name)
            is_codebook_projection = ("codebook_projection" in name)

            is_enc_dec = ("encoder" in name or "decoder" in name)

            is_zvq_project_layer = ("zvq_project_layer" in name)
            is_global_info_adapter = "global_cross_attention" in name


            # if not freeze stage 2

            if self.args.freeze_stage2 == False :

                # Stage 2: Train VQDConv (except codebook D), codebook_projection, lambda_generator, and lambda_rd (fallback)
                if is_vqdconv and not is_vqdconv_codebook:
                    requires = True
                elif is_codebook_projection:
                    # Codebook projection layer is trainable to adapt 13B semantics to Small
                    requires = True
                elif is_lambda_generator:
                    # Lambda generator parameters are trainable
                    requires = True
                elif is_lambda_rd:
                    # Fixed lambda_rd (fallback when lambda_generator is disabled)
                    requires = True
                else:
                    requires = False

                if is_zvq_project_layer and self.args.use_zvq_project_layer:
                    requires = True

                # Freeze VQDConv codebook (D layer) - loaded from first stage, only for retrieval
                if is_vqdconv_codebook:
                    requires = False




            # if not freeze aurora

            if self.args.freeze_aurora == False : # encoder, backbone, decoder open

                if self.args.multiresolution == "Half_Quarter" or self.args.multiresolution == "Only_Quarter":
                    if "mr_proj_layers.0" in name :
                        requires = True

                if self.args.multiresolution == "Half_Quarter" or self.args.multiresolution == "Only_Half":
                    if "mr_proj_layers.1" in name :
                        requires = True

                if self.args.finetune_mode == "full_finetune" :
                    if name.startswith("encoder") or name.startswith("decoder") or name.startswith("backbone"):
                        requires = True

                elif self.args.finetune_mode == "lora_finetune" :
                    if "lora_A" in name or "lora_B" in name :
                        requires = True
                    if is_global_info_adapter:
                        requires = True

                elif self.args.finetune_mode == "samescale_ed" :
                    if "lora_A" in name or "lora_B" in name :
                        requires = True


                    if self.args.peft_method == "lora_strdec" and (name.startswith("encoder") or name.startswith("decoder")) :
                        requires = True
                    elif self.args.peft_method == "lora_slight" and (name.startswith("base_model.model.encoder") or name.startswith("base_model.model.decoder")) :
                        requires = True

                    # 2026/1/21 code review

                elif self.args.finetune_mode == "samescale_d":
                    if "lora_A" in name or "lora_B" in name :
                        requires = True

                    if (self.args.peft_method == "lora_strdec" or self.args.peft_method == "lora_updec") and name.startswith("decoder") :
                        requires = True
                    elif self.args.peft_method == "lora_slight" and name.startswith("base_model.model.decoder") :
                        requires = True

                     # 2026/1/21 code review

                elif self.args.finetune_mode == "mr_stage1" :
                    if "backbone.encoder_layers" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True

                    if "backbone.decoder_layers.0" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True

                    if "backbone.decoder_layers.0" in name and "upsample" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = False

                elif self.args.finetune_mode == "mr_stage2" :
                    if "backbone.decoder_layers.0" in name and "upsample" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True

                    if "backbone.decoder_layers.1" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True

                elif self.args.finetune_mode == "mr_stage3" :
                    if "backbone.decoder_layers.1" in name and "upsample" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True

                    if "backbone.decoder_layers.2" in name and ("lora_A" in name or "lora_B" in name) :
                        requires = True


                else :
                    raise ValueError("Invalid mode. Choose from ['full_finetune', 'lora_finetune', 'samescale_ed', 'samescale_d']")



            # set requires_grad
            param.requires_grad = requires



            # count parameter by category
            vqrd_module_name = "other"

            # Stage 2: Train VQDConv (except codebook D), codebook_projection, lambda_generator, and lambda_rd (fallback)
            if is_vqdconv and not is_vqdconv_codebook:
                vqdconv_params += param_count
                vqrd_module_name = "is_vqdconv (no codebook)"
            elif is_codebook_projection:
                # Codebook projection layer is trainable to adapt 13B semantics to Small
                vqdconv_params += param_count  # Count as VQDConv params for reporting
                vqrd_module_name = "codebook_projection"
            elif is_lambda_generator:
                # Lambda generator parameters are trainable
                lambda_rd_params += param_count  # counted into lambda_rd_params
                vqrd_module_name = "lambda_generator"
            elif is_lambda_rd:
                # Fixed lambda_rd (fallback when lambda_generator is disabled)
                lambda_rd_params += param_count
                vqrd_module_name = "lambda_rd"
            elif is_zvq_project_layer:
                vqrd_module_name = "zvq_project_layer"
            elif is_vqdconv_codebook:
                vqrd_module_name = "codebook"



            # count parameter by trainable or not

            if requires:
                train_cnt += param_count
            else:
                freeze_cnt += param_count
                if is_enc_dec:
                    frozen_encoder_decoder_params += param_count
                elif is_vqdconv_codebook:
                    frozen_codebook_params += param_count
                else:
                    frozen_backbone_params += param_count

            # Group by module name
            if self.args.peft_method == "lora_slight" :
                count_name = name.replace("base_model.model.", "")
            else :
                count_name = name
            module_name = count_name.split('.')[0]
            if module_name not in module_stats:
                module_stats[module_name] = {'total': 0, 'trainable': 0, 'frozen': 0}
            module_stats[module_name]['total'] += param.numel()
            if param.requires_grad:
                module_stats[module_name]['trainable'] += param.numel()
            else:
                module_stats[module_name]['frozen'] += param.numel()

            if vqrd_module_name not in meaningful_module_stats:
                meaningful_module_stats[vqrd_module_name] = {'total': 0, 'trainable': 0, 'frozen': 0}
            meaningful_module_stats[vqrd_module_name]['total'] += param.numel()
            if param.requires_grad:
                meaningful_module_stats[vqrd_module_name]['trainable'] += param.numel()
            else:
                meaningful_module_stats[vqrd_module_name]['frozen'] += param.numel()


        if self.args.count_params == True :

            trainable_percent = f"{train_cnt/(train_cnt+freeze_cnt)*100:.2f}"
            self.logger.info(f"Total parameters: {train_cnt+freeze_cnt:,}")
            self.logger.info(f"Trainable parameters: {train_cnt:,} ({trainable_percent}%)")
            self.logger.info(f"Frozen parameters: {freeze_cnt:,}")

            self.logger.info("Module-wise parameter statistics:")
            for module_name, stats in module_stats.items():
                trainable_pct = round(stats['trainable']*100/stats['total'], 2) if stats['total'] > 0 else 0
                self.logger.info(f"  {module_name}: {stats['total']:,} total, {stats['trainable']:,} trainable ({trainable_pct}%), {stats['frozen']:,} frozen")

            self.logger.info("Meaningful Module-wise parameter statistics:")
            for module_name, stats in meaningful_module_stats.items():
                trainable_pct = round(stats['trainable']*100/stats['total'], 2) if stats['total'] > 0 else 0
                self.logger.info(f"  {module_name}: {stats['total']:,} total, {stats['trainable']:,} trainable ({trainable_pct}%), {stats['frozen']:,} frozen")

        # for name, param in self.model.named_parameters():
        #     if self.args.dev :
        #         self.logger.info(f"Param: {name}, requires_grad={param.requires_grad}")



    def load_pass_resume_ckpt(self, checkpoint_path):
        # Protect first stage codebook (if already loaded) from being overwritten by checkpoint
        # Original RD path: protect VQDConv D-layer codebook
        stage1_codebook = None
        if self.codebook_path and hasattr(self.model, 'vq_dconv') and hasattr(self.model.vq_dconv, 'D'):
            stage1_codebook = self.model.vq_dconv.D.weight.clone().detach()
            self.logger.info("[testing] Saved first stage codebook (VQDConv D layer) before loading checkpoint")

        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            checkpoint = checkpoint['model_state_dict']

        # with open(f"{self.args.peft_method}_ckpt.txt", "w") as f :
        #     for name, param in checkpoint.items():
        #         f.write(name + "\n")

        # with open(f"test_self.model_{self.args.peft_method}_ckpt.txt", "w") as f :
        #     for name, param in self.model.named_parameters():
        #         f.write(name + "\n")

        filtered_state = {}
        skipped = []

        for k, v in checkpoint.items():

            # # 規則 1：直接排除你不想載的 module
            if self.args.freeze_aurora == False and self.args.freeze_stage2 == True :

                if k.startswith("vq_dconv.") or k.startswith("aurora_vq.embedding"):
                    skipped.append(k)
                    continue

            filtered_state[k] = v


        missing_key, unexpected_key = self.model.load_state_dict(filtered_state, strict=False)

        self.logger.info(f"testing skip = {skipped}")
        self.logger.info(f"testing missing_key = {missing_key}")
        self.logger.info(f"testing unexpected_key = {unexpected_key}")

        # Restore first stage codebook to ensure correct codebook is used for inference
        if stage1_codebook is not None and hasattr(self.model, 'vq_dconv') and hasattr(self.model.vq_dconv, 'D'):
            with torch.no_grad():
                self.model.vq_dconv.D.weight.copy_(stage1_codebook)
            self.logger.info("[testing] Restored first stage codebook (VQDConv D layer) after loading checkpoint (ensuring correct codebook for inference)")

    def _init_model_for_testing(self):
        """Initialize model for testing: load official weights, merge LoRA, load codebook, then load Stage 2 checkpoint."""

        # 1) load base model on CPU first
        self.model = self.make_model()

        if self.args.not_share_decoder:
            self.model.integrate_additional_decoder()

        # 2) Load official pretrained weights to Encoder, Backbone, and Decoder
        # self.logger.info(f"[testing] Loading official pretrained weights: {self.checkpoint_name}")

        # merge and unload first because lora (aurora) was merge and unload during stage2
        if self.args.freeze_aurora == True and self.args.freeze_stage2 == False :
            self.merge_unload_lora(self.model)

        # load codebook_path first or load_pass_resume_ckpt will use the wrong codebook
        if self.codebook_path is not None:
            self._load_codebook()

        # Stage 2 doesn't need fresh LoRA attachment (LoRA already merged in backbone)
        self.logger.info("[testing] Stage 2: LoRA already merged in backbone (training VQDConv + lambda_rd)")

        if self.args.zero_shot == True :
            pass

        else :
            # 5) load final test_checkpoint_path weights (trained stage) while on CPU
            if self.test_checkpoint_path:
                self.logger.info(f"[testing] Loading final trained checkpoint: {self.test_checkpoint_path}")
                self.load_pass_resume_ckpt(self.test_checkpoint_path)
            else:
                self.logger.warning("[testing] No test_checkpoint_path provided; using current model weights")

        # 6) Apply stage-based freeze policy (aligns with training stage)
        # This ensures correct parameter states for inference
        # self.freeze_param_and_count()




        # 7) move to device after all initialization
        if torch.cuda.is_available():
            self.model = self.model.to('cuda')
            self.logger.info(f"[testing] Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.logger.info("[testing] CUDA not available, using CPU")

    def merge_unload_lora(self, this_model):
        # set the peft_config based on method selection
        if args.peft_method is not None and args.r is not None and args.lora_alpha is not None:
            self.logger.info("Lora Merge and Unload")
            if args.peft_method == 'lora_slight':
                this_model.merge_and_unload()

            elif args.peft_method == 'dora':
                this_model.merge_and_unload()

            elif self.args.peft_method == "lora_strdec":

                for i, layer in enumerate(this_model.backbone.encoder_layers):
                    this_model.backbone.encoder_layers[i].merge_and_unload()

                for i, layer in enumerate(this_model.backbone.decoder_layers):
                    this_model.backbone.decoder_layers[i].merge_and_unload()

            elif self.args.peft_method == "lora_updec":

                for i, layer in enumerate(this_model.backbone.encoder_layers):
                    this_model.backbone.encoder_layers[i].merge_and_unload()

                for i, layer in enumerate(this_model.backbone.decoder_layers):
                    this_model.backbone.decoder_layers[i].merge_and_unload()

            else:
                raise ValueError(f"Unsupported PEFT method: {args.peft_method}")

    # set group lr, weight_decay and initialize Optimizer
    def _setup_grouped_lr(self):
        # Stage 2: VQDConv and lambda_generator/lambda_rd parameters are trainable
        # Fine-grained grouping: set different LRs per component type
        lambda_generator_params = []
        lambda_rd_params = []  # fallback fixed lambda_rd
        codebook_projection_params = []
        vqdconv_core_params = []  # CG, GIE, channel_compression, channel_expansion
        zvq_project_layer_params = []
        aurora_params = []
        other_params = []

        for name, param in self.model.named_parameters():


            is_vqdconv = (
                "vq_dconv" in name and (
                    "channel_compression" in name or
                    "channel_expansion" in name or
                    "cg" in name.lower() or  # Coefficient Generator
                    "gie" in name.lower()
                    # "residual_head" in name
                )
            )



            if not param.requires_grad:
                continue
            if 'lambda_generator' in name:
                lambda_generator_params.append(param)
            elif 'lambda_rd' in name:  # fallback fixed lambda_rd
                lambda_rd_params.append(param)
            elif 'codebook_projection' in name:
                codebook_projection_params.append(param)
            elif "encoder" in name or "backbone" in name or "decoder" in name :
                aurora_params.append(param)
            elif 'zvq_project_layer' in name:
                zvq_project_layer_params.append(param)
            elif is_vqdconv:
                vqdconv_core_params.append(param)
            else :
                other_params.append(param)

        # LR strategy:

        # 2) Lambda generator: smaller LR
        lambda_generator_lr = self.lr * 0.5

        # 4) lambda_rd (fallback): same LR as lambda_generator
        lambda_rd_lr = self.args.lambda_rd_lr

        # 3) Codebook projection: smaller LR
        codebook_projection_lr = self.lr * 2
         # 2026/1/21 code review can adjust

        aurora_lr = self.lr

        zvq_lr = self.args.zvq_project_layer_lr

        # 1) VQDConv core: base LR (main feature transform)
        vqdconv_lr = self.lr

        other_params_lr = self.lr






        param_groups = []
        if lambda_generator_params:
            param_groups.append({'params': lambda_generator_params, 'lr': lambda_generator_lr, 'weight_decay': self.weight_decay})
        if lambda_rd_params:
            param_groups.append({'params': lambda_rd_params, 'lr': lambda_rd_lr, 'weight_decay': self.weight_decay})
        if codebook_projection_params:
            param_groups.append({'params': codebook_projection_params, 'lr': codebook_projection_lr, 'weight_decay': self.weight_decay})
        if aurora_params :
            param_groups.append({'params': aurora_params, 'lr': aurora_lr, 'weight_decay': self.weight_decay})
        if zvq_project_layer_params:
            param_groups.append({'params': zvq_project_layer_params, 'lr': zvq_lr, 'weight_decay': self.weight_decay})



        if vqdconv_core_params:
            if self.args.cg_no_wd :
                param_groups.append({'params': vqdconv_core_params, 'lr': vqdconv_lr, 'weight_decay': 0.0})
            else:
                param_groups.append({'params': vqdconv_core_params, 'lr': vqdconv_lr, 'weight_decay': self.weight_decay})
        if other_params :
            param_groups.append({'params': other_params, 'lr': other_params_lr, 'weight_decay': self.weight_decay})

        self.optimizer = torch.optim.AdamW(param_groups)

        if self.args.resume :
            checkpoint = torch.load(self.args.resume_checkpoint_path, weights_only=False, map_location='cpu')
            if 'optimizer_state_dict' in checkpoint:
                checkpoint = checkpoint['optimizer_state_dict']
            self.optimizer.load_state_dict(checkpoint)


        lambda_generator_count = sum(p.numel() for p in lambda_generator_params)
        lambda_rd_count = sum(p.numel() for p in lambda_rd_params)
        codebook_projection_count = sum(p.numel() for p in codebook_projection_params)
        aurora_count = sum(p.numel() for p in aurora_params)
        zvq_count = sum(p.numel() for p in zvq_project_layer_params)
        vqdconv_core_count = sum(p.numel() for p in vqdconv_core_params)
        other_count = sum(p.numel() for p in other_params)
        total_count = lambda_generator_count + lambda_rd_count + codebook_projection_count + aurora_count + zvq_count + vqdconv_core_count  + other_count

        # Try to fetch lambda value (dynamic or fixed)
        lambda_rd_value = None
        if lambda_generator_params and hasattr(self.model, 'vq_dconv') and hasattr(self.model.vq_dconv, 'lambda_generator'):
            # Test lambda_generator
            test_input = torch.randn(1, 256, 8, 8)
            self.model = self.model.to(self.device)
            test_input = test_input.to(self.device)
            with torch.no_grad():
                test_lambda = self.model.vq_dconv.lambda_generator(test_input)
                if isinstance(test_lambda, torch.Tensor):
                    if test_lambda.dim() == 2:
                        lambda_rd_value = test_lambda.item()
                    else:
                        lambda_rd_value = test_lambda.mean().item()
        elif hasattr(self.model, 'lambda_rd') and isinstance(self.model.lambda_rd, torch.Tensor):
            lambda_rd_value = torch.sigmoid(self.model.lambda_rd.detach().reshape(())).item()

        self.logger.info(f"Stage 2 training: {len(param_groups)} parameter group(s), {total_count:,} trainable params")
        self.logger.info(f"Learning rate strategy: VQDConv={vqdconv_lr:.2e} (base), Lambda={lambda_generator_lr:.2e} ({lambda_generator_lr/vqdconv_lr:.1%} of base)" + (f", Projection={codebook_projection_lr:.2e} ({codebook_projection_lr/vqdconv_lr:.1%} of base)" if codebook_projection_params else ""))
        # self.logger.info("Architecture flow:")
        # self.logger.info("    1. Encoder output X (B, L, D)")
        # self.logger.info("    2. X → VQDConv (inside: Lambda Generator generates lambda_rd from x_compressed)")
        # self.logger.info("    3. VQDConv outputs: Z_VQ (prior) + lambda_rd")
        # self.logger.info("    4. X and Z_VQ both passed to Backbone")
        # self.logger.info("    5. RD fusion: F = sigmoid(lambda_rd) * X + (1 - sigmoid(lambda_rd)) * Z_VQ")
        # self.logger.info("Performed at Backbone's last decoder layer (before final concatenation)")

        # Lambda generator (produces lambda_rd dynamically inside VQDConv)
        if lambda_generator_params:
            self.logger.info(f"lambda_generator (conv): {lambda_generator_count:,} params, LR={lambda_generator_lr:.2e}" + (f", current output={lambda_rd_value:.2f}" if lambda_rd_value is not None else ""))


        # lambda_rd (fallback) – only exists when lambda_generator is disabled
        if lambda_rd_params:
            self.logger.info(f"lambda_rd (fixed scalar, fallback): {lambda_rd_count:,} params, LR={lambda_rd_lr:.2e}" + (f", current sigmoid={lambda_rd_value:.4f}" if lambda_rd_value is not None else ""))

        if not lambda_generator_params and not lambda_rd_params:
            self.logger.warning("lambda_generator/lambda_rd parameters not found in optimizer groups!")

        # Codebook projection – only when using Aurora 13B codebook (512-dim)
        if codebook_projection_params:
            self.logger.info(f"Codebook projection (13B->Small, 512→256): {codebook_projection_count:,} params, LR={codebook_projection_lr:.2e} (fine-tuning)")
        else:
            self.logger.info(f"Codebook projection: Using AuroraSmall 256-dim codebook directly")

        if aurora_params :
            self.logger.info(f"Aurora Encoder/Backbone/Decoder: {aurora_count:,} params, LR={aurora_lr:.2e}")

        if zvq_project_layer_params:
            self.logger.info(f"ZVQ projection layer: {zvq_count:,} params, LR={zvq_lr:.2e}")

        # VQDConv core components
        if vqdconv_core_params:
            self.logger.info(f"VQDConv core (CG/GIE/channel_compression/channel_expansion): {vqdconv_core_count:,} params, LR={vqdconv_lr:.2e}")
        else:
            self.logger.warning("VQDConv core parameters not found in optimizer groups!")

        if other_params:
            self.logger.info(f"Other parameters: {other_count:,} params, LR={other_params_lr:.2e}")

    def _compute_feature_concentration_stats(self, features, vq_stats=None): # analysis for code
        """
        Compute feature concentration statistics (returns dict, does not print):
          - number of used codes from vq_stats (if provided)
          - codebook perplexity (if indices available)
          - per-sample L2 norms
          - pairwise cosine similarity between samples

        Args:
            features(pred from model): torch.Tensor, shape (B, C, H, W) or (B, D)
            vq_stats: optional dict with indices tensor

        Returns:
            dict with stats: {'used_codes', 'perplexity', 'l2_mean', 'l2_min', 'l2_max',
                             'cos_sim_mean', 'cos_sim_min', 'cos_sim_max', 'batch_size'}
            Returns None if computation fails or features invalid.
        """
        try:
            stats = {}

            # ----- used codes & perplexity from vq_stats -----
            if isinstance(vq_stats, dict):
                indices_tensor = None

                for key in ["indices", "min_encoding_indices", "used_indices"]:
                    if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                        indices_tensor = vq_stats[key]
                        break


                # count for perplexity and used_codes
                if indices_tensor is not None:
                    flat = indices_tensor.detach().to("cpu").reshape(-1) # b, 1, L statistics
                    stats['used_codes'] = len(set(flat.tolist()))
                    # compute perplexity from histogram over indices
                    total_tokens = int(flat.numel())
                    if total_tokens > 0:
                        if hasattr(self.model, 'vq_dconv') and hasattr(self.model.vq_dconv, 'atoms'):
                            codebook_size = int(self.model.vq_dconv.atoms)
                        else:
                            codebook_size = int(self.codebook_size)
                        hist = torch.bincount(flat, minlength=codebook_size).to(torch.float32)
                        if hist.sum() > 0:
                            p = hist / hist.sum()
                            p = p[p > 0]
                            H = -(p * torch.log(p)).sum()
                            stats['perplexity'] = float(torch.exp(H).item())

            # ----- prepare features: (B, D_flat) on CPU -----
            if not isinstance(features, torch.Tensor):
                return None

            feat = features.detach()

            if feat.dim() > 2:
                # flatten spatial dimensions
                feat = feat.view(feat.size(0), -1)
            elif feat.dim() == 1:
                # single vector, nothing to compare
                feat = feat.unsqueeze(0)

            feat = feat.to("cpu", dtype=torch.float32)
            B = feat.size(0)
            if B <= 1:
                return None

            stats['batch_size'] = B

            # ----- L2 norms per sample -----
            l2_norms = torch.norm(feat, dim=1)
            stats['l2_mean'] = float(l2_norms.mean().item())
            stats['l2_min'] = float(l2_norms.min().item())
            stats['l2_max'] = float(l2_norms.max().item())

            # ----- cosine similarity between samples -----
            # to keep cost reasonable, cap batch size for similarity stats
            max_samples = 64
            if B > max_samples:
                feat_sim = feat[:max_samples]
            else:
                feat_sim = feat
            feat_sim = F.normalize(feat_sim, p=2, dim=1)
            sim_matrix = torch.matmul(feat_sim, feat_sim.t())  # (B', B')
            # take upper triangle (excluding diagonal)
            mask = torch.triu(torch.ones_like(sim_matrix), diagonal=1).bool()
            sims = sim_matrix[mask]
            if sims.numel() > 0:
                stats['cos_sim_mean'] = float(sims.mean().item())
                stats['cos_sim_min'] = float(sims.min().item())
                stats['cos_sim_max'] = float(sims.max().item())
            else:
                stats['cos_sim_mean'] = stats['cos_sim_min'] = stats['cos_sim_max'] = float("nan")

            return stats

        except Exception:
            return None

    def _update_epoch_code_usage(self, vq_stats, mode: str = "train"): # code usage histogram
        """
        Accumulate per-epoch code usage histogram for train/val.
        mode: 'train' or 'val'
        """
        try:
            if not isinstance(vq_stats, dict):
                return

            indices_tensor = None

            for key in ["indices", "min_encoding_indices", "used_indices"]:
                if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                    indices_tensor = vq_stats[key]
                    break

            if indices_tensor is None:
                return

            flat = indices_tensor.detach().to("cpu").reshape(-1)
            if flat.numel() == 0:
                return

            # determine codebook size from VQDConv if available
            if hasattr(self.model, "vq_dconv") and hasattr(self.model.vq_dconv, "atoms"):
                size = int(self.model.vq_dconv.atoms)
            else:
                size = int(self.codebook_size)

            if mode == "train":
                if self._epoch_code_usage_train is None or self._epoch_code_usage_train.numel() != size:
                    self._epoch_code_usage_train = torch.zeros(size, dtype=torch.long)
                hist = torch.bincount(flat, minlength=size)
                self._epoch_code_usage_train += hist.to(self._epoch_code_usage_train.dtype)
            elif mode == "val":
                if self._epoch_code_usage_val is None or self._epoch_code_usage_val.numel() != size:
                    self._epoch_code_usage_val = torch.zeros(size, dtype=torch.long)
                hist = torch.bincount(flat, minlength=size)
                self._epoch_code_usage_val += hist.to(self._epoch_code_usage_val.dtype)
        except Exception:
            pass

    def _log_epoch_code_usage(self, mode: str = "train"):
        """
        At epoch end, summarise histogram & top-k usage for train/val.
        """
        try:
            if mode == "train":
                counts = self._epoch_code_usage_train
                tag = "Train"
            else:
                counts = self._epoch_code_usage_val
                tag = "Val"

            if counts is None or counts.numel() == 0:
                return

            counts = counts.to(torch.float32)
            total_usage = float(counts.sum().item())
            if total_usage <= 0:
                return

            used_codes = int((counts > 0).sum().item())
            codebook_size = int(counts.numel())
            usage_ratio = used_codes / max(1, codebook_size)

            # top-k codes by usage
            k = min(10, codebook_size)
            top_vals, top_idx = torch.topk(counts, k=k)

            top_info = ", ".join(
                [f"{int(i)}:{int(v)}" for i, v in zip(top_idx.tolist(), top_vals.tolist())]
            )
            self.logger.info(
                f"[Code Usage {tag} Epoch {self.epoch+1}] used_codes={used_codes}/{codebook_size} ({usage_ratio*100:.2f}%), total_usage={total_usage:.0f}"
            )
            self.logger.info(
                f"[Code Usage {tag} Epoch {self.epoch+1}] top-{k} codes (id:count): {top_info}"
            )
            return usage_ratio
        except Exception:
            return 0.0

    def _log_epoch_feature_concentration(self, mode: str = "train"):
        """
        At epoch end, summarise feature concentration stats (L2 norms, cosine similarity, perplexity).
        """
        try:
            if mode == "train":
                stats_list = self._epoch_feature_stats_train
                tag = "Train"
            else:
                stats_list = self._epoch_feature_stats_val
                tag = "Val"

            if not stats_list:
                return

            # Aggregate stats across all batches
            l2_means = [s.get('l2_mean') for s in stats_list if 'l2_mean' in s]
            l2_mins = [s.get('l2_min') for s in stats_list if 'l2_min' in s]
            l2_maxs = [s.get('l2_max') for s in stats_list if 'l2_max' in s]
            cos_sim_means = [s.get('cos_sim_mean') for s in stats_list if 'cos_sim_mean' in s and not np.isnan(s.get('cos_sim_mean', np.nan))]
            cos_sim_mins = [s.get('cos_sim_min') for s in stats_list if 'cos_sim_min' in s and not np.isnan(s.get('cos_sim_min', np.nan))]
            cos_sim_maxs = [s.get('cos_sim_max') for s in stats_list if 'cos_sim_max' in s and not np.isnan(s.get('cos_sim_max', np.nan))]
            perplexities = [s.get('perplexity') for s in stats_list if 'perplexity' in s]
            used_codes_list = [s.get('used_codes') for s in stats_list if 'used_codes' in s]

            msg_parts = [f"[Feature Concentration {tag} Epoch {self.epoch+1}]"]
            if l2_means:
                msg_parts.append(f"L2(mean/min/max)=({np.mean(l2_means):.4f}/{np.min(l2_mins):.4f}/{np.max(l2_maxs):.4f})")
            if cos_sim_means:
                msg_parts.append(f"cos_sim(mean/min/max)=({np.mean(cos_sim_means):.4f}/{np.min(cos_sim_mins):.4f}/{np.max(cos_sim_maxs):.4f})")
            if used_codes_list:
                msg_parts.append(f"used_codes(mean/min/max)=({np.mean(used_codes_list):.1f}/{np.min(used_codes_list)}/{np.max(used_codes_list)})")
            if perplexities:
                msg_parts.append(f"perplexity(mean/min/max)=({np.mean(perplexities):.4f}/{np.min(perplexities):.4f}/{np.max(perplexities):.4f})")

            if len(msg_parts) > 1:
                self.logger.info(" | ".join(msg_parts))
        except Exception:
            pass

    def _log_epoch_gradient_norm(self):
        """
        At epoch end, summarise gradient norm statistics (train only).
        """
        try:
            if not self._epoch_grad_norms_train:
                return

            grad_norms = np.array(self._epoch_grad_norms_train)
            self.logger.info(
                f"[Gradient Norm Train Epoch {self.epoch+1}] mean={np.mean(grad_norms):.4f}, "
                f"min={np.min(grad_norms):.4f}, max={np.max(grad_norms):.4f}, "
                f"std={np.std(grad_norms):.4f} (clipped at 0.5)"
            )
            return np.mean(grad_norms)
        except Exception:
            return 0.0

    def metric_rmse_gen_csv(self):
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            metric_step={}
            for key in self.vars['surf_vars']:
                metric_step[key]=self.mean_metric_per_step_rmse[step][f"my_{self.args.testing_metric}"]['surf_vars'][key].item()/total_sample
            for key in self.vars['atmos_vars']:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"]=self.mean_metric_per_step_rmse[step][f"my_{self.args.testing_metric}"]['atmos_vars'][key][idx].item()/total_sample

            if self.args.log_flag == True and self.args.logging_mode == "test_in_file" :
                self.logger.info(f"Rollout {step} RMSE t2m =  {self.mean_metric_per_step_rmse[step][f'my_{self.args.testing_metric}']['surf_vars']['2t'].item()/total_sample}")
                self.logger.info(f"Rollout {step} RMSE u10 =  {self.mean_metric_per_step_rmse[step][f'my_{self.args.testing_metric}']['surf_vars']['10u'].item()/total_sample}")
                self.logger.info(f"Rollout {step} RMSE t850 =  {self.mean_metric_per_step_rmse[step][f'my_{self.args.testing_metric}']['atmos_vars']['t'][2].item()/total_sample}")
                self.logger.info(f"Rollout {step} RMSE z500 =  {self.mean_metric_per_step_rmse[step][f'my_{self.args.testing_metric}']['atmos_vars']['z'][5].item()/total_sample}")

            df[step+1]=metric_step
        df.to_csv(self.metric_file_name_rmse)
        self.logger.info(f"RMSE metrics are saved at {self.metric_file_name_rmse}")

    def metric_acc_gen_csv(self):
        """與 RMSE/MAE CSV 相同版面：列為變數、欄為 rollout step。"""
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            metric_step = {}
            acc_root = self.mean_metric_per_step_acc[step].get("my_acc", {})
            surf_acc = acc_root.get("surf_vars", {})
            atmos_acc = acc_root.get("atmos_vars", {})
            for key in self.vars_acc["surf_vars"]:
                if key not in surf_acc:
                    continue
                metric_step[key] = surf_acc[key].item() / total_sample
            for key in self.vars_acc["atmos_vars"]:
                if key not in atmos_acc:
                    continue
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"] = atmos_acc[key][idx].item() / total_sample
            df[step + 1] = metric_step
        df.to_csv(self.metric_file_name_acc)
        self.logger.info(f"ACC metrics are saved at {self.metric_file_name_acc}")

    def _ensure_clim_for_testing(self):
        if self._ds_clim_testing is not None:
            return self._ds_clim_testing
        uri = normalize_climatology_uri(self.args.acc_climatology_zarr)
        self.logger.info("載入 ACC 氣候態: %s", uri)
        self._ds_clim_testing = open_wb2_climatology(uri)
        return self._ds_clim_testing

    @staticmethod
    def _forecast_times_from_label_batch(raw_time, batch_size: int):
        def _one(t):
            if isinstance(t, bytes):
                t = t.decode()
            return datetime.strptime(str(t), "%Y%m%d%H")

        if isinstance(raw_time, (str, bytes)):
            times = [_one(raw_time)]
        else:
            times = [_one(t) for t in raw_time]
        if len(times) == batch_size:
            return times
        if len(times) == 1:
            return [times[0]] * batch_size
        raise ValueError(
            f"label 時間筆數 {len(times)} 與 batch_size {batch_size} 不一致"
        )

    def main_process(self):

        # Force CUDA reset before any operations
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            # Force reset CUDA context
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()

        gc.collect()

        # set random seeds
        self._set_seed()

        # Select Device
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            self.logger.info(f"Using GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} : {torch.cuda.get_device_name(0)}")
            self.logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            self.logger.info("Enabled TF32 acceleration")

        else:
            self.device = torch.device('cpu')
            self.logger.warning("CUDA not available, using CPU")

        cpu_cnt = os.cpu_count() or 10
        optim_workers = max(0, min(self.num_workers, max(1, cpu_cnt - 2)))
        use_persistent = bool(optim_workers > 0)
        prefetch = 2 if optim_workers > 0 else None

        if self.mode == "train":

            self.logger.info("Stage 2 Training")

            if self.args.count_time :
                start = time.perf_counter()

            self.model = self.make_model()
            self.model = self.model.to(self.device)

            self._init_global_context_provider()

            if self.args.count_time :
                end = time.perf_counter()
                print(f"make model: {end - start:.6f} 秒")


            # Merge LoRA from repo_1022 into backbone (baseline solidification)
            if self.args.count_time :
                start = time.perf_counter()
            self.load_aurora_ckpt_weight()
            if self.args.count_time :
                end = time.perf_counter()
                print(f"load ckpt: {end - start:.6f} 秒")

            if self.args.freeze_aurora == True and self.args.freeze_stage2 == False :
                self.merge_unload_lora(self.model)

            self.freeze_param_and_count()

            # Setup optimizer with trainable parameters (VQDConv + lambda_rd)
            self._setup_grouped_lr()

            # Dataset setup

            if self.args.count_time :
                start = time.perf_counter()


            if self.args.dataset == "era5":
                self.train_dataset = Raw_ERA5(split='train', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, dev=self.args.dev)
                self.val_dataset   = Raw_ERA5(split='val', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, dev=self.args.dev)

            elif self.args.dataset == "hrrr":

                self.train_dataset = HRRR(split='train', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, dataset_years = self.args.train_dataset_years)
                self.val_dataset   = HRRR(split='val', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, dataset_years = self.args.val_dataset_years)

            elif self.args.dataset == "hrrr_regrid":

                self.train_dataset = HRRR(split='train', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, zone=self.args.zone, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, whether_revert=False, crop_mode="1/16", whether_regrid=False, divergence_mode = args.divergence_mode, dataset_years = self.args.train_dataset_years)
                self.val_dataset   = HRRR(split='val', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, zone=self.args.zone, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, whether_revert=False, crop_mode="1/16", whether_regrid=False, divergence_mode = args.divergence_mode, dataset_years = self.args.val_dataset_years)

            if self.args.count_time :
                end = time.perf_counter()
                print(f"initialize Dataset: {end - start:.6f} 秒")

            # Dataloader dynamic optimization
            try:
                torch.multiprocessing.set_start_method('forkserver', force=True)
                tud.set_sharing_strategy('file_system')
            except Exception:
                pass



            self.train_loader  = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                pin_memory=True,
                num_workers=optim_workers,
                worker_init_fn=self.worker_init_fn,
                prefetch_factor=prefetch,
                drop_last=True,
                multiprocessing_context='forkserver' if optim_workers > 0 else None,
            )

            if self.args.no_testing == False :
                self.val_loader = DataLoader(
                    self.val_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    pin_memory=True,
                    num_workers=optim_workers,
                    prefetch_factor=prefetch,
                    drop_last=True,
                    multiprocessing_context='forkserver' if optim_workers > 0 else None,
                )

            if self.args.lr_drop :
                total_steps = len(self.train_loader) * self.epochs * 0.6
            else :
                total_steps = len(self.train_loader) * self.epochs

            self.scheduler = self._create_scheduler(self.optimizer, total_steps)

            if self.args.resume :
                checkpoint = torch.load(self.args.resume_checkpoint_path, weights_only=False, map_location='cpu')
                self.last_epoch = checkpoint.get('epoch', -1)
                checkpoint = checkpoint.get('scheduler_state_dict', checkpoint)
                self.scheduler.load_state_dict(checkpoint)



            self.logger.info(f"Using scheduler: {self.scheduler_type}")
            if self.scheduler_type == "cosine_warmup":
                self.logger.info(f"Warmup ratio: {self.warmup_ratio}")

            # Stage 2: RD-module alignment with weighted mixing
            # Use SmoothL1Loss directly for reconstruction loss (no VQ loss needed in Stage 2)
            # In RD architecture, Z_VQ should provide knowledge corrections, not collapse to zero.
            # The RD weighted mixing F = λ_RD·X + (1-λ_RD)·Z_VQ already provides strong supervision
            # through reconstruction loss, so we focus on minimizing reconstruction loss only.
            self.criterion = SmoothL1Loss()


            lambda_rd_value = None
            if hasattr(self.model, 'lambda_rd'):
                lambda_rd_tensor = self.model.lambda_rd
                if isinstance(lambda_rd_tensor, torch.Tensor):
                    lambda_rd_value = torch.sigmoid(lambda_rd_tensor.detach().reshape(())).item()

            self.logger.info("Stage 2 training: RD-module alignment with weighted mixing")
            if self.enable_lambda_generator:
                self.logger.info(f"RD mixing: F = sigmoid(lambda_rd)·X + (1-sigmoid(lambda_rd))·Z_VQ")
                self.logger.info(f"  - lambda_rd: Dynamic generation using conv generator (init={self.lambda_rd_init:.4f})")
            else:
                if lambda_rd_value is not None:
                    self.logger.info(f"RD mixing: F = sigmoid(lambda_rd)·X + (1-sigmoid(lambda_rd))·Z_VQ (lambda_rd={lambda_rd_value:.4f}, trainable, init={self.lambda_rd_init:.4f})")
                else:
                    self.logger.info(f"RD mixing: F = sigmoid(lambda_rd)·X + (1-sigmoid(lambda_rd))·Z_VQ (lambda_rd trainable, init={self.lambda_rd_init:.4f})")
            self.logger.info("Loss configuration: SmoothL1Loss (reconstruction loss only, no VQ loss)")
            # self.logger.info("Training focus: Minimize reconstruction loss to improve RMSE via RD-module weighted mixing")



            for epoch in range(self.epochs):
                if self.args.resume :
                    self.epoch = epoch + self.last_epoch + 1
                else :
                    self.epoch = epoch

                if self.args.only_val == False :
                    self.logger.info(f"Training Epoch {self.epoch+1} start")
                    self.train_epoch()
                    self.logger.info(f"Training Epoch {self.epoch+1} finished")
                    self.mean_training_losses.append(self.global_train_loss)
                    self.logger.info(f"train losses: {self.mean_training_losses}")
                    self.save_model_checkpoint()

                if self.args.no_testing == False :

                    self.logger.info(f"Validating Epoch {self.epoch+1} start")
                    self.valid_epoch()
                    self.logger.info(f"Validating Epoch {self.epoch+1} finished")
                    self.mean_validating_losses.append(self.global_val_loss)
                    self.logger.info(f"val losses: {self.mean_validating_losses}")

                if self.scheduler_type not in ["cosine_warmup", "warmup"]:
                    self.scheduler.step()

            print("Training Done.")

        else:
            # testing path: init model exactly like train (merge old lora -> attach fresh lora -> load final)
            self._init_model_for_testing()
            self._init_global_context_provider()
            self._init_global_forecaster()

            # build test loader

            if self.args.dataset == "era5":
                self.test_dataset = Raw_ERA5(split='test', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step)
            elif self.args.dataset == "hrrr":
                self.test_dataset  = HRRR(split='test', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, dataset_years = self.args.test_dataset_years)
            elif self.args.dataset == "hrrr_regrid":
                self.test_dataset  = HRRR(split='test', root=self.args.data_dir, leadtime=self.leadtime, step=self.rollout_step, zone=self.args.zone, dev=self.args.dev, use_month=self.args.use_month, patch_size=self.args.patch_size, whether_revert=False, crop_mode="1/16", whether_regrid=False, divergence_mode = args.divergence_mode, dataset_years = self.args.test_dataset_years)

            # default worker by fork
            self.test_loader = DataLoader(
                    self.test_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    pin_memory=True,
                    num_workers=optim_workers,
                    persistent_workers=use_persistent,
                    prefetch_factor=prefetch,
            )

            self.logger.info("start testing")
            self.test_epoch()
            self.logger.info("===testing complete===")
            self.metric_rmse_gen_csv()
            if not self.args.disable_testing_acc:
                self.metric_acc_gen_csv()

    def save_model_checkpoint(self):
        saved_model_name = os.path.join(self.saved_model_dir, f"{self.file_prefix}_{self.epoch+1}.pth")
        epoch = int(self.epoch)
        mean_training_losses = [float(loss) for loss in self.mean_training_losses]
        mean_validating_losses = [float(loss) for loss in self.mean_validating_losses]
        # Collect lambda_rd statistics for checkpoint (for analysis)
        lambda_rd_stats = {}
        try:
            if self.enable_lambda_generator:
                if self._epoch_lambda_rd_train:
                    lambda_rd_stats['train'] = {
                        'mean': float(np.mean(self._epoch_lambda_rd_train)),
                        'std': float(np.std(self._epoch_lambda_rd_train)),
                        'min': float(np.min(self._epoch_lambda_rd_train)),
                        'max': float(np.max(self._epoch_lambda_rd_train)),
                        'count': len(self._epoch_lambda_rd_train),
                    }
                if self._epoch_lambda_rd_val:
                    lambda_rd_stats['val'] = {
                        'mean': float(np.mean(self._epoch_lambda_rd_val)),
                        'std': float(np.std(self._epoch_lambda_rd_val)),
                        'min': float(np.min(self._epoch_lambda_rd_val)),
                        'max': float(np.max(self._epoch_lambda_rd_val)),
                        'count': len(self._epoch_lambda_rd_val),
                    }
            elif hasattr(self.model, 'lambda_rd') and isinstance(self.model.lambda_rd, torch.Tensor):
                lambda_rd_stats['fixed'] = {
                    'value': float(torch.sigmoid(self.model.lambda_rd.detach().reshape(())).item()),
                }
        except Exception:
            pass

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'epoch': epoch,
            'scheduler_state_dict': self.scheduler.state_dict(),
            'mean_training_losses': mean_training_losses,
            'mean_validating_losses': mean_validating_losses,
            'lambda_rd_stats': lambda_rd_stats,  # Add lambda_rd statistics for analysis
            'enable_lambda_generator': self.enable_lambda_generator,  # Record lambda_generator mode
        }
        torch.save(checkpoint, saved_model_name)
        self.logger.info(f"save model as {saved_model_name}")

    def prepare_aurora_data_pair(self, batch_input, batch_label):
        current_times = []
        predict_times = []
        for current_time in batch_input["time"]:
            current_times.append(datetime.strptime(current_time, '%Y%m%d%H'))
        for predict_time in batch_label[0]["time"]:
            predict_times.append(datetime.strptime(predict_time, '%Y%m%d%H'))

        static_vars = {k: batch_input["static_vars"][k][0] for k in self.vars["static_vars"]}
        lat = batch_input["lat"][0]
        lon = batch_input["lon"][0]
        self.atmos_levels = tuple(int(level) for level in batch_input["atmos_levels"][0])
        # print(f"self.atmos_levels = {self.atmos_levels}")
        # (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)

        input = Batch(
            surf_vars=batch_input["surf_vars"],
            static_vars=static_vars,
            atmos_vars=batch_input["atmos_vars"],
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=current_times,
                atmos_levels=self.atmos_levels,
            )
        ).to(self.device)

        label = Batch(
            surf_vars=batch_label[0]["surf_vars"],
            static_vars=static_vars,
            atmos_vars=batch_label[0]["atmos_vars"],
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=predict_times,
                atmos_levels=self.atmos_levels,
            )
        ).to(self.device)

        with torch.no_grad():
            label_norm = label.normalise(surf_stats=self.model.surf_stats)

        return input, label, label_norm

    def _init_global_context_provider(self):
        """Load the frozen Aurora Small encoder once for a global-context run."""
        if not self.args.global_info_input:
            return
        if self.args.global_era5_dir is None:
            raise ValueError("--global_era5_dir is required with --global_info_input.")
        self.logger.info("Loading frozen Aurora Small encoder for global ERA5 context")
        global_model = AuroraSmall(use_lora=False, autocast=True).to("cpu")
        global_model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False)
        self.global_context_provider = GlobalERA5Context(
            root=self.args.global_era5_dir,
            model=global_model,
            device=self.device,
            leadtime=self.leadtime,
        )
        self.logger.info(
            "Global context: frozen Aurora Small spatial latents -> compressed cross-attention "
            "(regional Q, global K/V)"
        )

    def _init_global_forecaster(self):
        """Initialise the independent official Aurora-Small blending forecast."""
        if not self.args.forecast_blending:
            return
        if not self.args.era5_path:
            raise ValueError("--era5_path is required with --forecast_blending.")
        if self.args.dataset != "hrrr_regrid" or self.args.zone != "central":
            raise ValueError("--forecast_blending requires --dataset hrrr_regrid --zone central.")
        self.logger.info("Loading official Aurora Small for ERA5 forecast blending")
        global_model = AuroraSmall(use_lora=False, autocast=True).to("cpu")
        global_model.load_checkpoint(
            "microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False
        )
        self.global_forecaster = GlobalERA5Forecaster(
            root=self.args.era5_path,
            model=global_model,
            device=self.device,
            leadtime=self.leadtime,
        )

    def _global_context_for(self, input_batch: Batch):
        if self.global_context_provider is None:
            return None
        return self.global_context_provider.from_times(input_batch.metadata.time)

    def make_loss_dict(self, pred, pred_low, label, label_norm, vq_loss, entropy_loss, batch_idx) :

        total_loss = 0
        loss_low_1_2 = 0.0
        loss_low_1_4 = 0.0
        div_loss = 0.0
        mae_loss = 0.0

        pred = pred.to(self.device)
        label_norm = label_norm.to(self.device)

        if self.args.finetune_mode != "mr_stage1" and self.args.finetune_mode != "mr_stage2":
            mae_loss = self.criterion(pred, label_norm)

            # print(f"mae loss: {mae_loss.item()}")
            total_loss += mae_loss

        if self.args.freeze_aurora != True and (self.args.multiresolution == "Only_Half" or self.args.multiresolution == "Half_Quarter" ):

            label_low_half = self.downsample_label(label_norm, self.args.dataset, scale=0.5) # downsample label for intermediate supervision
            label_low_half = label_low_half.to(self.device)
            pred_low[1] = pred_low[1].to(self.device)
            loss_low_1_2 = self.args.alpha_1_2 * self.criterion(pred_low[1], label_low_half)
            total_loss = total_loss + loss_low_1_2
            # print(f"loss_low_1_2: {loss_low_1_2.item()}")

        if self.args.freeze_aurora != True and (self.args.multiresolution == "Only_Quarter" or self.args.multiresolution == "Half_Quarter") :
            label_low_quarter = self.downsample_label(label_norm, self.args.dataset, scale=0.25) # downsample label for intermediate supervision
            label_low_quarter = label_low_quarter.to(self.device)
            pred_low[0] = pred_low[0].to(self.device)
            loss_low_1_4 = self.args.alpha_1_4 * self.criterion(pred_low[0], label_low_quarter) # intermediate supervision (only decoder stage 1 )
            total_loss = total_loss + loss_low_1_4
            # print(f"loss_low_1_4: {loss_low_1_4.item()}")

        ############# uv divergence loss ################
        if self.args.freeze_aurora != True and (self.args.divergence_mode == "horizontal" or self.args.divergence_mode == "vertical") :
            #Extract only the selected levels
            pred_unnorm = pred.unnormalise(surf_stats=dict())
            u_pred = pred_unnorm.atmos_vars["u"]
            v_pred = pred_unnorm.atmos_vars["v"]

            if self.args.divergence_mode == "horizontal" :
                w_pred = label.atmos_vars["w"] # dieractly use ground truth
            else :
                w_pred = pred_unnorm.atmos_vars["w"]  # We don't have w in Aurora output, so use label's

            if self.args.dataset == "ERA5" :
                dx = dy = 28_000  # ERA5 0.25° ≈ 28 km ###
            else :
                dx = dy = 3_000

            div_pred, horiz_div_avg, dwdp = self.divergence_3x3(u_pred, v_pred, dx, dy, self.selected_channel, w=w_pred)

            # u_gt = label.atmos_vars["u"]
            # v_gt = label.atmos_vars["v"]

            # div_pred_gt, horiz_div_avg_gt, dwdp_gt = self.divergence_3x3(u_gt, v_gt, dx, dy, self.selected_channel, w=w_pred)
            # div_pred_sum = div_pred_gt.mean(dim=(0, 3, 4), keepdim=True).view(-1)
            # horiz_div_avg_sum = horiz_div_avg_gt.mean(dim=(0, 3, 4), keepdim=True).view(-1)
            # dwdp_sum = dwdp_gt.mean(dim=(0, 3, 4), keepdim=True).view(-1)


            # if self.statistic_div == None :
            #     self.statistic_div = {
            #         "total_div": div_pred_sum,
            #         "horizontal_div": horiz_div_avg_sum,
            #         "vertical_div": dwdp_sum,
            #         "total_div_square": div_pred_sum ** 2,
            #         "horizontal_div_square": horiz_div_avg_sum ** 2,
            #         "vertical_div_square": dwdp_sum ** 2,
            #     }
            # else :
                # self.statistic_div = {
                #     "total_div": self.statistic_div["total_div"] +  div_pred_sum,
                #     "horizontal_div": self.statistic_div["horizontal_div"] + horiz_div_avg_sum,
                #     "vertical_div": self.statistic_div["vertical_div"] + dwdp_sum,
                #     "total_div_square": self.statistic_div["total_div_square"] + div_pred_sum ** 2,
                #     "horizontal_div_square": self.statistic_div["horizontal_div_square"] + horiz_div_avg_sum ** 2,
                #     "vertical_div_square": self.statistic_div["vertical_div_square"] + dwdp_sum ** 2,
                # }


            div_target = torch.full_like(div_pred, 0.0)

            # lambda_div = 8e4  # Adjust this if needed
            div_loss = self.args.alpha_divergence * F.l1_loss(div_pred, div_target)

            # print(f"div_loss: {div_loss.item()}")

            total_loss += div_loss


        if self.args.freeze_aurora == True and self.args.freeze_stage2 == False and self.args.used_entropy != "none" :
            # add entropy loss for VQ-DConv to avoid code collapse
            entropy_loss =  entropy_loss
            entropy_loss = self.args.alpha_entropy * entropy_loss
            total_loss = total_loss + entropy_loss
            # print(f"entropy loss: {entropy_loss.item()}")


        # print(f"total loss: {total_loss.item()}")

        # if self.args.freeze_aurora != True and (self.args.multiresolution == "Only_Half" or self.args.multiresolution == "Half_Quarter" ):
        #     print("percentage of loss_low_1_2 to mae_loss:", (loss_low_1_2.item()/total_loss.item())*100)

        # if self.args.freeze_aurora != True and (self.args.multiresolution == "Only_Quarter" or self.args.multiresolution == "Half_Quarter") :
        #     print("percentage of loss_low_1_4 to mae_loss:", (loss_low_1_4.item()/total_loss.item())*100)

        # if self.args.freeze_aurora != True and (self.args.divergence_mode == "horizontal" or self.args.divergence_mode == "vertical") :
        #     print("percentage of divergence loss to mae_loss:", (div_loss.item()/total_loss.item())*100)

        # if self.args.freeze_aurora == True and self.args.freeze_stage2 == False and self.args.cg_entropy_on :
        #     print("percentage of entropy loss to mae_loss:", (entropy_loss.item()/total_loss.item())*100)

        # Build loss_dict for logging compatibility
        loss_dict = {
            'reco_loss': mae_loss,
            'vq_loss': vq_loss,
            'total_loss' : total_loss,
            'loss_low_1_2': loss_low_1_2,
            'loss_low_1_4': loss_low_1_4,
            "loss_div": div_loss,
            "entropy_loss": entropy_loss,
        }

        # Check for negative losses (warnings only, not batch-level logging)
        try:
            reco_val = float(loss_dict.get('reco_loss', 0.0).item() if isinstance(loss_dict.get('reco_loss', 0.0), torch.Tensor) else loss_dict.get('reco_loss', 0.0))
            vq_val = float(loss_dict.get('vq_loss', 0.0).item() if isinstance(loss_dict.get('vq_loss', 0.0), torch.Tensor) else loss_dict.get('vq_loss', 0.0))
            if reco_val < 0:
                self.logger.warning(f"[Val Batch {batch_idx}] Negative reconstruction loss: {reco_val:.3f}")
            if vq_val < 0:
                self.logger.warning(f"[Val Batch {batch_idx}] Negative VQ loss: {vq_val:.3f}")
            if total_loss.item() < 0:
                self.logger.warning(f"[Val Batch {batch_idx}] Negative total loss: {total_loss.item():.3f}")
        except Exception:
            pass

        return loss_dict

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0

        # Aggregation stats (train)
        sum_vq_loss = 0.0
        sum_reco_loss = 0.0
        sum_1_2_loss = 0.0
        sum_1_4_loss = 0.0
        sum_div_loss = 0.0
        sum_entropy_loss = 0.0

        agg_count = 0

        # reset epoch-level statistics accumulators (train)
        self._epoch_code_usage_train = None
        self._epoch_feature_stats_train = []
        self._epoch_lambda_rd_train = []  # Collect lambda_rd values for analysis
        self._epoch_grad_norms_train = []

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        if self.args.count_time :
            start = time.perf_counter()

        for batch_idx, (train_input, train_label) in enumerate(tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, ncols=100)):

            # every 10 batch clean memory
            if batch_idx % 10 == 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

            # prepare aurora input pair set




            input, label, label_norm = self.prepare_aurora_data_pair(train_input, train_label)

            if self.args.count_time :
                end = time.perf_counter()
                print(f"prepare batch dataset: {end - start:.6f} 秒")

            # No gradient accumulation: reset grads every batch
            self.optimizer.zero_grad(set_to_none=True)

            # forward and record codebook usage

            if torch.cuda.is_available():
                with autocast():
                    # dummy = torch.ones(1, device=self.device, requires_grad=True)
                    # pred, pred_low, vq_loss, vq_stats = checkpoint(
                    #     lambda x, d: self.model.forward(x, leadtime=self.leadtime),
                    #     input,
                    #     dummy,
                    #     use_reentrant=False,
                    # ) # save gpu memory

                    if self.args.count_time :
                        start = time.perf_counter()

                    global_context = self._global_context_for(input)
                    pred, pred_low, vq_loss, vq_stats, entropy_loss = self.model.forward(
                        input, leadtime=self.leadtime, global_context=global_context
                    )
                    loss_dict = self.make_loss_dict(pred, pred_low, label, label_norm, vq_loss, entropy_loss, batch_idx)
                    # print(f"train check autocast model params : {next(self.model.parameters()).dtype}")
                    # print(f"train check autocast out : {pred.surf_vars['2t'].dtype}")

                    if self.args.count_time :
                        end = time.perf_counter()
                        print(f"forward and loss: {end - start:.6f} 秒")

            else: # CPU mode without autocast
                global_context = self._global_context_for(input)
                pred, pred_low, vq_loss, vq_stats, entropy_loss = self.model.forward(
                    input, leadtime=self.leadtime, global_context=global_context
                )
                loss_dict = self.make_loss_dict(pred, pred_low, label, label_norm, vq_loss, entropy_loss, batch_idx)

            # accumulate epoch-level code usage (train)
            self._update_epoch_code_usage(vq_stats, mode="train") #

            # Collect MAE-like SmoothL1 stats only for fair comparison
            # record loss
            with torch.no_grad():
                reco_loss_value = loss_dict.get('reco_loss', None)
                vq_loss_value = loss_dict.get('vq_loss', None)
                half_loss_value = loss_dict.get('loss_low_1_2', 0.0)
                quad_loss_value = loss_dict.get('loss_low_1_4', 0.0)
                div_loss_value = loss_dict.get('loss_div', 0.0)
                entropy_loss_value = loss_dict.get('entropy_loss', 0.0)

                if reco_loss_value is not None:
                    reco_val = float(reco_loss_value.item()) if hasattr(reco_loss_value, 'item') else float(reco_loss_value)
                    sum_reco_loss += reco_val
                else:
                    self.logger.warning(f"[Train Batch {batch_idx}] reco_loss missing; skip this batch aggregation")
                    continue

                if vq_loss_value is not None:
                    vq_val = float(vq_loss_value.item()) if hasattr(vq_loss_value, 'item') else float(vq_loss_value)
                    sum_vq_loss += vq_val

                half_val = float(half_loss_value.item()) if hasattr(half_loss_value, 'item') else float(half_loss_value)
                quad_val = float(quad_loss_value.item()) if hasattr(quad_loss_value, 'item') else float(quad_loss_value)
                div_val = float(div_loss_value.item()) if hasattr(div_loss_value, 'item') else float(div_loss_value)
                entropy_val = float(entropy_loss_value.item()) if hasattr(entropy_loss_value, 'item') else float(entropy_loss_value)


                sum_1_2_loss += half_val
                sum_1_4_loss += quad_val
                sum_div_loss += div_val
                sum_entropy_loss += entropy_val

                agg_count += 1





            # accumulate epoch-level lambda_rd statistics (train) - for dynamic lambda_generator analysis
            try:
                if isinstance(vq_stats, dict) and 'lambda_rd' in vq_stats:
                    lambda_rd_val = vq_stats['lambda_rd']
                    if lambda_rd_val is not None:
                        self._epoch_lambda_rd_train.append(float(lambda_rd_val))
            except Exception:
                pass

            # accumulate epoch-level feature concentration stats (train)
            try:
                feat_stats = self._compute_feature_concentration_stats(pred, vq_stats=vq_stats)
                if feat_stats is not None:
                    self._epoch_feature_stats_train.append(feat_stats)
            except Exception:
                pass




            # Backward pass (FP32)
            # Reduced gradient clipping for stability (0.5 instead of 1.0 to prevent Epoch 4-like jumps)
            # Monitor gradient norm before clipping

            if self.args.count_time :
                start = time.perf_counter()


            loss = loss_dict["total_loss"]
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            # clipping「之前」的 total gradient norm
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self._epoch_grad_norms_train.append(float(total_norm)) # accumulate epoch-level gradient norm (for epoch-end summary)
            # not include freeze parameters gradient

            if self.args.count_time :
                end = time.perf_counter()
                print(f"backward and step: {end - start:.6f} 秒")

            # Step-based schedulers
            if self.scheduler is not None and self.scheduler_type in ["cosine_warmup", "warmup"]:
                self.scheduler.step()



            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            del train_input, train_label, input, label_norm, pred, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

            if self.args.count_time :
                start = time.perf_counter()


        if num_batches > 0:
            self.global_train_loss = total_loss / num_batches
        else:
            self.global_train_loss = 0.0

        # Epoch coverage log disabled for fair comparison
        # self._coverage_finalize_epoch(log_flag=True)


        # Epoch-end summaries (train)
        usage_ratio = self._log_epoch_code_usage(mode="train")  #
        self._log_epoch_feature_concentration(mode="train") #
        mean_grad = self._log_epoch_gradient_norm() #


        # lambda_rd epoch snapshot (trainable fusion weight - dynamic or fixed)
        lambda_mean = 0.0
        lam = 0.0

        try:
            if self.enable_lambda_generator and hasattr(self.model, 'vq_dconv') and hasattr(self.model.vq_dconv, 'lambda_generator') and self.model.vq_dconv.lambda_generator is not None:
                # Dynamic lambda_generator: log statistics
                if self._epoch_lambda_rd_train:
                    lambda_mean = np.mean(self._epoch_lambda_rd_train)
                    lambda_std = np.std(self._epoch_lambda_rd_train)
                    lambda_min = np.min(self._epoch_lambda_rd_train)
                    lambda_max = np.max(self._epoch_lambda_rd_train)
                    self.logger.info(f"[Train Epoch {self.epoch+1}] lambda_rd (dynamic): mean={lambda_mean:.4f}, std={lambda_std:.4f}, min={lambda_min:.4f}, max={lambda_max:.4f}")
                else:
                    self.logger.info(f"[Train Epoch {self.epoch+1}] lambda_generator (dynamic) is active (no statistics collected)")
            elif hasattr(self.model, 'lambda_rd') and isinstance(self.model.lambda_rd, torch.Tensor):
                # Fixed lambda_rd
                lam = torch.sigmoid(self.model.lambda_rd.detach().reshape(())).item()
                self.logger.info(f"[Train Epoch {self.epoch+1}] sigmoid(lambda_rd)={lam:.4f}")
        except Exception:
            pass

        # Epoch end log
        if agg_count > 0:
            avg_mae = sum_reco_loss / agg_count if agg_count > 0 else float('nan')
            avg_vq = sum_vq_loss / agg_count if agg_count > 0 else float('nan')
            avg_half = sum_1_2_loss / agg_count if agg_count > 0 else float('nan')
            avg_quad = sum_1_4_loss / agg_count if agg_count > 0 else float('nan')
            avg_div = sum_div_loss / agg_count if agg_count > 0 else float('nan')
            avg_entropy = sum_entropy_loss / agg_count if agg_count > 0 else float('nan')
            avg_total = self.global_train_loss
            self.logger.info(
                f"[Train Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}"
            )

            # c = self.statistic_div["total_div"].size()[0]
            # print(f" c = {c}, type = {type(c)}")
            # for c_idx in range(c):
            #     total_div_mean = self.statistic_div["total_div"][c_idx] / agg_count
            #     total_div_std = self.statistic_div["total_div_square"][c_idx] / agg_count - total_div_mean ** 2
            #     horizontal_div_mean = self.statistic_div["horizontal_div"][c_idx] / agg_count
            #     horizontal_div_std = self.statistic_div["horizontal_div_square"][c_idx] / agg_count - horizontal_div_mean ** 2
            #     vertical_div_mean = self.statistic_div["vertical_div"][c_idx] / agg_count
            #     vertical_div_std = self.statistic_div["vertical_div_square"][c_idx] / agg_count - vertical_div_mean ** 2
            #     print(f"level {self.idx2real_pressurelevel[c_idx]} total_div mean = {total_div_mean} std = {total_div_std}")
            #     print(f"level {self.idx2real_pressurelevel[c_idx]} horizontal_div mean = {horizontal_div_mean} std = {horizontal_div_std}")
            #     print(f"level {self.idx2real_pressurelevel[c_idx]} vertical_div mean = {vertical_div_mean} std = {vertical_div_std}")
            # self.statistic_div = None

            # print(f"try {avg_entropy / self.args.alpha_entropy if self.args.alpha_entropy is not None and self.args.alpha_entropy != 0 else avg_entropy}")

            if self.args.dev != True:

                self.wandb.log({
                    "epoch": self.epoch,
                    "train/total_loss": avg_total,
                    "train/mae_loss": avg_mae,
                    "train/vq_loss": avg_vq,
                    "train/1_2_loss": avg_half,
                    "train/1_4_loss": avg_quad,
                    "train/div_loss": avg_div,
                    "train/lr": self.optimizer.param_groups[-1]["lr"],
                    "train/entropy_loss": avg_entropy / self.args.alpha_entropy if self.args.alpha_entropy is not None and self.args.alpha_entropy != 0 else avg_entropy,
                    "train/code_usage_ratio": usage_ratio,
                    "train/mean_grad_norm": mean_grad,
                    "train/lambda_generator_mean": lambda_mean,
                    "train/lambda_rd": lam,
                })



    def valid_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        sum_vq_loss = 0.0
        sum_reco_loss = 0.0
        agg_count = 0
        sum_1_2_loss = 0.0
        sum_1_4_loss = 0.0
        sum_div_loss = 0.0
        sum_entropy_loss = 0.0

        # reset epoch-level statistics accumulators (val)
        self._epoch_code_usage_val = None
        self._epoch_feature_stats_val = []
        self._epoch_lambda_rd_val = []  # Collect lambda_rd values for analysis

        # Reset epoch-level unique code tracker
        self._current_epoch_indices = set()

        model_for_val = self.make_model()

        if self.args.freeze_aurora == True and self.args.freeze_stage2 == False :
            self.merge_unload_lora(model_for_val)

        model_for_val.load_state_dict(self.model.state_dict(), strict=True)
        self.logger.info("Validation: model state successfully loaded for evaluation")
        self.merge_unload_lora(model_for_val)
        model_for_val.eval()
        model_for_val.to(self.device)

        with torch.no_grad():
            for batch_idx, (val_input, val_label) in enumerate(tqdm(self.val_loader, desc=f"Validating Epoch {self.epoch+1}", leave=False, ncols=100)):
                if batch_idx % 10 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()

                input, label, label_norm = self.prepare_aurora_data_pair(val_input, val_label)

                if torch.cuda.is_available():
                    with autocast():
                        global_context = self._global_context_for(input)
                        pred, pred_low, vq_loss, vq_stats, entropy_loss = model_for_val.forward(
                            input, leadtime=self.leadtime, global_context=global_context
                        )
                        loss_dict = self.make_loss_dict(pred, pred_low, label, label_norm, vq_loss, entropy_loss, batch_idx)
                        # print(f"test check autocast model params : {next(self.model.parameters()).dtype}")
                        # print(f"test check autocast out : {pred.surf_vars['2t'].dtype}")

                else: # CPU mode without autocast
                    global_context = self._global_context_for(input)
                    pred, pred_low, vq_loss, vq_stats, entropy_loss = model_for_val.forward(
                        input, leadtime=self.leadtime, global_context=global_context
                    )
                    loss_dict = self.make_loss_dict(pred, pred_low, label, label_norm, vq_loss, entropy_loss, batch_idx)

                loss = loss_dict["total_loss"]

                # gather SmoothL1
                with torch.no_grad():
                    reco_loss_value = loss_dict.get('reco_loss', None)
                    vq_loss_value = loss_dict.get('vq_loss', None)

                    half_loss_value = loss_dict.get('loss_low_1_2', 0.0)
                    quad_loss_value = loss_dict.get('loss_low_1_4', 0.0)
                    div_loss_value = loss_dict.get('loss_div', 0.0)
                    entropy_loss_value = loss_dict.get('entropy_loss', 0.0)


                    # Optional: if other supervision terms exist, aggregate them here
                    if reco_loss_value is not None:
                        reco_val = float(reco_loss_value.item()) if hasattr(reco_loss_value, 'item') else float(reco_loss_value)
                        sum_reco_loss += reco_val
                    else:
                        self.logger.warning(f"[Val Batch {batch_idx}] reco_loss missing; skip this batch aggregation")
                        continue

                    if vq_loss_value is not None:
                        vq_val = float(vq_loss_value.item()) if hasattr(vq_loss_value, 'item') else float(vq_loss_value)
                        sum_vq_loss += vq_val


                    half_val = float(half_loss_value.item()) if hasattr(half_loss_value, 'item') else float(half_loss_value)
                    quad_val = float(quad_loss_value.item()) if hasattr(quad_loss_value, 'item') else float(quad_loss_value)
                    div_val = float(div_loss_value.item()) if hasattr(div_loss_value, 'item') else float(div_loss_value)
                    entropy_val = float(entropy_loss_value.item()) if hasattr(entropy_loss_value, 'item') else float(entropy_loss_value)

                    sum_1_2_loss += half_val
                    sum_1_4_loss += quad_val
                    sum_div_loss += div_val
                    sum_entropy_loss += entropy_val
                    agg_count += 1


                # accumulate epoch-level code usage (val)
                self._update_epoch_code_usage(vq_stats, mode="val")

                # accumulate epoch-level feature concentration stats (val)
                try:
                    feat_stats = self._compute_feature_concentration_stats(pred, vq_stats=vq_stats)
                    if feat_stats is not None:
                        self._epoch_feature_stats_val.append(feat_stats)
                except Exception:
                    pass

                # accumulate epoch-level unique indices (for coverage tracking)
                try:
                    if isinstance(vq_stats, dict):
                        indices_tensor = None
                        for key in ['min_encoding_indices', 'indices', 'used_indices']:
                            if key in vq_stats and isinstance(vq_stats[key], torch.Tensor):
                                indices_tensor = vq_stats[key]
                                break
                        if indices_tensor is not None:
                            flat_list = indices_tensor.detach().to('cpu').reshape(-1).tolist()
                            self._current_epoch_indices.update(flat_list)
                except Exception:
                    pass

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

                # Epoch-end summaries (val)
        code_usage_ratio = self._log_epoch_code_usage(mode="val")
        self._log_epoch_feature_concentration(mode="val")


        # Epoch end log (SmoothL1)
        if agg_count > 0:
            avg_mae = sum_reco_loss / agg_count if agg_count > 0 else float('nan')
            avg_vq = sum_vq_loss / agg_count if agg_count > 0 else float('nan')
            avg_half = sum_1_2_loss / agg_count if agg_count > 0 else float('nan')
            avg_quad = sum_1_4_loss / agg_count if agg_count > 0 else float('nan')
            avg_div = sum_div_loss / agg_count if agg_count > 0 else float('nan')
            avg_entropy = sum_entropy_loss / agg_count if agg_count > 0 else float('nan')
            avg_total = self.global_val_loss
            self.logger.info(
                f"[Val Aggregate Epoch {self.epoch+1}] Total={avg_total:.4f}, VQ Loss={avg_vq:.4f}, Reco Loss={avg_mae:.4f}"
            )



        # lambda_rd epoch snapshot (val)
        lambda_mean = 0.0
        try:
            if self.enable_lambda_generator and self._epoch_lambda_rd_val:
                lambda_mean = np.mean(self._epoch_lambda_rd_val)
                lambda_std = np.std(self._epoch_lambda_rd_val)
                lambda_min = np.min(self._epoch_lambda_rd_val)
                lambda_max = np.max(self._epoch_lambda_rd_val)
                self.logger.info(f"[Val Epoch {self.epoch+1}] lambda_rd (dynamic): mean={lambda_mean:.4f}, std={lambda_std:.4f}, min={lambda_min:.4f}, max={lambda_max:.4f}")
        except Exception:
            pass

        # Epoch coverage summary (val)
        try:
            epoch_used = len(self._current_epoch_indices) if hasattr(self, '_current_epoch_indices') else 0
            if hasattr(model_for_val, 'vq_dconv') and hasattr(model_for_val.vq_dconv, 'atoms'):
                cb_size = int(model_for_val.vq_dconv.atoms)
            else:
                cb_size = int(self.codebook_size)
            epoch_pct = (epoch_used / max(1, cb_size)) * 100.0
            self.logger.info(
                f"[Val Coverage Epoch {self.epoch+1}] Unique codes (codebook usage)={epoch_used}/{cb_size} ({epoch_pct:.2f}%)"
            )
        except Exception:
            pass

        # print(f"try {avg_entropy / self.args.alpha_entropy if self.args.alpha_entropy is not None and self.args.alpha_entropy != 0 else avg_entropy}")


        if self.args.dev != True:
            self.wandb.log({
                "epoch": self.epoch,
                "val/total_loss": avg_total,
                "val/mae_loss": avg_mae,
                "val/vq_loss": avg_vq,
                "val/1_2_loss": avg_half,
                "val/1_4_loss": avg_quad,
                "val/div_loss": avg_div,
                "val/entropy_loss": avg_entropy / self.args.alpha_entropy if self.args.alpha_entropy is not None and self.args.alpha_entropy != 0 else avg_entropy,
                "val/code_usage_ratio": code_usage_ratio,
                "val/lambda_generator_mean": lambda_mean,
            })

    def test_epoch(self):
        # Model should already be loaded in main_process
        if not hasattr(self, 'model') or self.model is None:
            self.logger.error("Model not initialized for testing")
            return

        self.merge_unload_lora(self.model)

        self.model = self.model.to(self.device)
        self.model.eval()

        if self.testing_acc_enabled:
            try:
                self._ensure_clim_for_testing()
            except Exception as e:
                self.logger.error("無法載入氣候態，已停用 ACC 計算: %s", e, exc_info=True)
                self.testing_acc_enabled = False

        print(f"test show initial codebook")
        for name, param in self.model.named_parameters():
            if "vq_dconv.D" in name:
                mean = param.data.mean().item()
                std  = param.data.std(unbiased=False).item()
                print(f"{name:60s}  mean={mean:.6e}  std={std:.6e}")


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
                    with autocast():
                        preds = [pred for pred in rollout(
                            self.model,
                            input,
                            steps=self.rollout_step,
                            leadtime=self.leadtime,
                            batch_idx=batch_idx,
                            global_context_provider=self.global_context_provider,
                        )] #
                        # print(f"test check autocast model params : {next(self.model.parameters()).dtype}")
                        # print(f"test check autocast out : {preds[-1].dtype}")
                else:
                    # CPU mode without autocast
                    preds = [pred for pred in rollout(
                        self.model,
                        input,
                        steps=self.rollout_step,
                        leadtime=self.leadtime,
                        batch_idx=batch_idx,
                        global_context_provider=self.global_context_provider,
                    )]

                global_preds = None
                if self.global_forecaster is not None:
                    global_preds = self.global_forecaster.forecast(
                        tuple(current_times), self.rollout_step, labels
                    )

                # allocated = torch.cuda.memory_allocated() / 1024**2
                # reserved = torch.cuda.memory_reserved() / 1024**2
                # print(f"Batch {batch_idx}: allocated={allocated} MB, reserved={reserved} MB")

                for step in range(self.rollout_step):
                    if self.args.finetune_mode == "mr_stage1":
                        pred = preds[step][1][0]
                        pred = pred.unnormalise(surf_stats=self.model.surf_stats)
                        # do unnormalise in rollout.py
                        label = labels[step]
                        label = self.downsample_label(label, self.args.dataset, scale=0.25) # downsample label for intermediate supervision
                        print(f"test by mr_stage1")

                    elif self.args.finetune_mode == "mr_stage2":
                        pred = preds[step][1][1]
                        pred = pred.unnormalise(surf_stats=self.model.surf_stats)
                        # do unnormalise in rollout.py
                        label = labels[step]
                        label = self.downsample_label(label, self.args.dataset, scale=0.5) # downsample label for intermediate supervision
                        print(f"test by mr_stage2")
                    else :
                        pred = preds[step][0]
                        pred = pred.unnormalise(surf_stats=self.model.surf_stats)
                        # do unnormalise in rollout.py
                        label = labels[step]

                    if global_preds is not None:
                        pred = self.global_forecaster.blend(pred, global_preds[step])

                    step_metric_dict = {}

                    if self.args.testing_metric == "mae":
                        step_metric_dict.update(my_mae_val(pred, label, self.vars))
                    else :
                        step_metric_dict.update(my_rmse_val(pred, label, self.vars))

                    for i in step_metric_dict.keys():
                        if not self.mean_metric_per_step_rmse[step]:
                            self.mean_metric_per_step_rmse[step] = step_metric_dict
                        else:
                            for k in self.vars['surf_vars']:
                                val = step_metric_dict[i]['surf_vars'][k]
                                if torch.isnan(val).any() or torch.isinf(val).any():
                                    print(f"in step {step}, var {k} is NAN/Inf")
                                self.mean_metric_per_step_rmse[step][i]['surf_vars'][k] += step_metric_dict[i]['surf_vars'][k]

                            for k in self.vars['atmos_vars']:
                                val = step_metric_dict[i]['atmos_vars'][k]
                                if torch.isnan(val).any() or torch.isinf(val).any():
                                    print(f"in step {step}, var {k} is NAN/Inf")
                                self.mean_metric_per_step_rmse[step][i]['atmos_vars'][k] += step_metric_dict[i]['atmos_vars'][k]

                    if self.testing_acc_enabled and self._ds_clim_testing is not None:
                        try:
                            times_bs = self._forecast_times_from_label_batch(
                                test_labels[step]["time"], B
                            )
                            clim_batch = build_climatology_batch_for_acc(
                                label,
                                self._ds_clim_testing,
                                times_bs,
                                self.vars_acc,
                                self.device,
                            )
                            vars_eff = {
                                "surf_vars": [
                                    k for k in self.vars_acc["surf_vars"] if k in clim_batch.surf_vars
                                ],
                                "atmos_vars": [
                                    k for k in self.vars_acc["atmos_vars"] if k in clim_batch.atmos_vars
                                ],
                            }
                            if vars_eff["surf_vars"] or vars_eff["atmos_vars"]:
                                lat_acc = label.metadata.lat
                                step_acc_dict = my_acc_val(
                                    pred, label, clim_batch, vars_eff, lat_acc
                                )
                                j = "my_acc"
                                if not self.mean_metric_per_step_acc[step]:
                                    self.mean_metric_per_step_acc[step] = step_acc_dict
                                else:
                                    for k in vars_eff["surf_vars"]:
                                        v = step_acc_dict[j]["surf_vars"][k]
                                        if torch.isnan(v).any() or torch.isinf(v).any():
                                            print(f"ACC step {step} var {k} is NAN/Inf")
                                        self.mean_metric_per_step_acc[step][j]["surf_vars"][k] += v
                                    for k in vars_eff["atmos_vars"]:
                                        v = step_acc_dict[j]["atmos_vars"][k]
                                        if torch.isnan(v).any() or torch.isinf(v).any():
                                            print(f"ACC step {step} var {k} is NAN/Inf")
                                        self.mean_metric_per_step_acc[step][j]["atmos_vars"][k] += v
                        except Exception as e:
                            self.logger.warning("本 batch ACC 略過: %s", e)

                del test_input, test_labels, input, labels, preds
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()



    def downsample_label(self, label: Batch, selected_dataset:str, scale: float = 0.5) -> Batch: # scale 看要縮多小
        def resize_tensor(t: torch.Tensor, new_size, scale: float):
            """
            Resize tensor with anti-aliasing. Supports 3D, 4D, 5D tensors.
            Args:
                t: (B, C, H, W) [surface var] or (B, 1, D, H, W) [aero var]
                ex : [5, 1, 140, 180] and [5, 1, 13, 140, 180]
                scale: scaling factor
            Returns:
                torch.Tensor resized by scale, same device as input
            """

            t_np = t.cpu().numpy()
            shape = t_np.shape

            if t_np.ndim == 4:  # (B, T, H, W)
                B, C, H, W = shape
                new_H, new_W = new_size[scale]
                # new_H, new_W = int(H * scale), int(W * scale)
                t_resized = np.stack([
                    np.stack([resize(t_np[b, c], (new_H, new_W), anti_aliasing=True) for c in range(C)], axis=0)
                    for b in range(B)
                ])
            elif t_np.ndim == 5: # (B, T, C, H, W)
                B, C, D, H, W = shape
                new_H, new_W = new_size[scale]
                # new_H, new_W = int(H * scale), int(W * scale)
                t_resized = np.stack([
                    np.stack([
                        resize(t_np[b, c, d], (new_H, new_W), anti_aliasing=True)
                        for d in range(D)
                    ], axis=0)
                    for b in range(B) for c in range(C)
                ])
                t_resized = t_resized.reshape(B, C, D, new_H, new_W)
            else:
                raise ValueError(f"Unexpected tensor shape {shape}")

            # print(f"in downsample_label, H = {H}, W = {W}")
            # print(f"in downsample_label, new_H = {new_H}, new_W = {new_W}")

            return torch.from_numpy(t_resized).to(t.device).float()

        regrid_hrrr_new_size = {
            0.25 : [68, 116], # need to check the size
            0.5 : [136, 228], # need to check the size
        }# 66, 112 (6) # 33, 56 (136, 228)

        hrrr_new_size = {
            0.25 : [132, 224], # need to check the size
            0.5 : [264, 448], # need to check the size
        }# 66, 112 (264, 448) # 33, 56 (132, 224)

        era5_new_size = {
            0.25 : [36, 48], # H, W
            0.5 : [72, 92],
        }

        era5_us_new_size = {
            0.25 : [28, 56], # H, W
            0.5 : [56, 108],
        }

        if scale != 0.25 and scale != 0.5 :
            raise "Invalid scale"

        if selected_dataset == "hrrr":
            new_size = hrrr_new_size
        elif selected_dataset == "hrrr_regrid":
            new_size = regrid_hrrr_new_size
        else :
            new_size = era5_us_new_size

        # print(f"scale = {scale}")
        # Downsample surface vars
        surf_vars_low = {k: resize_tensor(v, new_size, scale) for k, v in label.surf_vars.items()}
        # Downsample atmospheric vars
        # print(f"atmos vars")
        atmos_vars_low = {k: resize_tensor(v, new_size, scale) for k, v in label.atmos_vars.items()}

        # MAE only calculates over surf and atmos vars, so others are kept the same for now
        return Batch(
            surf_vars=surf_vars_low,
            static_vars=label.static_vars, # we are not using it, so it didnt need downsamples
            atmos_vars=atmos_vars_low,
            metadata=label.metadata,
        )

    def divergence_3x3(self, u, v, dx, dy, pressure_levels, w = None):
        """
        Compute smoothed divergence over a 3x3 area using central difference.
        Args:
            u, v: tensors of shape (B, T, C, H, W)
            dx, dy: spatial resolution in meters
        Returns:
            divergence: tensor of shape (B, T, C, H-2, W-2)
        """
        # Apply average pooling over spatial dims (H, W), .view(-1) automatically infers the size
        # (B, T, C, H, W) -> (B*T*C, 1, H, W)
        # u_avg = F.avg_pool2d(u.reshape(-1, 1, u.size(-2), u.size(-1)), kernel_size=5, stride=1, padding=2)
        # v_avg = F.avg_pool2d(v.reshape(-1, 1, v.size(-2), v.size(-1)), kernel_size=5, stride=1, padding=2)

        # # Reshape back to original dimensions
        # u_avg = u_avg.view_as(u)
        # v_avg = v_avg.view_as(v)

        u_avg = u # not average pooling
        v_avg = v

        # Central difference for ∂u/∂x = u(x+1) - u(x-1) / 2x
        dudx = (u_avg[..., pressure_levels, :, 2:] - u_avg[..., pressure_levels, :, :-2]) / (2 * dx)  # → shape: (B, T, C, H, W-2)

        # Central difference for ∂v/∂y
        dvdy = (v_avg[..., pressure_levels, 2:, :] - v_avg[..., pressure_levels, :-2, :]) / (2 * dy)  # → shape: (B, T, C, H-2, W)

        # Align shapes
        dudx = dudx[..., 1:-1, :]  # remove top and bottom from W dim → shape (B, T, C, H-2, W-2)
        dvdy = dvdy[..., :, 1:-1]  # remove left and right from H dim → shape (B, T, C, H-2, W-2)



        # Average horizontal divergence across adjacent levels → (C-1)
        # between level
        horiz_div = dudx + dvdy  # → final shape: (B, T, C, H-2, W-2)
        horiz_div_avg = 0.5 * (horiz_div[:, :, :-1, :, :] + horiz_div[:, :, 1:, :, :])  # (B, T, C-1, H-2, W-2)

        # on level
        # horiz_div_avg = dudx[:, :, 1:-1, :, :] + dvdy[:, :, 1:-1, :, :]

        # Vertical divergence ∂ω/∂p
        # Compute Δp: (C-1,) → same broadcastable shape as ∂ω/∂p
        real_pressure_levels = [real_p for idx, real_p in enumerate(self.idx2real_pressurelevel) if idx in pressure_levels]
        # print(f"real_pressure_levels = {real_pressure_levels}")
        # print(f"w.shape = {w.shape}")
        # print(f"w.dtype = {w.dtype}")
        w = w[:, : , pressure_levels, :, :]
        pressure_levels = torch.tensor(real_pressure_levels, device=u.device, dtype=torch.float32)  # (C,)
        pressure_levels = pressure_levels*100 # Convert hPa to Pa
        # print(f"pressure_levels = {pressure_levels}")

        # between level
        delta_p = pressure_levels[1:] - pressure_levels[:-1]  # (C-1,), should be negative

        # on level
        # delta_p = pressure_levels[2:] - pressure_levels[:-2]  # (C-2,), should be negative


        # Central difference ∂ω/∂p: (C-1)



        # print(f"w.shape = {w.shape}")
        # print(f"delta_p.shape = {delta_p.view(1, 1, -1, 1, 1).shape}")

        # between level
        dwdp = (w[:, :, 1:, 1:-1, 1:-1] - w[:, :, :-1, 1:-1, 1:-1]) / delta_p.view(1, 1, -1, 1, 1)

        # on level
        # dwdp = (w[:, :, 2:, 1:-1, 1:-1] - w[:, :, :-2, 1:-1, 1:-1]) / delta_p.view(1, 1, -1, 1, 1)

        # Total divergence
        total_div = horiz_div_avg + dwdp  # shape: (B, T, C-1, H-2, W-2)
        # print(f'horiz:{horiz_div_avg.abs().mean()}, dwdp:{dwdp.abs().mean()}')
        return total_div, horiz_div_avg, dwdp




if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # training stratagy
    parser.add_argument('--mode', type=str, choices=['train', 'testing'], required=True)
    parser.add_argument('--no_testing', action='store_true', help='only training, no testing')
    parser.add_argument('--only_val', action='store_true', help='only training, no testing')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1) # avoid ooM
    parser.add_argument('--logging_mode', type = str) # "test_in_file"
    parser.add_argument('--count_time', action='store_true')
    parser.add_argument('--log_flag', action='store_true')
    parser.add_argument('--freeze_aurora', action='store_true')
    parser.add_argument('--freeze_stage2', action='store_true')
    parser.add_argument('--count_params', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume_checkpoint_path', type = str, default = None, help='resume ckpt root (the path needs to .pth)')
    parser.add_argument('--zone', choices=['central','west','east'], type = str, required=True) # "test_in_file"

    # testing stratagy
    parser.add_argument('--zero_shot', action='store_true', help='Use zero shot model')
    parser.add_argument('--test_checkpoint_path', type = str, default = None, help='optional for only_test mode (the path needs to .pth) (will use official model if not provided)')
    parser.add_argument('--testing_metric', type = str, choices=['rmse', 'mae'], default = "rmse", help='mae or rmse')
    parser.add_argument('--record_coefficient_distribution', action='store_true', help='Use zero shot model')
    parser.add_argument('--record_atoms_choice', action='store_true', help='Use zero shot model')

    parser.add_argument(
        '--disable_testing_acc',
        action='store_true',
        help='testing 時不計算 ACC、不載入氣候態',
    )
    parser.add_argument(
        '--acc_climatology_zarr',
        type=str,
        default=DEFAULT_ACC_CLIMATOLOGY_ZARR,
        help='ACC 用氣候態 Zarr：本機預裁切路徑或 gs:// WeatherBench2 全球 zarr',
    )

    # paths
    parser.add_argument('--root_dir', type = str, help = "root dir path of the dataset", required=True)
    parser.add_argument('--data_dir', type = str, help = "root dir path of the dataset", required=True)
    parser.add_argument('--file_prefix', type=str, required=True, help='Name of the model') #
    parser.add_argument('--global_info_input', action='store_true', help='Fuse frozen Aurora Small global ERA5 latents into the local encoder input.')
    parser.add_argument('--global_era5_dir', type=str, default=None, help='Root of global ERA5 files; required with --global_info_input.')
    parser.add_argument('--era5_path', type=str, default=None, help='Global ERA5 root used by --forecast_blending.')
    parser.add_argument('--forecast_blending', action='store_true', help='Blend local Central HRRR and official Aurora-Small ERA5 forecasts.')

    # hyperparameters
    parser.add_argument('--leadtime', type = int, help = "time interval between input[previous, current]", required=True)
    parser.add_argument('--rollout_step', type = int, required=True)
    parser.add_argument('--lr', type = float, required=True, default=1e-4)
    parser.add_argument('--batch_size', type = int, default="16")
    parser.add_argument('--epochs', type = int, default=5)
    parser.add_argument('--weight_decay', type = float, default=5e-2)
    parser.add_argument('--r', type = int, default=None) # rank
    parser.add_argument('--lora_alpha', type = int, default=None)
    parser.add_argument('--scheduler_type', type = str, choices=['cosine', 'cosine_warmup', 'warmup', 'step', 'exponential'], default='cosine_warmup',)
    parser.add_argument('--warmup_ratio', type = float, default=0.1)
    parser.add_argument('--lr_drop', action='store_true')
    parser.add_argument('--cg_no_wd', action='store_true')

    # codebook settings
    parser.add_argument('--codebook_path', type=str, default=None)
    parser.add_argument('--codebook_size', type=int, default=512)
    parser.add_argument('--lambda_rd_init', type=float, default=0.8)
    parser.add_argument('--enable_lambda_generator', action='store_true')
    parser.add_argument('--used_entropy', type=str, choices=["l1", "entropy", "none"])
    parser.add_argument('--alpha_entropy', type=float, help='Entropy weight')
    parser.add_argument('--where_code', type=str, default="backbone_decoder")
    parser.add_argument('--use_zvq_project_layer', action='store_true')
    parser.add_argument('--zvq_project_layer_lr', type=float, default=1e-4)
    parser.add_argument('--lambda_rd_lr', type=float, default=5e-5)

    # Aurora Model setting
    parser.add_argument('--peft_method', type = str, choices=['lora_slight', 'lora_strdec', 'lora_updec', 'dora'],default=None)
    parser.add_argument('--lora_checkpoint_path', type=str, default=None)
    parser.add_argument('--finetune_mode', type=str, choices=["full_finetune", "lora_finetune", "samescale_ed", "samescale_d", "mr_stage1", "mr_stage2", "mr_stage3"] ,required=True, help='Name of the model')
    parser.add_argument('--aurora_model', type=str, choices=["small", "big", "highres"] ,required=True, help='Type of the model')
    parser.add_argument('--patch_size', type = int, default=4)

    # Dataset
    parser.add_argument('--dataset', type=str, required=True, choices=['era5', 'hrrr', 'hrrr_regrid'], help='Select Dataset')
    parser.add_argument('--crop_mode', type=str, choices=['1/4', '1/9', '1/16'], default="1/4", help='Select Dataset')
    parser.add_argument('--dev', action='store_true', help='Use dev dataset')
    parser.add_argument('--use_month', action='store_true', help='Use yyyymm')
    parser.add_argument('--num_workers', type = int, default=8)
    parser.add_argument('--use_math_sdp', action='store_true', help='Use dev dataset')
    parser.add_argument('--train_dataset_years', required=True, nargs='+', type=str, help='List of years, e.g. --years 2021 2022 2023 / 202101 202102 202103')
    parser.add_argument('--val_dataset_years', required=True, nargs='+', type=str, help='List of years, e.g. --years 2021 2022 2023 / 202101 202102 202103')
    parser.add_argument('--test_dataset_years', required=True, nargs='+', type=str, help='List of years, e.g. --years 2021 2022 2023 / 202101 202102 202103')


    # Multiresolution setting
    parser.add_argument('--multiresolution', type=str, required=True, choices=['None', 'Only_Half', 'Only_Quarter', "Half_Quarter"], help='Multiresolution Loss')
    parser.add_argument('--alpha_1_2', type=float, help='Multiresolution 1/2 weight')
    parser.add_argument('--alpha_1_4', type=float, help='Multiresolution 1/4 weight')
    parser.add_argument('--not_share_decoder', action='store_true', help='Use yyyymm')

    # Divergence setting
    parser.add_argument('--divergence_mode', type=str, choices=["horizontal", "vertical", "none", "check_gt"] ,required=True, help='divergence loss mode')
    parser.add_argument('--alpha_divergence', type=float, help='Divergence Loss weight')
    parser.add_argument('--div_channel', nargs='+', type=int, help='List of div channel, e.g. --div_channel 0 1 2 3 4 ')

    args = parser.parse_args()
    args.acc_climatology_zarr = normalize_climatology_uri(args.acc_climatology_zarr)

    if args.use_math_sdp :
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    trainer = Aurora_trainer(args)

    trainer.main_process()

    print("All Done.")
