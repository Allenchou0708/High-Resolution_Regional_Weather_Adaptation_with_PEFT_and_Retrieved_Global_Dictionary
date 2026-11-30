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
# Use new torch.amp.GradScaler API (backward compatible)
try:
    from torch.amp import GradScaler
    _use_new_gradscaler = True
except ImportError:
    from torch.cuda.amp import GradScaler
    _use_new_gradscaler = False
import torch.utils.data as tud
from skimage.transform import resize

import pandas as pd
os.environ.setdefault("BITSANDBYTES_NOWELCOME", "1")
import warnings
warnings.filterwarnings("ignore", message=".*bitsandbytes.*")
warnings.filterwarnings("ignore", message=".*GPU support.*")

import types
try:
    from triton.ops import matmul_perf_model
except (ImportError, ModuleNotFoundError):
    matmul_perf_model = None

# Fix compatibility issues between PyTorch and transformers
# Handle missing attribute issues of torch._C.Tag (compatibility issue between PyTorch 2.2.x and transformers 4.46.x)
try:
    import torch._C
    if hasattr(torch._C, 'Tag'):
        Tag = torch._C.Tag
        # List of attributes that need to be fixed
        required_attrs = [
            'needs_exact_strides',
            'needs_contiguous_strides',
            'needs_fixed_stride_order',
            'flexible_layout'
        ]
        # Try to add default values for each missing attribute
        for attr_name in required_attrs:
            if not hasattr(Tag, attr_name):
                try:
                    setattr(Tag, attr_name, False)
                except (TypeError, AttributeError):
                    try:
                        # Use closures to create independent properties for each attribute
                        def make_property():
                            return property(lambda self: False)
                        setattr(Tag, attr_name, make_property())
                    except (TypeError, AttributeError):
                        pass
except Exception:
    pass

# Import peft
try:
    from peft import LoraConfig, get_peft_model
except (AttributeError, ImportError, RuntimeError, ModuleNotFoundError) as e:
    raise RuntimeError(f"Failed to import peft: {e}") from e
from aurora.model.aurora import Aurora, AuroraSmall
from aurora import rollout
from aurora.batch import Batch, Metadata
from aurora.utils.loss import MAE, SmoothL1Loss, WeightedL1Loss
from aurora.utils.metrics import my_rmse_val, lat_weighted_rmse, lat_weighted_acc
from dataset import Global_ERA5, Global_ERA5_month, East_Asia_ERA5, Raw_ERA5
# from climatology_loader import ClimatologyLoader
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"

import gc
import torch
gc.collect()
torch.cuda.empty_cache()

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
    def __init__(self, train_split, leadtime, peft_config=None, checkpoint_path=None, root_dir=None, mode=None, rollout_step=None, epochs=None, file_prefix=None, scheduler_type="cosine", warmup_ratio=None, batch_size=None, num_workers=None, weight_decay=None, climatology_path=None, regional_crop=None):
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
        self.weight_decay = weight_decay
        self.climatology_path = climatology_path
        self.regional_crop = regional_crop  # For regional evaluation: {'lat_slice': slice(...), 'lon_slice': slice(...)}

        self.use_full_finetune = (peft_config is None)

        self.root_dir = root_dir
        self.log_dir = f"{self.root_dir}/logs"
        self.saved_model_dir = f"{self.root_dir}/weights"
        self.metric_dir = f"{self.root_dir}/metrics"
        self.checkpoint_path = checkpoint_path
        if mode != "only_test" :
            self.file_prefix = file_prefix
        elif mode == "only_test":
            if not checkpoint_path:
                self.file_prefix = f"inference_offcial"
            else:
                model_name = checkpoint_path.split("/")[-1][:-4]
                self.file_prefix = f"inference_{model_name}" # name of the checkpoint model

        self.log_file_name = os.path.join(self.log_dir, f"{self.file_prefix}.log")
        self.metric_file_name_rmse = os.path.join(self.metric_dir, f"{self.file_prefix}_rmse.csv")
        self.metric_file_name_lat_weighted_rmse = os.path.join(self.metric_dir, f"{self.file_prefix}_lat_weighted_rmse.csv")
        self.metric_file_name_acc = os.path.join(self.metric_dir, f"{self.file_prefix}_acc.csv")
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
        self.mean_metric_per_step_lat_weighted_rmse = [{} for _ in range(self.rollout_step)]
        self.mean_metric_per_step_acc = [{} for _ in range(self.rollout_step)]
        self.climatology_loader = None

        # if self.climatology_path and os.path.exists(self.climatology_path):
        #     try:
        #         self.climatology_loader = ClimatologyLoader(self.climatology_path)
        #         print(f"Loading daily climatology: {self.climatology_path}")
        #     except Exception as e:
        #         print(f"Error: {e}")
        # else:
        #     print("Using simple climatology ...")

        # Use new API to avoid FutureWarning
        if _use_new_gradscaler:
            self.scaler = GradScaler('cuda')
        else:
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
        if self.mode == "only_test":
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
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def load_model_full_finetune(self, log_flag, load_optimizer_state=False, load_weights=True):
        if self.mode == "only_test":
            if log_flag: self.logger.info("Initializing Aurora model for inference.")
        else:
            if log_flag: self.logger.info("Initializing Aurora model for full fine-tuning.")

        self.model = AuroraSmall(
            use_lora=False,  # Model was not fine-tuned.
            autocast=True,
        )

        # load model weights (only if load_weights=True)
        if load_weights and self.checkpoint_path and os.path.exists(self.checkpoint_path):
            if log_flag: self.logger.info(f"Loading weights from base model: {self.checkpoint_path}")
            if log_flag: self.logger.info("This may take a few minutes for large checkpoint files...")

            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if log_flag: self.logger.info("Successfully loaded base model weights with strict=False.")
        elif not load_weights:
            if log_flag: self.logger.info("Skipping weight loading (model initialization only)")
        else:
            if log_flag: self.logger.warning("No base model checkpoint provided or path not found. Training from official pre-trained weights.")
            self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        if self.mode == "only_test":
            if log_flag: self.logger.info("Setting up model for inference")
        else:
            if log_flag: self.logger.info("Setting up model for full fine-tuning (all parameters trainable)")

        self.model.configure_activation_checkpointing()

        if self.mode != "only_test":
            self._count_params(log_flag)

        # Note: Optimizer/scheduler state loading is now handled in load_checkpoint_model
        # This method only handles model architecture initialization

    def load_model_peft(self, log_flag, load_optimizer_state=False):
        if log_flag: self.logger.info("Initializing Aurora model for fine-tuning.")
        self.model = AuroraSmall(
            use_lora=False,  # Model was not fine-tuned.
            autocast=True,
        )

        # Initialize base weights
        if self.checkpoint_path and os.path.exists(self.checkpoint_path) and self.mode != "only_test":
            # Prefer user-provided checkpoint as initialization when available (only for training)
            if log_flag: self.logger.info(f"Loading initial weights from checkpoint for PEFT: {self.checkpoint_path}")
            try:
                checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location='cpu')
                if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
                    raise ValueError("Invalid checkpoint: expected dict with key 'model_state_dict'")
                # strict=False to tolerate LoRA keys in checkpoint or missing fresh LoRA layers
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                if log_flag: self.logger.info("Successfully loaded initial weights from checkpoint with strict=False.")
            except Exception as e:
                self.logger.warning(f"Failed to load provided checkpoint for PEFT init ({e}). Falling back to official pretrained weights.")
                if log_flag: self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")
        else:
            # Fall back to official pretrained weights
            if log_flag: self.logger.info("Loading official pretrained weights for PEFT init.")
            if log_flag: self.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

        # Now add new LoRA layer for current task
        if self.mode != "only_test":
            if log_flag: self.logger.info(f"Applying new LoRA with r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
            try:
                self.model = get_peft_model(self.model, self.peft_config)
            except (ImportError, ModuleNotFoundError, AttributeError) as e:
                if log_flag:
                    self.logger.error(f"Failed to create LoRA layer: {e}")
                raise RuntimeError(f"PEFT LoRA initialization failed: {e}") from e
            if log_flag: self.logger.info("New LoRA layer initialized for current task fine-tuning")
        else:
            if log_flag: self.logger.info("Skipping LoRA layer initialization for inference mode")

        self.model.configure_activation_checkpointing()

        if self.mode != "only_test":
            self._count_params(log_flag)

        # Note: Optimizer/scheduler state loading is now handled in load_checkpoint_model
        # This method only handles model architecture initialization

    def load_checkpoint_model(self, log_flag):
        if self.mode == "only_test" and not self.checkpoint_path:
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

            # Debug: Check what's in the checkpoint
            if log_flag: self.logger.info(f"Checkpoint keys: {list(checkpoint.keys())}")

            # Always use command line parameters to create LoRA layer for inference
            if self.mode == "only_test" and not self.use_full_finetune:
                if log_flag: self.logger.info(f"Creating LoRA layer with command line parameters: r={self.peft_config.r}, alpha={self.peft_config.lora_alpha}")
                try:
                    self.model = get_peft_model(self.model, self.peft_config)
                except (ImportError, ModuleNotFoundError, AttributeError) as e:
                    if log_flag:
                        self.logger.error(f"Failed to create LoRA layer: {e}")
                    raise RuntimeError(f"PEFT LoRA initialization failed: {e}") from e
                if log_flag: self.logger.info("LoRA layer created successfully")

            # Now load the weights AFTER applying LoRA layer
            if self.mode == "only_test":
                if log_flag: self.logger.info("Loading checkpoint weights with strict=False")
                missing_keys, unexpected_keys = self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                if log_flag: self.logger.info(f"Missing keys: {len(missing_keys)}, Unexpected keys: {len(unexpected_keys)}")
                if missing_keys and log_flag: self.logger.warning(f"Missing keys: {missing_keys[:5]}...")  # Show first 5
                if unexpected_keys and log_flag: self.logger.warning(f"Unexpected keys: {unexpected_keys[:5]}...")  # Show first 5

                # Check if weight loading was successful
                if len(missing_keys) > 100:  # If too many missing keys, weight loading likely failed
                    if log_flag: self.logger.error(f"Too many missing keys ({len(missing_keys)}), weight loading may have failed!")
                    if log_flag: self.logger.error("This may indicate LoRA layer mismatch or corrupted checkpoint")
            elif self.use_full_finetune:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)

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

            # Debug: Check if weights were loaded correctly
            if log_flag and self.mode == "only_test":
                # Check LoRA parameters specifically
                lora_params = [(name, param) for name, param in self.model.named_parameters() if 'lora' in name.lower()]
                if lora_params:
                    sample_lora = lora_params[0][1]
                    if log_flag: self.logger.info(f"Sample LoRA parameter: {lora_params[0][0]}, shape: {sample_lora.shape}, mean: {sample_lora.mean().item():.6f}, std: {sample_lora.std().item():.6f}")
                else:
                    if log_flag: self.logger.warning("No LoRA parameters found!")

                # Check total parameters
                total_params = sum(p.numel() for p in self.model.parameters())
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                if log_flag: self.logger.info(f"Total parameters: {total_params}, Trainable: {trainable_params}")

        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}")
            raise

    def _count_params(self, log_flag):
        total_param = 0
        trainable_param = 0
        nontrainable_param = 0
        for _, param in self.model.named_parameters():
            total_param += param.numel()
            if param.requires_grad:
                trainable_param += param.numel()
            else:
                nontrainable_param += param.numel()
        percent = round(trainable_param*100/total_param, 4)

        if log_flag: self.logger.info(f"total_param: {str(total_param)}")
        if log_flag: self.logger.info(f"trainable_param(%): {str(percent)}")

    def _metric_rmse(self, log_flag):
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            # Check if metrics were calculated for this step
            if not self.mean_metric_per_step_rmse[step] or "my_rmse" not in self.mean_metric_per_step_rmse[step]:
                if log_flag: self.logger.warning(f"No RMSE metrics found for step {step+1}. Skipping...")
                continue
            metric_step={}
            for key in self.vars['surf_vars']:
                metric_step[key]=self.mean_metric_per_step_rmse[step]["my_rmse"]['surf_vars'][key].item()/total_sample
            for key in self.vars['atmos_vars']:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"]=self.mean_metric_per_step_rmse[step]["my_rmse"]['atmos_vars'][key][idx].item()/total_sample
            df[step+1]=metric_step
        if not df.empty:
            df.to_csv(self.metric_file_name_rmse)
            if log_flag: self.logger.info(f"RMSE metrics are saved at {self.metric_file_name_rmse}")
        else:
            if log_flag: self.logger.error("No RMSE metrics to save. Check if test data was processed correctly.")

    def _metric_lat_weighted_rmse(self, log_flag):
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            metric_step={}
            for key in self.vars['surf_vars']:
                metric_step[key]=self.mean_metric_per_step_lat_weighted_rmse[step]["lat_weighted_rmse"]['surf_vars'][key].item()/total_sample
            for key in self.vars['atmos_vars']:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"]=self.mean_metric_per_step_lat_weighted_rmse[step]["lat_weighted_rmse"]['atmos_vars'][key][idx].item()/total_sample
            df[step+1]=metric_step
        df.to_csv(self.metric_file_name_lat_weighted_rmse)
        if log_flag: self.logger.info(f"Latitude-weighted RMSE metrics are saved at {self.metric_file_name_lat_weighted_rmse}")

    def _metric_acc(self, log_flag):
        total_sample = len(self.test_dataset)
        df = pd.DataFrame()
        for step in range(self.rollout_step):
            metric_step={}
            for key in self.vars['surf_vars']:
                metric_step[key]=self.mean_metric_per_step_acc[step]["acc"][key].item()/total_sample
            for key in self.vars['atmos_vars']:
                for idx, level in enumerate(self.atmos_levels):
                    metric_step[f"{key}_{level}"]=self.mean_metric_per_step_acc[step]["acc"][key][idx].item()/total_sample
            df[step+1]=metric_step
        df.to_csv(self.metric_file_name_acc)
        if log_flag: self.logger.info(f"ACC metrics are saved at {self.metric_file_name_acc}")

    def _generate_metric(self, log_flag):
        self._metric_rmse(log_flag)
        # self._metric_lat_weighted_rmse(log_flag)
        # self._metric_acc(log_flag)

    def resume_training(self):
        self.logger = self._setup_logger()
        log_flag = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if log_flag: self.logger.info(f"device: {self.device}")
        if log_flag: self.logger.info(f"continue training the checkpointing model: {self.checkpoint_path}")

        checkpoint_name = os.path.basename(self.checkpoint_path)

        # initialize model and setup optimizer with grouped learning rates
        self._setup_optimizer_and_scheduler_for_resume(log_flag)

        try:
            if log_flag: self.logger.info(f"Resuming from epoch {self.epoch+1}")
        except (ValueError, IndexError):
            self.epoch = 0
            if log_flag: self.logger.warning("Could not extract epoch number from checkpoint path, starting from epoch 0")

        self.model = self.model.to(self.device)
        self.criterion = SmoothL1Loss()

        if log_flag: self.logger.info(f"Using scheduler: {self.scheduler_type}")
        if self.scheduler_type == "cosine_warmup":
            if log_flag: self.logger.info(f"Warmup ratio: {self.warmup_ratio}")

        for epoch in range(self.epoch, self.epochs):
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

            # Epoch-based schedulers (cosine, step, exponential) should be called per epoch
            # Step-based schedulers (cosine_warmup, warmup) are called per batch in train_epoch()
            if self.scheduler is not None and self.scheduler_type not in ["cosine_warmup", "warmup"]:
                self.scheduler.step()

            # early stopping
            # if self.early_stopping(patience=args.earlystop_patience):
            #     if log_flag: self.logger.info("Early stopping triggered. Training stopped.")
            #     break

        print("Training Done.")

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

    def _setup_optimizer_with_grouped_lr(self, log_flag):
        # Transfer learning with grouped learning rates
        grouped_ids = set()
        def unique_params(named_params, key):
            params = []
            for n, p in named_params:
                if key in n and p.requires_grad and id(p) not in grouped_ids:
                    params.append(p)
                    grouped_ids.add(id(p))
            return params

        named_params = list(self.model.named_parameters())

        # Group parameters by module type
        backbone_params = unique_params(named_params, 'backbone')
        decoder_params = unique_params(named_params, 'decoder')
        encoder_params = unique_params(named_params, 'encoder')
        other_params = [p for n, p in named_params if p.requires_grad and id(p) not in grouped_ids]

        if log_flag:
            total_grouped_params = (len(backbone_params) + len(decoder_params) +
                                  len(encoder_params) + len(other_params))
            self.logger.info(f"Grouped params: {total_grouped_params}")

        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': 5e-5},
            {'params': decoder_params, 'lr': 1e-4},
            {'params': encoder_params, 'lr': 1e-4},
            {'params': other_params, 'lr': 1e-4},
        ], weight_decay=self.weight_decay)

    def _setup_optimizer_and_scheduler_for_resume(self, log_flag):
        # Load model based on training mode (without loading weights, will be loaded from checkpoint)
        if self.use_full_finetune:
            self.load_model_full_finetune(log_flag, load_optimizer_state=False, load_weights=False)
        else:
            self.load_model_peft(log_flag, load_optimizer_state=False)

        # Load checkpoint weights and optimizer states
        self.load_checkpoint_model(log_flag)

        self.model = self.model.to(self.device)

        # Setup optimizer based on training mode
        if self.use_full_finetune:
            # Setup grouped learning rate optimizer for full fine-tuning
            self._setup_optimizer_with_grouped_lr(log_flag)
        else:
            # For PEFT, use simple optimizer with default learning rate
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=self.weight_decay)

        self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)
        self.criterion = SmoothL1Loss()

    def main_process(self):
        self.logger = self._setup_logger()
        log_flag = True
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if log_flag: self.logger.info(f"device: {self.device}")

        if self.mode!="only_test":
            # For finetune mode, use full fine-tuning or PEFT based on configuration
            if self.use_full_finetune:
                if log_flag: self.logger.info("Using full fine-tuning mode")
                # For finetune mode, load official pretrained weights as starting point
                self.load_model_full_finetune(log_flag, load_optimizer_state=False)
            else:
                if log_flag: self.logger.info("Using PEFT mode")
                # For PEFT mode, load official pretrained weights and add LoRA layers
                self.load_model_peft(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)

            # Setup optimizer with grouped learning rates
            if self.use_full_finetune:
                self._setup_optimizer_with_grouped_lr(log_flag)
            else:
                # For PEFT, use simple optimizer with default learning rate
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=self.weight_decay)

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

            ############# Pei #############
            # self.train_dataset = Raw_ERA5(split=self.train_split, root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            # self.val_dataset   = Raw_ERA5(split='val', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

            # self.train_dataset = East_Asia_ERA5(split=self.train_split, root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

            # self.train_dataset = Global_ERA5_month(split='train', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            # self.val_dataset   = Global_ERA5_month(split='val', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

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
            ############# Pei #############

            self.scheduler = self._setup_scheduler(self.optimizer, self.train_loader)
            self.criterion = SmoothL1Loss()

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
                if self.scheduler is not None and self.scheduler_type not in ["cosine_warmup", "warmup"]:
                    self.scheduler.step()

                # early stopping
                # if self.early_stopping(patience=args.earlystop_patience):
                #     if log_flag: self.logger.info("Early stopping triggered. Training stopped.")
                #     break

            print("Training Done.")

        if self.mode == "only_test":
            if self.checkpoint_path:
                # Load model based on training mode (PEFT vs full-finetune)
                if self.use_full_finetune:
                    if log_flag: self.logger.info("Loading model for full-finetune inference")
                    self.load_model_full_finetune(log_flag, load_optimizer_state=False, load_weights=False)
                else:
                    if log_flag: self.logger.info("Loading model for PEFT inference")
                    self.load_model_peft(log_flag, load_optimizer_state=False)

                # Load checkpoint weights
                self.load_checkpoint_model(log_flag)
            else:
                if log_flag: self.logger.info("Using official pretrained weights for testing")
                self.load_model_full_finetune(log_flag, load_optimizer_state=False)

            self.model = self.model.to(self.device)


            ############# Pei #############
            self.test_dataset  = Raw_ERA5(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            # self.test_dataset  = East_Asia_ERA5(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)
            # self.test_dataset  = Global_ERA5(split='test', root=self.root_dir, leadtime=self.leadtime, step=self.rollout_step)

            self.test_loader = DataLoader(
                self.test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                pin_memory=True,
                num_workers=optim_workers if 'optim_workers' in locals() else self.num_workers,
                persistent_workers=use_persistent if 'use_persistent' in locals() else False,
                prefetch_factor=prefetch if 'prefetch' in locals() else 1,
                drop_last=False,  # Changed to False to ensure small test datasets are processed
                multiprocessing_context='forkserver' if ('optim_workers' in locals() and optim_workers>0) else None,
            )
            ############# Pei #############

            if log_flag: self.logger.info("start testing")
            self.test_epoch()
            if log_flag: self.logger.info("===testing compelete===")
            if log_flag: self.logger.info(f"train losses: {self.mean_training_losses}")
            if log_flag: self.logger.info(f"val losses: {self.mean_validating_losses}")
            self._generate_metric(log_flag)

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

        # Save PEFT config if available
        if hasattr(self, 'peft_config') and self.peft_config is not None:
            checkpoint['peft_config'] = self.peft_config
        torch.save(checkpoint, saved_model_name)
        if log_flag: self.logger.info(f"save model as {saved_model_name}")

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0

        accumulation_steps = 1

        torch.cuda.empty_cache()
        gc.collect()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        for batch_idx, (train_input, train_label) in enumerate(tqdm(self.train_loader, desc=f"Training Epoch {self.epoch+1}", leave=False, ncols=100)):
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

            ############# Daniel #############
            # Superes: downsample label for intermediate supervision
            # label_low = self.downsample_label(label, scale=0.5) # downsample label for intermediate supervision
            # label_low = label_low.to(self.device)
            ############# Daniel #############

            self.optimizer.zero_grad(set_to_none=True)

            # Mixed precision training with OOM handling
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float32):

                    ############# Daniel #############
                    pred = self.model.forward(input, leadtime=self.leadtime)
                    # pred, pred_low = self.model.forward(input, leadtime=self.leadtime)
                    ############# Daniel #############

                    label_norm = label.normalise(surf_stats=self.model.surf_stats)
                    loss = self.criterion(pred, label_norm)

                    # skipping batch
                    if torch.isnan(loss) or torch.isinf(loss):
                        self.logger.warning(f"Batch {batch_idx}: Loss is NaN or Inf: {loss}, skipping batch")
                        self.optimizer.zero_grad(set_to_none=True)
                        del pred, loss
                        torch.cuda.empty_cache()
                        gc.collect()
                        continue

                ############# Daniel #############
                # loss_low = 0.2 * self.criterion(pred_low, label_low) # intermediate supervision
                # loss = loss + loss_low
                ############# Daniel #############

                loss = loss / accumulation_steps
                self.scaler.scale(loss).backward()

                # accumulation_steps
                if (batch_idx + 1) % accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    total_norm = 0
                    param_count = 0
                    for p in self.model.parameters():
                        if p.grad is not None:
                            param_norm = p.grad.data.norm(2)
                            total_norm += param_norm.item() ** 2
                            param_count += 1

                    # [Debug]
                    if param_count > 0:
                        total_norm = total_norm ** (1. / 2)
                        if batch_idx % 50 == 0:
                            self.logger.info(f"Batch {batch_idx}: Loss={loss.item():.4f}, Gradient norm={total_norm:.6f}")

                        if total_norm > 100.0:
                            self.logger.warning(f"Batch {batch_idx}: Large gradient norm detected: {total_norm:.6f}")
                            continue

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                # Step-based schedulers (cosine_warmup, warmup) should be called per batch
                # Epoch-based schedulers (cosine, step, exponential) should be called per epoch
                if self.scheduler is not None and self.scheduler_type in ["cosine_warmup", "warmup"]:
                    self.scheduler.step()

                total_loss += loss.item()
                num_batches += 1

            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    self.logger.warning(f"Batch {batch_idx}: CUDA OOM encountered. Releasing cache and skipping batch.")
                    self.optimizer.zero_grad(set_to_none=True)
                    if 'pred' in locals():
                        del pred
                    if 'loss' in locals():
                        del loss
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                else:
                    raise

            # cleaning to deal with OOM
            del train_input, train_label, input, label, pred, loss
            gc.collect()
            torch.cuda.empty_cache()
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()
                gc.collect()

        if num_batches > 0:
            self.global_train_loss = total_loss / num_batches
        else:
            self.global_train_loss = 0.0

    def valid_epoch(self):
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch_idx, (val_input, val_label) in enumerate(tqdm(self.val_loader, desc=f"Validating Epoch {self.epoch+1}", leave=False, ncols=100)):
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

                pred = self.model.forward(input, leadtime=self.leadtime)
                label_norm = label.normalise(surf_stats=self.model.surf_stats)
                loss = self.criterion(pred, label_norm)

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

                # Convert lat/lon degrees to indices if regional_crop uses degrees
                regional_crop_for_batch = self.regional_crop
                if regional_crop_for_batch and regional_crop_for_batch.get('use_degrees', False):
                    # Save original degree values for logging
                    lat_start_deg = regional_crop_for_batch['lat_start']
                    lat_end_deg = regional_crop_for_batch['lat_end']
                    lon_start_deg = regional_crop_for_batch['lon_start']
                    lon_end_deg = regional_crop_for_batch['lon_end']

                    # Convert lat/lon degrees to array indices
                    lat_array = lat.cpu().numpy() if isinstance(lat, torch.Tensor) else lat
                    lon_array = lon.cpu().numpy() if isinstance(lon, torch.Tensor) else lon

                    # Find indices for lat range
                    # Handle both ascending and descending latitude arrays (ERA5 typically has descending lat: 90N to -90S)
                    lat_min = min(lat_start_deg, lat_end_deg)
                    lat_max = max(lat_start_deg, lat_end_deg)
                    lat_mask = (lat_array >= lat_min) & (lat_array <= lat_max)
                    lat_indices = np.where(lat_mask)[0]
                    if len(lat_indices) > 0:
                        # Ensure indices are in correct order (start < end for slice)
                        lat_start_idx = int(min(lat_indices))
                        lat_end_idx = int(max(lat_indices)) + 1  # +1 because slice is exclusive
                    else:
                        self.logger.warning(f"No latitude indices found for range [{lat_min}, {lat_max}]")
                        self.logger.warning(f"Available latitude range: [{lat_array.min():.2f}, {lat_array.max():.2f}]")
                        lat_start_idx, lat_end_idx = 0, len(lat_array)

                    # Find indices for lon range
                    # Handle longitude wrapping if needed (0-360 or -180-180 format)
                    lon_min = min(lon_start_deg, lon_end_deg)
                    lon_max = max(lon_start_deg, lon_end_deg)
                    lon_mask = (lon_array >= lon_min) & (lon_array <= lon_max)
                    lon_indices = np.where(lon_mask)[0]
                    if len(lon_indices) > 0:
                        # Ensure indices are in correct order (start < end for slice)
                        lon_start_idx = int(min(lon_indices))
                        lon_end_idx = int(max(lon_indices)) + 1  # +1 because slice is exclusive
                    else:
                        self.logger.warning(f"No longitude indices found for range [{lon_min}, {lon_max}]")
                        self.logger.warning(f"Available longitude range: [{lon_array.min():.2f}, {lon_array.max():.2f}]")
                        lon_start_idx, lon_end_idx = 0, len(lon_array)

                    # Convert to slice format for metrics calculation
                    regional_crop_for_batch = {
                        'lat_slice': slice(lat_start_idx, lat_end_idx),
                        'lon_slice': slice(lon_start_idx, lon_end_idx)
                    }

                    # Log conversion only once
                    if batch_idx == 0:
                        self.logger.info(f"Regional RMSE evaluation: Converted lat/lon degrees to indices")
                        self.logger.info(f"  Latitude: {lat_start_deg}°-{lat_end_deg}° -> indices [{lat_start_idx}:{lat_end_idx}]")
                        self.logger.info(f"  Longitude: {lon_start_deg}°-{lon_end_deg}° -> indices [{lon_start_idx}:{lon_end_idx}]")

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

                preds = [pred for pred in rollout(self.model, input, steps=self.rollout_step, leadtime=self.leadtime)]
                for step in range(self.rollout_step):
                    pred = preds[step]
                    # do unnormalise in rollout.py
                    label = labels[step]

                    # [DEBUG] pred/label for random hour/lat/lon
                    if batch_idx % 5000 == 1:
                        label = labels[-1]

                        # Surface variables
                        for var in self.vars['surf_vars']:
                            pred_val = pred.surf_vars[var].flatten()[0].item()
                            label_val = label.surf_vars[var].flatten()[0].item()
                            # print(f"{var:>6s}: {pred_val:>9.2f}, {label_val:>9.2f}")

                        # Atmospheric variables
                        for var in self.vars['atmos_vars']:
                            # (B, T, C, H, W)
                            arr_pred = pred.atmos_vars[var]
                            arr_label = label.atmos_vars[var]
                            # print(f"DEBUG: {var} pred shape: {arr_pred.shape}, label shape: {arr_label.shape}")
                            for c, level in enumerate(self.atmos_levels):
                                try:
                                    if arr_pred.dim() >= 5 and arr_label.dim() >= 5:
                                        pred_val = arr_pred[0, 0, c, 0, 0].item()
                                        label_val = arr_label[0, 0, c, 0, 0].item()
                                    else:
                                        pred_val = arr_pred.flatten()[0].item()
                                        label_val = arr_label.flatten()[0].item()
                                except (IndexError, RuntimeError):
                                    pred_val = arr_pred.flatten()[0].item()
                                    label_val = arr_label.flatten()[0].item()
                                # print(f"{var}_{level}: {pred_val:>9.2f}, {label_val:9.2f}")
                        # print("-" * 40)

                    # print("DEBUG pred 2t sample:", pred.surf_vars["2t"].flatten()[0].item())

                    step_metric_dict = {}
                    # Use converted regional_crop if it was converted (contains lat_slice), otherwise use original
                    # regional_crop_for_batch will have 'lat_slice' key if conversion happened, otherwise it's the original self.regional_crop
                    crop_to_use = regional_crop_for_batch if (regional_crop_for_batch and 'lat_slice' in regional_crop_for_batch) else self.regional_crop
                    step_metric_dict.update(my_rmse_val(pred, label, self.vars, regional_crop=crop_to_use))

                    # # Lat
                    # step_metric_dict.update(lat_weighted_rmse(pred, label, self.vars, lat))

                    # # ACC
                    # if self.climatology_loader is not None:
                    #     climatology = self.climatology_loader.create_climatology_batch(label, device=self.device)

                    # acc_metric_dict = lat_weighted_acc(pred, label, climatology, self.vars, lat)
                    # step_metric_dict.update(acc_metric_dict)

                    for i in step_metric_dict.keys():
                        if i == "my_rmse":
                            if not self.mean_metric_per_step_rmse[step]:
                                self.mean_metric_per_step_rmse[step] = step_metric_dict
                            else:
                                for k in self.vars['surf_vars']:
                                    self.mean_metric_per_step_rmse[step][i]['surf_vars'][k] += step_metric_dict[i]['surf_vars'][k]
                                for k in self.vars['atmos_vars']:
                                    self.mean_metric_per_step_rmse[step][i]['atmos_vars'][k] += step_metric_dict[i]['atmos_vars'][k]
                        # elif i == "lat_weighted_rmse":
                        #     if not self.mean_metric_per_step_lat_weighted_rmse[step]:
                        #         self.mean_metric_per_step_lat_weighted_rmse[step] = step_metric_dict
                        #     else:
                        #         for k in self.vars['surf_vars']:
                        #             self.mean_metric_per_step_lat_weighted_rmse[step][i]['surf_vars'][k] += step_metric_dict[i]['surf_vars'][k]
                        #         for k in self.vars['atmos_vars']:
                        #             self.mean_metric_per_step_lat_weighted_rmse[step][i]['atmos_vars'][k] += step_metric_dict[i]['atmos_vars'][k]
                        # elif i == "acc":
                        #     if not self.mean_metric_per_step_acc[step]:
                        #         self.mean_metric_per_step_acc[step] = step_metric_dict
                        #     else:
                        #         for k in self.vars['surf_vars']:
                        #             self.mean_metric_per_step_acc[step][i][k] += step_metric_dict[i][k]
                        #         for k in self.vars['atmos_vars']:
                        #             self.mean_metric_per_step_acc[step][i][k] += step_metric_dict[i][k]

                del test_input, test_labels, input, labels, preds
                gc.collect()
                torch.cuda.empty_cache()

    def early_stopping(self, patience):
        if len(self.mean_validating_losses) < patience + 1:
            return False
        recent_losses = self.mean_validating_losses[-(patience+1):]
        min_prev = min(recent_losses[:-1])
        if recent_losses[-1] >= min_prev:
            if all(recent_losses[i] >= min_prev for i in range(1, patience+1)):
                return True
        return False

    ############# Daniel #############
    def downsample_label(self, label: Batch, scale: float = 0.5) -> Batch:
        def resize_tensor(t: torch.Tensor, scale: float):
            """
            Resize tensor with anti-aliasing. Supports 3D, 4D, 5D tensors.
            Args:
                t: (B, H, W) or (B, C, H, W) or (B, 1, D, H, W)
                scale: scaling factor
            Returns:
                torch.Tensor resized, same device as input
            """
            t_np = t.cpu().numpy()
            shape = t_np.shape

            if t_np.ndim == 4:  # (B, T, H, W)
                B, C, H, W = shape
                new_H, new_W = int(H * scale), int(W * scale)
                t_resized = np.stack([
                    np.stack([resize(t_np[b, c], (new_H, new_W), anti_aliasing=True) for c in range(C)], axis=0)
                    for b in range(B)
                ])
            elif t_np.ndim == 5: # (B, T, C, H, W)
                B, C, D, H, W = shape
                new_H, new_W = int(H * scale), int(W * scale)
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

            return torch.from_numpy(t_resized).to(t.device).float()

        # Downsample surface vars
        surf_vars_low = {k: resize_tensor(v, scale) for k, v in label.surf_vars.items()}
        # Downsample atmospheric vars
        atmos_vars_low = {k: resize_tensor(v, scale) for k, v in label.atmos_vars.items()}

        # MAE only calculates over surf and atmos vars, so others are kept the same for now
        return Batch(
            surf_vars=surf_vars_low,
            static_vars=label.static_vars,
            atmos_vars=atmos_vars_low,
            metadata=label.metadata,
        )
    ############# Daniel #############


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type = str, help = "finetune/only_test", required=True)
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
    parser.add_argument('--peft_method', type = str,choices=['lora', 'dora'],default='None')
    parser.add_argument('--scheduler_type', type = str,choices=['cosine', 'cosine_warmup', 'warmup', 'step', 'exponential'],default='cosine',)
    parser.add_argument('--warmup_ratio', type = float, default=0.1)
    # parser.add_argument('--climatology_path', type = str, default=None,help='Path to climatology data file (.pkl or .npz) for ACC calculation')
    parser.add_argument('--regional_lat_start', type = float, default=None)
    parser.add_argument('--regional_lat_end', type = float, default=None)
    parser.add_argument('--regional_lon_start', type = float, default=None)
    parser.add_argument('--regional_lon_end', type = float, default=None)
    parser.add_argument('--use_regional_crop', action='store_true', default=False)

    args = parser.parse_args()

    # Parse regional crop parameters
    regional_crop = None
    if args.use_regional_crop:
        if all([args.regional_lat_start is not None, args.regional_lat_end is not None,
                args.regional_lon_start is not None, args.regional_lon_end is not None]):
            # Use as lat/lon degrees, will be converted to indices in test_epoch
            regional_crop = {
                'lat_start': float(args.regional_lat_start),
                'lat_end': float(args.regional_lat_end),
                'lon_start': float(args.regional_lon_start),
                'lon_end': float(args.regional_lon_end),
                'use_degrees': True
            }
            print(f"[Info] Regional RMSE evaluation enabled: lat[{args.regional_lat_start}°:{args.regional_lat_end}°], lon[{args.regional_lon_start}°:{args.regional_lon_end}°]")
            print(f"[Info] Global data will be evaluated, but RMSE will be calculated only for the specified regional domain")
        else:
            print("[Error] --use_regional_crop is enabled but regional parameters are incomplete.")
            print("[Error] Please provide all four parameters: --regional_lat_start, --regional_lat_end, --regional_lon_start, --regional_lon_end")
            raise ValueError("Incomplete regional crop parameters")
    elif any([args.regional_lat_start is not None, args.regional_lat_end is not None,
              args.regional_lon_start is not None, args.regional_lon_end is not None]):
        print("[Warning] Regional crop parameters provided but --use_regional_crop is not set. Ignoring regional crop.")

    # set the peft_config based on method selection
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

        print(f"[Info] Use PEFT: {args.peft_method}")
    else:
        peft_config = None
        print("[Info] Use Full-finetune")

    trainer = Aurora_trainer(args.train_split, args.leadtime, peft_config, args.checkpoint_path, args.root_dir, args.mode, args.rollout_step, args.epochs, args.file_prefix, args.scheduler_type, args.warmup_ratio, args.batch_size, args.num_workers, args.weight_decay, climatology_path=None, regional_crop=regional_crop)

    if args.mode=="finetune":
        assert args.file_prefix is not None, "Please enter the file_prefix!"
        trainer.main_process()
    elif args.mode=="resume":
        assert args.checkpoint_path is not None, "Please enter the checkpoint path!"
        trainer.resume_training()
    elif args.mode=="only_test":
        # assert args.checkpoint_path is not None, "Please enter the checkpoint path!"
        trainer.main_process()
    else:
        print(f"not support this mode: {args.mode}")


    print("All Done.")
