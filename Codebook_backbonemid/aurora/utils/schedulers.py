"""
Learning Rate Schedulers Module
Provides custom learning rate schedulers for VQ-VAE training.
"""

import torch
import numpy as np
import math
import warnings
from typing import List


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


class CosineAnnealingWarmRestartsWithWarmup(torch.optim.lr_scheduler._LRScheduler):
    """
    Cosine Annealing Warm Restarts with initial Warmup phase.
    Combines warmup (linear increase) + CosineAnnealingWarmRestarts.
    Works per-step (batch-level), not per-epoch.
    """
    def __init__(self, optimizer, warmup_steps, T_0, T_mult=2, eta_min=0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.T_cur = 0
        self.T_i = T_0
        super(CosineAnnealingWarmRestartsWithWarmup, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Warmup phase: linear increase from 0 to base_lr
            alpha = (self.last_epoch + 1) / self.warmup_steps
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine annealing warm restarts phase
            # Adjust step count by subtracting warmup
            step_in_cycle = (self.last_epoch - self.warmup_steps) - self.T_cur

            if step_in_cycle >= self.T_i:
                # Start new cycle
                self.T_cur = self.last_epoch - self.warmup_steps
                self.T_i = self.T_i * self.T_mult
                step_in_cycle = 0

            # Cosine annealing within current cycle
            cosine_decay = 0.5 * (1 + np.cos(np.pi * step_in_cycle / self.T_i))
            return [self.eta_min + (base_lr - self.eta_min) * cosine_decay for base_lr in self.base_lrs]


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


class LinearWarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Linear warmup from warmup_start_lr to base_lr, followed by cosine annealing to eta_min.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
                UserWarning,
            )

        # warmup start
        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
        # finished warmup, switch to base
        if self.last_epoch == self.warmup_epochs:
            return self.base_lrs
        # warmup phase
        if self.last_epoch < self.warmup_epochs:
            return [
                group["lr"] + (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        # cosine annealing phase
        if (self.last_epoch - 1 - self.max_epochs) % (2 * (self.max_epochs - self.warmup_epochs)) == 0:
            return [
                group["lr"]
                + (base_lr - self.eta_min)
                * (1 - math.cos(math.pi / (self.max_epochs - self.warmup_epochs)))
                / 2
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        return [
            (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)))
            / (
                1
                + math.cos(
                    math.pi * (self.last_epoch - self.warmup_epochs - 1) / (self.max_epochs - self.warmup_epochs)
                )
            )
            * (group["lr"] - self.eta_min)
            + self.eta_min
            for group in self.optimizer.param_groups
        ]

    def _get_closed_form_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_epochs:
            return [
                self.warmup_start_lr
                + self.last_epoch * (base_lr - self.warmup_start_lr) / max(1, self.warmup_epochs - 1)
                for base_lr in self.base_lrs
            ]

        return [
            self.eta_min
            + 0.5
            * (base_lr - self.eta_min)
            * (1 + math.cos(math.pi * (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)))
            for base_lr in self.base_lrs
        ]

