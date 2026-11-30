"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from typing import Generator

import torch

from aurora.batch import Batch
from aurora.model.aurora import Aurora

__all__ = ["rollout", "rollout_residual"]

def get_patch_size(model):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module.patch_size
    else:
        return model.patch_size

def rollout(model: Aurora, batch: Batch, steps: int, leadtime: int = 24) -> Generator[Batch, None, None]:
    """Perform a roll-out to make long-term predictions.

    Args:
        model (:class:`aurora.model.aurora.Aurora`): The model to roll out.
        batch (:class:`aurora.batch.Batch`): The batch to start the roll-out from.
        steps (int): The number of roll-out steps.
        leadtime (int, optional): default = 24

    Yields:
        :class:`aurora.batch.Batch`: The prediction after every step.
    """
    # We will need to concatenate data, so ensure that everything is already of the right form.
    # Use an arbitary parameter of the model to derive the data type and device.
    p = next(model.parameters())
    batch = batch.type(p.dtype)
    # batch = batch.crop(model.patch_size)
    patch_size = get_patch_size(model)
    batch = batch.crop(patch_size)
    batch = batch.to(p.device)

    for _ in range(steps):
        model_output = model.forward(batch, leadtime=leadtime)

        # Handle VQ model output (tuple) vs standard model output (Batch)
        if isinstance(model_output, tuple):
            # VQ model returns (pred, vq_loss, vq_stats)
            pred = model_output[0]
        else:
            # Standard model returns Batch directly
            pred = model_output

        pred = pred.unnormalise(surf_stats=model.surf_stats)

        yield pred

        # Add the appropriate history so the model can be run on the prediction.
        batch = dataclasses.replace(
            pred,
            surf_vars={
                k: torch.cat([batch.surf_vars[k][:, 1:], v], dim=1)
                for k, v in pred.surf_vars.items()
            },
            atmos_vars={
                k: torch.cat([batch.atmos_vars[k][:, 1:], v], dim=1)
                for k, v in pred.atmos_vars.items()
            },
        )

def rollout_residual(model: Aurora, batch: Batch, steps: int, leadtime: int = 24) -> Generator[Batch, None, None]:
    """Perform a roll-out with residual learning (final_pred = baseline_pred + pred).

    This function is specifically designed for residual learning where the model
    returns both baseline_pred and pred, and we need to compute final_pred = baseline_pred + pred.

    Args:
        model (:class:`aurora.model.aurora.Aurora`): The model to roll out (should support return_baseline=True).
        batch (:class:`aurora.batch.Batch`): The batch to start the roll-out from.
        steps (int): The number of roll-out steps.
        leadtime (int, optional): default = 24

    Yields:
        :class:`aurora.batch.Batch`: The final prediction (baseline_pred + pred) after every step.
    """
    # We will need to concatenate data, so ensure that everything is already of the right form.
    # Use an arbitary parameter of the model to derive the data type and device.
    p = next(model.parameters())
    batch = batch.type(p.dtype)
    patch_size = get_patch_size(model)
    batch = batch.crop(patch_size)
    batch = batch.to(p.device)

    for _ in range(steps):
        # Get both baseline_pred and pred for residual learning
        model_output = model.forward(batch, leadtime=leadtime, return_baseline=True)

        # Handle VQ model output: ((pred, baseline_pred), vq_loss, vq_stats)
        if isinstance(model_output, tuple) and len(model_output) >= 2:
            if isinstance(model_output[0], tuple) and len(model_output[0]) == 2:
                # Residual learning: ((pred, baseline_pred), vq_loss, vq_stats)
                pred, baseline_pred = model_output[0]
                # Note: pred and baseline_pred from decoder are already in normalized space
                # (because input was normalized in model.forward, and decoder output is not unnormalized)
                # So we can directly add them without re-normalizing
                # Compute final_pred = baseline_pred + pred (in normalized space)
                final_pred_norm = Batch(
                    surf_vars={k: baseline_pred.surf_vars[k] + pred.surf_vars[k]
                              for k in pred.surf_vars.keys()},
                    atmos_vars={k: baseline_pred.atmos_vars[k] + pred.atmos_vars[k]
                               for k in pred.atmos_vars.keys()},
                    static_vars=pred.static_vars,
                    metadata=pred.metadata,
                )
                # Unnormalize final_pred for output (to match groundtruth value range for RMSE calculation)
                if hasattr(model, 'surf_stats') and model.surf_stats:
                    final_pred = final_pred_norm.unnormalise(surf_stats=model.surf_stats)
                else:
                    final_pred = final_pred_norm
            else:
                # Standard VQ model: (pred, vq_loss, vq_stats)
                final_pred = model_output[0]
                final_pred = final_pred.unnormalise(surf_stats=model.surf_stats)
        else:
            # Standard model returns Batch directly
            final_pred = model_output
            final_pred = final_pred.unnormalise(surf_stats=model.surf_stats)

        yield final_pred

        # Add the appropriate history so the model can be run on the prediction.
        # CRITICAL: Use final_pred (unnormalized) for batch update, matching standard rollout behavior
        # In standard rollout (line 56-66), batch is updated with unnormalized pred
        # In next iteration, model.forward will normalize the batch (line 183 in aurora_vq.py)
        # This ensures consistent behavior: unnormalized batch -> normalize in forward -> normalized output
        batch = dataclasses.replace(
            final_pred,
            surf_vars={
                k: torch.cat([batch.surf_vars[k][:, 1:], v], dim=1)
                for k, v in final_pred.surf_vars.items()
            },
            atmos_vars={
                k: torch.cat([batch.atmos_vars[k][:, 1:], v], dim=1)
                for k, v in final_pred.atmos_vars.items()
            },
        )
