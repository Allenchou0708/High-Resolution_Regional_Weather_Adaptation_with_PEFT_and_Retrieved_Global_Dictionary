"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from typing import Generator

import torch

from aurora.batch import Batch
from aurora.model.aurora import Aurora

__all__ = ["rollout"]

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
