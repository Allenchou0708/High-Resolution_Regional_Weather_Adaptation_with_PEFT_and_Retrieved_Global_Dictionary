"""Copyright (c) Microsoft Corporation. Licensed under the MIT license."""

import dataclasses
from typing import Generator

import torch

from aurora.batch import Batch
from aurora.model.aurora import Aurora

__all__ = ["rollout"]


def get_patch_size(model: torch.nn.Module) -> int:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module.patch_size
    return model.patch_size


def rollout(
    model: Aurora,
    batch: Batch,
    steps: int,
    leadtime: int = 6,
    batch_idx: int = 0,
    global_context_provider=None,
) -> Generator[tuple[Batch, object], None, None]:
    """Autoregressively forecast ``steps`` local-model time steps."""
    parameter = next(model.parameters())
    batch = batch.type(parameter.dtype)
    batch = batch.crop(get_patch_size(model)).to(parameter.device)

    if global_context_provider is not None and steps != 1:
        raise ValueError(
            "--global_info_input currently supports rollout_step=1 only. "
            "A multi-step test needs autoregressive global forecasts; using later ERA5 "
            "analysis files would leak future information."
        )

    for step in range(steps):
        global_context = None
        if global_context_provider is not None:
            global_context = global_context_provider.from_times(batch.metadata.time)
        output = model.forward(
            batch, leadtime=leadtime, batch_idx=batch_idx,
            global_context=global_context,
        )
        if not isinstance(output, tuple) or len(output) < 2:
            raise TypeError("Stage3 rollout expects the VQ model to return (pred, pred_low, ...).")
        pred, pred_low = output[:2]
        yield pred, pred_low

        history_pred = pred.unnormalise(surf_stats=dict())
        for group in (history_pred.surf_vars, history_pred.atmos_vars):
            for name, value in group.items():
                if not torch.isfinite(value).all():
                    print(f"pred {name} NaN/Inf in step {step}")
        batch = dataclasses.replace(
            history_pred,
            surf_vars={
                name: torch.cat([batch.surf_vars[name][:, 1:], value], dim=1)
                for name, value in history_pred.surf_vars.items()
            },
            atmos_vars={
                name: torch.cat([batch.atmos_vars[name][:, 1:], value], dim=1)
                for name, value in history_pred.atmos_vars.items()
            },
        )
