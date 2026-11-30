"""Frozen Aurora-Small encoder used to supply global ERA5 context to a local model."""

import dataclasses
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from aurora.batch import Batch, Metadata


@dataclasses.dataclass(frozen=True)
class GlobalLatentMap:
    """Spatial Aurora-Small features and the global coordinate grid they use."""

    features: torch.Tensor  # (B, global_patch_h, global_patch_w, 256)
    lat: torch.Tensor
    lon: torch.Tensor


class GlobalERA5Context:
    """Load ERA5 histories by timestamp and encode them with a frozen Aurora Small model."""

    surf_names = {"2t": "t2m", "10u": "u10", "10v": "v10", "msl": "msl"}
    atmos_names = ("t", "u", "v", "q", "z")

    def __init__(self, root: str, model: torch.nn.Module, device: torch.device, leadtime: int):
        self.root = Path(root)
        self.model = model.eval().to(device)
        self.device = device
        self.leadtime = timedelta(hours=leadtime)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        static_path = self.root / "static" / "static.nc"
        if not static_path.is_file():
            raise FileNotFoundError(f"Global ERA5 static file not found: {static_path}")
        with xr.open_dataset(static_path) as static_ds:
            self.static_vars = {
                name: torch.from_numpy(np.ascontiguousarray(static_ds[name].values[0, :-1, :], dtype=np.float32))
                for name in ("z", "slt", "lsm")
            }

    def _paths(self, timestamp: datetime) -> tuple[Path, Path]:
        directory = self.root / timestamp.strftime("%Y") / timestamp.strftime("%Y%m") / timestamp.strftime("%Y%m%d")
        stem = timestamp.strftime("%Y%m%d%H")
        return directory / f"{stem}_sfc.nc", directory / f"{stem}_upper.nc"

    def _load_history(self, current_time: datetime):
        times = (current_time - self.leadtime, current_time)
        surface_steps, atmos_steps = [], []
        lat = lon = levels = None
        for timestamp in times:
            sfc_path, upper_path = self._paths(timestamp)
            if not sfc_path.is_file() or not upper_path.is_file():
                raise FileNotFoundError(
                    "Missing global ERA5 history required by --global_info_input: "
                    f"{sfc_path} / {upper_path}"
                )
            with xr.open_dataset(sfc_path) as sfc_ds, xr.open_dataset(upper_path) as upper_ds:
                if lat is None:
                    lat = torch.from_numpy(np.ascontiguousarray(upper_ds["latitude"].values[:-1], dtype=np.float32))
                    lon = torch.from_numpy(np.ascontiguousarray(upper_ds["longitude"].values, dtype=np.float32))
                    levels = tuple(int(value) for value in upper_ds["pressure_level"].values)
                surface_steps.append({key: torch.from_numpy(np.ascontiguousarray(sfc_ds[name].values[0, :-1, :], dtype=np.float32)) for key, name in self.surf_names.items()})
                atmos_steps.append({name: torch.from_numpy(np.ascontiguousarray(upper_ds[name].values[0, :, :-1, :], dtype=np.float32)) for name in self.atmos_names})
        surface = {name: torch.stack([step[name] for step in surface_steps]) for name in self.surf_names}
        atmos = {name: torch.stack([step[name] for step in atmos_steps]) for name in self.atmos_names}
        return surface, atmos, lat, lon, levels

    def batch_from_times(self, current_times: tuple[datetime, ...]) -> Batch:
        """Load two ERA5 analysis times for every item in a forecast batch."""
        loaded = [self._load_history(timestamp) for timestamp in current_times]
        first_surface, first_atmos, lat, lon, levels = loaded[0]
        if any(item[4] != levels for item in loaded[1:]):
            raise ValueError("Global ERA5 pressure levels differ within one batch.")
        return Batch(
            surf_vars={name: torch.stack([item[0][name] for item in loaded]) for name in first_surface},
            static_vars=self.static_vars,
            atmos_vars={name: torch.stack([item[1][name] for item in loaded]) for name in first_atmos},
            metadata=Metadata(lat=lat, lon=lon, time=current_times, atmos_levels=levels),
        )

    @torch.no_grad()
    def from_times(self, current_times: tuple[datetime, ...]) -> GlobalLatentMap:
        """Return the 256-d Aurora-Small latent map on the global patch grid."""
        batch = self.batch_from_times(current_times)
        parameter = next(self.model.parameters())
        batch = batch.type(parameter.dtype).normalise(surf_stats=self.model.surf_stats)
        batch = batch.crop(patch_size=self.model.patch_size).to(self.device)
        batch_size, history_size = next(iter(batch.surf_vars.values())).shape[:2]
        batch = dataclasses.replace(batch, static_vars={name: value[None, None].repeat(batch_size, history_size, 1, 1) for name, value in batch.static_vars.items()})
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            global_tokens = self.model.encoder(batch, lead_time=self.leadtime)
        patch_h = batch.spatial_shape[0] // self.model.patch_size
        patch_w = batch.spatial_shape[1] // self.model.patch_size
        latent_levels = self.model.encoder.latent_levels
        # Encoder token order is (patch-height, patch-width, latent-level). Keep
        # spatial patches and only average the latent-level axis.
        global_map = global_tokens.reshape(
            global_tokens.shape[0], patch_h, patch_w, latent_levels, global_tokens.shape[-1]
        ).mean(dim=3)
        return GlobalLatentMap(features=global_map, lat=batch.metadata.lat, lon=batch.metadata.lon)


class GlobalERA5Forecaster(GlobalERA5Context):
    """Official Aurora-Small ERA5 forecast, cropped and blended onto a local grid."""

    central_bounds = (37.0, 43.0, 250.0, 263.0)  # lat min/max, 110W/97W in [0, 360)

    @torch.no_grad()
    def forecast(
        self, current_times: tuple[datetime, ...], steps: int, targets: list[Batch]
    ) -> list[Batch]:
        """Forecast one global sample at a time and retain only aligned Central fields.

        Processing samples separately prevents full-resolution global activations and
        predictions from scaling with the (usually much larger) local test batch size.
        """
        if self.leadtime != timedelta(hours=6):
            raise ValueError("Official Aurora Small forecasts use a 6-hour lead time.")
        aligned_by_step = [[] for _ in range(steps)]
        for sample_idx, current_time in enumerate(current_times):
            batch = self.batch_from_times((current_time,))
            for step in range(steps):
                # aurora.py returns physical (unnormalised) values. This repository's
                # Aurora implementation additionally returns multi-resolution outputs.
                output = self.model(batch)
                pred = output[0] if isinstance(output, tuple) else output
                target = targets[step]
                target_one = dataclasses.replace(
                    target,
                    surf_vars={k: v[sample_idx:sample_idx + 1] for k, v in target.surf_vars.items()},
                    atmos_vars={k: v[sample_idx:sample_idx + 1] for k, v in target.atmos_vars.items()},
                    metadata=dataclasses.replace(target.metadata, time=(target.metadata.time[sample_idx],)),
                )
                aligned_by_step[step].append(self.align_to_central(pred, target_one))
                batch = dataclasses.replace(
                    pred,
                    surf_vars={
                        name: torch.cat((batch.surf_vars[name][:, 1:].to(value.device), value), dim=1)
                        for name, value in pred.surf_vars.items()
                    },
                    atmos_vars={
                        name: torch.cat((batch.atmos_vars[name][:, 1:].to(value.device), value), dim=1)
                        for name, value in pred.atmos_vars.items()
                    },
                )

        combined = []
        for step, items in enumerate(aligned_by_step):
            combined.append(Batch(
                surf_vars={k: torch.cat([item.surf_vars[k] for item in items]) for k in items[0].surf_vars},
                static_vars=targets[step].static_vars,
                atmos_vars={k: torch.cat([item.atmos_vars[k] for item in items]) for k in items[0].atmos_vars},
                metadata=targets[step].metadata,
            ))
        return combined

    @classmethod
    def align_to_central(cls, pred: Batch, target: Batch) -> Batch:
        """Crop 110W--97W, 37N--43N and bilinearly resize to the HRRR grid."""
        lat_min, lat_max, lon_min, lon_max = cls.central_bounds
        lat_mask = (pred.metadata.lat >= lat_min) & (pred.metadata.lat <= lat_max)
        lon_mask = (pred.metadata.lon >= lon_min) & (pred.metadata.lon <= lon_max)
        if lat_mask.sum() < 2 or lon_mask.sum() < 2:
            raise ValueError("Aurora global grid does not cover the requested Central bounds.")
        if target.spatial_shape != (268, 452):
            raise ValueError(
                f"Central HRRR target must be 268 x 452, got {target.spatial_shape}."
            )
        lat_idx = torch.where(lat_mask)[0]
        lon_idx = torch.where(lon_mask)[0]
        ys = slice(int(lat_idx[0]), int(lat_idx[-1]) + 1)
        xs = slice(int(lon_idx[0]), int(lon_idx[-1]) + 1)
        target_size = target.spatial_shape

        def resize(value: torch.Tensor) -> torch.Tensor:
            shape = value.shape
            cropped = value[..., ys, xs].float().reshape(-1, 1, len(lat_idx), len(lon_idx))
            resized = torch.nn.functional.interpolate(
                cropped, size=target_size, mode="bilinear", align_corners=True
            )
            return resized.reshape(*shape[:-2], *target_size).to(value.dtype)

        return Batch(
            surf_vars={name: resize(value) for name, value in pred.surf_vars.items()},
            static_vars=target.static_vars,
            atmos_vars={name: resize(value) for name, value in pred.atmos_vars.items()},
            metadata=target.metadata,
        )

    @staticmethod
    def blend(local: Batch, global_aligned: Batch) -> Batch:
        """Blend with weight 1 at the centre and 0 on every outer boundary."""
        height, width = local.spatial_shape
        row = 1 - torch.abs(torch.linspace(-1, 1, height, device=next(iter(local.surf_vars.values())).device))
        col = 1 - torch.abs(torch.linspace(-1, 1, width, device=row.device))
        row = row / row.max()
        col = col / col.max()
        weight = torch.minimum(row[:, None], col[None, :])

        def mix(local_vars, global_vars):
            return {
                name: weight.to(value.dtype) * value + (1 - weight.to(value.dtype)) * global_vars[name].to(value.device)
                for name, value in local_vars.items()
            }

        return Batch(
            surf_vars=mix(local.surf_vars, global_aligned.surf_vars),
            static_vars=local.static_vars,
            atmos_vars=mix(local.atmos_vars, global_aligned.atmos_vars),
            metadata=local.metadata,
        )
