import argparse
import dataclasses
import gc
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader
from tqdm import tqdm

from aurora.batch import Batch, Metadata
from aurora.model.aurora import Aurora, AuroraSmall
from dataset import ERA5_Global_Crop, Global_ERA5, resolve_region_bounds
from lora_merge_utils import lora_tag_from_path, resolve_lora_hparams


def _era5_time_splits(era5_dataset: str):
    """Year/month splits matching EncoderVQ_trainer / Global_ERA5_* scopes."""
    key = str(era5_dataset).lower()
    if key == "month":
        return True, {
            "train": ["202201"],
            "val": ["202301"],
            "test": ["202301"],
        }, None
    if key == "1year":
        return False, None, {
            "train": ["2023"],
            "val": ["2024"],
            "test": ["2024"],
        }
    if key == "5year":
        return False, None, {
            "train": ["2019", "2020", "2021", "2022", "2023"],
            "val": ["2024"],
            "test": ["2024"],
        }
    raise ValueError(f"Unsupported era5_dataset={era5_dataset!r}. Choose from: month, 1year, 5year")


def _make_era5_dataset(args, region_bounds):
    """Global ERA5 or regional crop, same boxes as train.sh / plot.sh."""
    if region_bounds is None:
        return Global_ERA5(
            split=args.train_split,
            root=args.root_dir,
            leadtime=args.leadtime,
            step=args.rollout_step,
        )
    use_month, month_splits, year_splits = _era5_time_splits(args.era5_dataset)
    return ERA5_Global_Crop(
        split=args.train_split,
        root=args.root_dir,
        leadtime=args.leadtime,
        step=args.rollout_step,
        lat_min=region_bounds["lat_min"],
        lat_max=region_bounds["lat_max"],
        lon_min=region_bounds["lon_min"],
        lon_max=region_bounds["lon_max"],
        use_month=use_month,
        month_splits=month_splits,
        year_splits=year_splits,
    )


def _set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


class Stage1FeatureProjector(nn.Module):
    """Minimal Stage1 projection head: pre_ln → pre_proj → L2 (matches SoftVQAdapter init)."""

    def __init__(self, e_dim: int) -> None:
        super().__init__()
        self.pre_ln = nn.LayerNorm(e_dim)
        self.pre_proj = nn.Linear(e_dim, e_dim)
        with torch.no_grad():
            self.pre_proj.weight.copy_(torch.eye(e_dim) * 0.95)
            if self.pre_proj.bias is not None:
                self.pre_proj.bias.zero_()

    def forward(self, latent_feat: torch.Tensor) -> torch.Tensor:
        z = self.pre_ln(latent_feat)
        z = self.pre_proj(z)
        return F.normalize(z, p=2, dim=-1)


def _normalize_codebook(dictionary: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(dictionary, axis=1, keepdims=True)
    return dictionary / (norms + 1e-8)


def _kmeans_basename(k: int, t_reg: str, size_tag: str, lora_tag: str, region: str | None) -> str:
    if region:
        return f"encoder_kmeans_{k}_{t_reg}_{region}_{size_tag}_{lora_tag}"
    return f"encoder_kmeans_{k}_{t_reg}_{size_tag}_{lora_tag}"


def _save_codebook_npz(
    *,
    dictionary: np.ndarray,
    out_dir: Path,
    k: int,
    t_reg: str,
    size_tag: str,
    lora_tag: str,
    args,
    lora_r: int,
    lora_alpha: int,
    region: str | None,
    region_bounds: dict | None,
) -> Path:
    base = _kmeans_basename(k, t_reg, size_tag, lora_tag, region)
    npz_path = out_dir / f"{base}.npz"

    save_kw = dict(
        centers=dictionary.astype(np.float32),
        k=np.array(k, dtype=np.int32),
        embed_dim=np.array(dictionary.shape[1], dtype=np.int32),
        t_reg=np.array(t_reg),
        size_tag=np.array(size_tag),
        lora_tag=np.array(lora_tag),
        lora_checkpoint_path=np.array(str(args.lora_checkpoint_path or "")),
        lora_peft_method=np.array(str(args.lora_peft_method)),
        lora_r=np.array(lora_r, dtype=np.int32),
        lora_alpha=np.array(lora_alpha, dtype=np.int32),
        feature_space=np.array("encoder_pre_ln_pre_proj_l2"),
        feature_source=np.array("encoder_only"),
        lora_affects_features=np.array(0, dtype=np.int32),
        train_split=np.array(args.train_split),
        root_dir=np.array(args.root_dir),
        era5_dataset=np.array(str(args.era5_dataset)),
        region=np.array(str(region or "global")),
        seed=np.array(args.seed, dtype=np.int32),
        passes=np.array(args.passes, dtype=np.int32),
        converged=np.array(1, dtype=np.int32),
    )
    if region_bounds is not None:
        save_kw.update(
            lat_min=np.array(region_bounds["lat_min"], dtype=np.float32),
            lat_max=np.array(region_bounds["lat_max"], dtype=np.float32),
            lon_min=np.array(region_bounds["lon_min"], dtype=np.float32),
            lon_max=np.array(region_bounds["lon_max"], dtype=np.float32),
        )
    np.savez(npz_path, allow_pickle=True, **save_kw)
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encoder k-means init in Stage1 feature space (encoder → pre_ln → pre_proj → L2)."
    )
    parser.add_argument("--root_dir", type=str, default="/work/peiheng0329/era5_global")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument(
        "--era5_dataset",
        type=str,
        choices=["month", "1year", "5year"],
        default="5year",
        help="Time span for regional crop (Global_ERA5* scopes). Ignored for global Global_ERA5.",
    )
    parser.add_argument(
        "--t_reg",
        type=str,
        default=None,
        help="Time-range tag in filenames. Default from --era5_dataset (5year→2019-2023).",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Default: kmeans_{t_reg}[_{region}]_{size_tag}")
    parser.add_argument("--k_list", type=str, default="4096", help="Comma-separated codebook sizes.")
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--leadtime", type=int, default=6)
    parser.add_argument("--rollout_step", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=24)
    parser.add_argument("--kmeans_tolerance", type=float, default=1e-4)
    parser.add_argument("--Aurorabig", action="store_true")
    parser.add_argument(
        "--region",
        type=str,
        default=None,
        choices=["taiwan", "east", "central", "west"],
        help="Named regional crop (ERA5 lon 0-360), same boxes as train.sh / plot.sh.",
    )
    parser.add_argument("--lat_min", type=float, default=None)
    parser.add_argument("--lat_max", type=float, default=None)
    parser.add_argument("--lon_min", type=float, default=None)
    parser.add_argument("--lon_max", type=float, default=None)
    parser.add_argument(
        "--lora_checkpoint_path",
        type=str,
        default="/work/peiheng0329/Era5-LoRA-2021-2023_9.pth",
        help="Used for NPZ filename tagging only under lora_full_dec (encoder features unchanged).",
    )
    parser.add_argument("--lora_peft_method", type=str, default="lora_full_dec")
    parser.add_argument("--r", type=int, default=128)
    parser.add_argument("--lora_alpha", type=int, default=256)
    args = parser.parse_args()

    _set_seed(args.seed)

    region_bounds = resolve_region_bounds(
        region=args.region,
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
    )
    region_tag = args.region
    if region_tag is None and region_bounds is not None:
        region_tag = (
            f"reg_{region_bounds['lat_min']:g}_{region_bounds['lat_max']:g}_"
            f"{region_bounds['lon_min']:g}_{region_bounds['lon_max']:g}"
        )

    t_reg_defaults = {"month": "202201", "1year": "2023", "5year": "2019-2023"}
    if args.t_reg is None:
        args.t_reg = t_reg_defaults.get(args.era5_dataset, args.era5_dataset)

    size_tag = "big" if args.Aurorabig else "small"
    lora_tag = lora_tag_from_path(args.lora_checkpoint_path)
    default_out = f"kmeans_{args.t_reg}_{size_tag}"
    if region_tag:
        default_out = f"kmeans_{args.t_reg}_{region_tag}_{size_tag}"
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")
    print(f"LoRA tag for filenames: {lora_tag}")
    if region_bounds is not None:
        print(
            f"Regional crop"
            f"{f' ({args.region})' if args.region else ''}: "
            f"lat[{region_bounds['lat_min']}, {region_bounds['lat_max']}] "
            f"lon[{region_bounds['lon_min']}, {region_bounds['lon_max']}] "
            f"| era5_dataset={args.era5_dataset}"
        )
    else:
        print("Spatial scope: global ERA5 (no crop)")
    print(
        "Note: k-means uses encoder() only. Under lora_full_dec, LoRA adapts "
        "backbone/decoder — merged LoRA does not change encoder features."
    )

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    batch_list = [max(k * 10, 1024) for k in k_list]

    train_dataset = _make_era5_dataset(args, region_bounds)
    if hasattr(train_dataset, "spatial_shape"):
        print(f"Dataset spatial_shape={train_dataset.spatial_shape}, n={len(train_dataset)}")
    else:
        print(f"Dataset=Global_ERA5, n={len(train_dataset)}")

    num_workers = max(0, min(args.num_workers, max(1, (os.cpu_count() or 4) - 2)))
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        pin_memory=False,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        persistent_workers=bool(num_workers > 2),
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=True,
    )

    vars_config = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    for idx, k in enumerate(k_list):
        batch_size = batch_list[idx]
        print(f"\n=== Processing k={k} with batch_size={batch_size} ===")

        ModelClass = Aurora if args.Aurorabig else AuroraSmall
        model = ModelClass(use_lora=False, autocast=True)
        ckpt_name = (
            "aurora-0.25-pretrained.ckpt" if args.Aurorabig else "aurora-0.25-small-pretrained.ckpt"
        )
        model.load_checkpoint("microsoft/aurora", ckpt_name, strict=False)

        lora_r, lora_alpha = int(args.r), int(args.lora_alpha)
        if args.lora_checkpoint_path:
            # Compatibility: older PEFT may not have `LoraRuntimeConfig`, causing pickle load to fail.
            try:
                ckpt = torch.load(
                    args.lora_checkpoint_path, map_location="cpu", weights_only=False
                )
            except AttributeError as e:
                if "LoraRuntimeConfig" not in str(e):
                    raise
                from dataclasses import dataclass
                import peft.tuners.lora.config as lora_config

                if not hasattr(lora_config, "LoraRuntimeConfig"):

                    @dataclass
                    class LoraRuntimeConfig:
                        ephemeral_gpu_offload: bool = False

                    lora_config.LoraRuntimeConfig = LoraRuntimeConfig

                ckpt = torch.load(
                    args.lora_checkpoint_path, map_location="cpu", weights_only=False
                )
            lora_r, lora_alpha = resolve_lora_hparams(ckpt, lora_r, lora_alpha)
            print(
                f"LoRA checkpoint referenced for NPZ metadata only "
                f"(r={lora_r}, alpha={lora_alpha}); encoder features use official Aurora weights."
            )

        model = model.to(device)
        model.eval()

        e_dim = model.encoder.embed_dim
        projector = Stage1FeatureProjector(e_dim).to(device)
        projector.eval()

        if hasattr(train_dataset, "spatial_shape"):
            h, w = train_dataset.spatial_shape
            # Match aurora.batch.crop: round H/W down to multiples of patch_size
            h_adj = h - (h % model.patch_size)
            w_adj = w - (w % model.patch_size)
            estimated_sequence_length = max(1, (h_adj * w_adj) // (model.patch_size ** 2))
        else:
            estimated_sequence_length = 180 * 360 // (model.patch_size ** 2)
        max_iter = args.passes * (
            estimated_sequence_length * max(1, len(train_loader)) // batch_size + 1
        )
        mb_kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            max_iter=max_iter,
            n_init=5,
            random_state=args.seed,
            verbose=1,
        )
        # sklearn MiniBatchKMeans.partial_fit requires n_samples >= n_clusters
        # on EVERY call. Regional crops (e.g. east≈288 tokens/sample) are far
        # below k=4096, so accumulate tokens across samples before fitting.
        fit_chunk = max(int(batch_size), int(k))
        token_buf: list[torch.Tensor] = []
        n_buf = 0

        def _flush_token_buffer(force: bool = False) -> None:
            nonlocal token_buf, n_buf, prev_centroids, converged
            while n_buf >= fit_chunk or (force and n_buf >= k):
                take = fit_chunk if n_buf >= fit_chunk else n_buf
                if take < k:
                    break
                parts, need = [], take
                while need > 0:
                    t0 = token_buf[0]
                    if t0.size(0) <= need:
                        parts.append(t0)
                        need -= t0.size(0)
                        token_buf.pop(0)
                    else:
                        parts.append(t0[:need])
                        token_buf[0] = t0[need:]
                        need = 0
                chunk = torch.cat(parts, dim=0)
                n_buf -= chunk.size(0)
                perm = torch.randperm(chunk.size(0))
                chunk = chunk[perm]
                for i in range(0, chunk.size(0), fit_chunk):
                    piece = chunk[i : i + fit_chunk]
                    if piece.size(0) < k:
                        # put leftover back
                        token_buf.append(piece)
                        n_buf += piece.size(0)
                        break
                    mb_kmeans.partial_fit(piece.numpy())

                if getattr(mb_kmeans, "cluster_centers_", None) is not None:
                    if prev_centroids is not None:
                        movement = np.linalg.norm(
                            mb_kmeans.cluster_centers_ - prev_centroids, axis=1
                        ).mean()
                        print(
                            f"k={k}, epoch={epoch + 1}, buf={n_buf}, "
                            f"mean center movement={movement:.6f}"
                        )
                        if movement < args.kmeans_tolerance:
                            print("Converged.")
                            converged = True
                    prev_centroids = mb_kmeans.cluster_centers_.copy()

        prev_centroids = None
        converged = False

        with torch.inference_mode():
            print("K-means feature space: encoder → pre_ln → pre_proj → L2")
            print(
                f"Token buffer: fit_chunk={fit_chunk} "
                f"(requires >= {k} samples per partial_fit)"
            )
            for epoch in range(args.passes):
                print(f"Training epoch {epoch + 1}/{args.passes}")
                if converged:
                    break

                for train_input, _ in tqdm(
                    train_loader,
                    desc=f"Extract encoder features (k={k})",
                    leave=False,
                    ncols=100,
                ):
                    current_times = [datetime.strptime(t, "%Y%m%d%H") for t in train_input["time"]]
                    static_vars = {
                        sk: train_input["static_vars"][sk][0] for sk in vars_config["static_vars"]
                    }
                    lat = train_input["lat"][0]
                    lon = train_input["lon"][0]
                    atmos_levels = tuple(int(level) for level in train_input["atmos_levels"][0])

                    input_batch = Batch(
                        surf_vars=train_input["surf_vars"],
                        static_vars=static_vars,
                        atmos_vars=train_input["atmos_vars"],
                        metadata=Metadata(
                            lat=lat,
                            lon=lon,
                            time=current_times,
                            atmos_levels=atmos_levels,
                        ),
                    ).to(device)

                    with torch.autocast(
                        device_type="cuda", dtype=torch.float32, enabled=device.type == "cuda"
                    ):
                        batch = input_batch.type(torch.float32)
                        batch = batch.normalise(surf_stats=model.surf_stats)
                        batch = batch.crop(patch_size=model.patch_size)
                        batch = batch.to(device)
                        b, t = next(iter(batch.surf_vars.values())).shape[:2]
                        batch = dataclasses.replace(
                            batch,
                            static_vars={
                                sk: sv[None, None].repeat(b, t, 1, 1)
                                for sk, sv in batch.static_vars.items()
                            },
                        )
                        lead_time_td = timedelta(hours=args.leadtime)
                        latent_feat = model.encoder(batch, lead_time=lead_time_td)
                        z_proj = projector(latent_feat)

                    z_cpu = z_proj.reshape(-1, z_proj.shape[-1]).detach().cpu()
                    del latent_feat, z_proj, input_batch, batch

                    token_buf.append(z_cpu)
                    n_buf += z_cpu.size(0)
                    _flush_token_buffer(force=False)

                    if converged:
                        break

                    gc.collect()
                    torch.cuda.empty_cache()

                # End-of-epoch: flush if we have enough tokens for a legal partial_fit
                if not converged:
                    _flush_token_buffer(force=True)

            if getattr(mb_kmeans, "cluster_centers_", None) is None:
                raise RuntimeError(
                    f"K-means never initialized: buffered {n_buf} tokens but need >= {k}. "
                    "Regional crop may be too small / dataset too short for this codebook size."
                )

            dictionary = mb_kmeans.cluster_centers_.copy()
            dictionary = _normalize_codebook(dictionary)

            npz_path = _save_codebook_npz(
                dictionary=dictionary,
                out_dir=out_dir,
                k=k,
                t_reg=args.t_reg,
                size_tag=size_tag,
                lora_tag=lora_tag,
                args=args,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                region=region_tag,
                region_bounds=region_bounds,
            )
            print(f"Saved NPZ: {npz_path}")

        del model, projector
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\nAll codebooks saved under {out_dir}/")
    for k in k_list:
        base = _kmeans_basename(k, args.t_reg, size_tag, lora_tag, region_tag)
        npz_path = out_dir / f"{base}.npz"
        if npz_path.is_file():
            codebook = np.load(npz_path)["centers"]
            print(
                f"k={k}: shape={codebook.shape}, mean={codebook.mean():.6f}, "
                f"std={codebook.std():.6f}, range=[{codebook.min():.6f}, {codebook.max():.6f}]"
            )


if __name__ == "__main__":
    main()
