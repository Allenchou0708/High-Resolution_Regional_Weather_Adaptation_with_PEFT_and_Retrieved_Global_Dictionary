import argparse
import gc
import os
from datetime import datetime, timedelta

def kelvin_to_celsius(temp_k):
    return temp_k - 273.15

def geopotential_to_height(z):
    return z / 9.80665

def plot_results(
    prediction,
    ground_truth,
    input_data,
    forecast_time,
    output_dir,
    step=0,
    variable=None,
    codebook_size=None,
    tag_prefix="Codebooksize",
):
    # Lazy imports: allow `-h` without requiring plotting deps in the environment.
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from PIL import Image

    surf_vars_config = {
        '2t': {
            'title': 'Temperature at 2m (°C)',
            'cmap': 'RdBu_r',
            'vmin': 0, 'vmax': 40,
            'convert_func': kelvin_to_celsius
        },
        '10u': {
            'title': 'U-wind at 10m (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -15, 'vmax': 15,
            'convert_func': None
        },
        '10v': {
            'title': 'V-wind at 10m (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -15, 'vmax': 15,
            'convert_func': None
        },
        'msl': {
            'title': 'Mean Sea Level Pressure (hPa)',
            'cmap': 'viridis',
            'vmin': 950, 'vmax': 1050,
            'convert_func': lambda x: x / 100
        }
    }

    atmos_vars_config = {
        't': {
            'title': 'Temperature (°C)',
            'cmap': 'RdBu_r',
            'vmin': -60, 'vmax': 40,
            'convert_func': kelvin_to_celsius
        },
        'u': {
            'title': 'U-wind (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -50, 'vmax': 50,
            'convert_func': None
        },
        'v': {
            'title': 'V-wind (m/s)',
            'cmap': 'RdBu_r',
            'vmin': -50, 'vmax': 50,
            'convert_func': None
        },
        'q': {
            'title': 'Specific Humidity (kg/kg)',
            'cmap': 'viridis',
            'vmin': 0, 'vmax': 0.02,
            'convert_func': None
        },
        'z': {
            'title': 'Geopotential Height (m)',
            'cmap': 'viridis',
            'vmin': 0, 'vmax': 20000,
            'convert_func': geopotential_to_height
        },
        'z500': {
            'scale': 9.8,
            'vmin': -200,         # m
            'vmax': 200,         # m
            'title': 'Z500 (gpm)',
            'cmap': 'viridis',
            'convert_func': geopotential_to_height
        },
        't850': {
            'vmin': 0,           # 0°C
            'vmax': 40,           # 40°C
            'title': 'T850 (°C)',
            'cmap': 'RdYlBu_r',
            'convert_func': kelvin_to_celsius
        }
    }

    lat = input_data['lat']
    lon = input_data['lon']

    # Determine which variables to plot
    if variable is None:
        surf_vars_to_plot = ['2t', '10u', '10v', 'msl']
        atmos_vars_to_plot = ['t', 'u', 'v', 'q', 'z']
    else:
        var_name = variable
        pressure_level = None

        if '_' in variable:
            parts = variable.split('_')
            if len(parts) == 2:
                var_name = parts[0]
                try:
                    pressure_level = int(parts[1])
                except ValueError:
                    print(f"Warning: Invalid pressure level in variable '{variable}'")
                    return

        if var_name in ['2t', '10u', '10v', 'msl']:
            surf_vars_to_plot = [var_name]
            atmos_vars_to_plot = []
        elif var_name in ['t', 'u', 'v', 'q', 'z']:
            surf_vars_to_plot = []
            if variable == 't_850':
                atmos_vars_to_plot = ['t850']
            elif variable == 'z_500':
                atmos_vars_to_plot = ['z500']
            else:
                atmos_vars_to_plot = [var_name]
                if pressure_level is not None:
                    atmos_vars_to_plot.append(f"pressure_level_{pressure_level}")
        else:
            print(f"Warning: Variable '{var_name}' not found in available variables")
            return

    # Plot surface variables
    for var_name in surf_vars_to_plot:
        if var_name in prediction.surf_vars:
            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])
            for ax in [ax1, ax2, ax3]:
                ax.set_global()
                gl = ax.gridlines(draw_labels=True)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_data = prediction.surf_vars[var_name][0].cpu().numpy()
            gt_data = ground_truth['surf_vars'][var_name][0].cpu().numpy()

            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:
                    pred_data = pred_data[0]
                else:
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:
                    gt_data = gt_data[0]
                else:
                    gt_data = gt_data[step] if step < gt_data.shape[0] else gt_data[-1]

            config = surf_vars_config[var_name]

            if config['convert_func']:
                pred_data = config['convert_func'](pred_data)
                gt_data = config['convert_func'](gt_data)

            diff_data = pred_data - gt_data
            rmse = np.sqrt(np.mean(diff_data**2))
            print(f"[RMSE] {var_name}: {rmse:.2f}")

            # Tag for figure title / filename to help distinguish experiments
            cb_str = f"{int(codebook_size)}" if codebook_size is not None else "NA"
            tag_str = f"{tag_prefix}-{cb_str}-RMSE-{rmse:.2f}"

            im1 = ax1.pcolormesh(lon, lat, pred_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax1.add_feature(cfeature.COASTLINE)
            ax1.add_feature(cfeature.BORDERS)
            ax1.gridlines(draw_labels=True)
            ax1.set_title('Prediction')

            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title('Ground Truth')

            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=30)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title('Difference |Pred - GT|')

            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            plt.suptitle(f"{config['title']} - {forecast_time} | {tag_str}", fontsize=18, fontweight='bold')
            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            filename = f"{output_dir}/{var_name}_{forecast_time}_{tag_str}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")

    # Plot atmospheric variables (copied as-is from plot_codebook.py)
    for var_name in atmos_vars_to_plot:
        if var_name == 't850':
            actual_var_name = 't'
        elif var_name == 'z500':
            actual_var_name = 'z'
        else:
            actual_var_name = var_name

        if actual_var_name in prediction.atmos_vars:
            level_idx = 0
            actual_levels = None

            if var_name == 't850':
                target_pressure = 850
                actual_levels = input_data.get('atmos_levels', None)
                if actual_levels is None:
                    actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    if isinstance(actual_levels, torch.Tensor):
                        if actual_levels.ndim == 0:
                            actual_levels = [int(actual_levels.item())]
                        elif actual_levels.ndim == 1:
                            actual_levels = [int(x.item()) for x in actual_levels]
                        elif actual_levels.ndim > 1:
                            actual_levels = [int(x.item()) for x in actual_levels[0]]
                    elif isinstance(actual_levels, (list, tuple)):
                        if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                            actual_levels = [int(x) for x in actual_levels[0]]
                        else:
                            actual_levels = [int(x) for x in actual_levels]

                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    max_levels = prediction.atmos_vars['t'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    atmos_levels_n = prediction.atmos_vars['t'].shape[1]
                    level_idx = atmos_levels_n // 2
                    level_idx = min(level_idx, atmos_levels_n - 1)
                    level_idx = max(level_idx, 0)

            elif var_name == 'z500':
                target_pressure = 500
                actual_levels = input_data.get('atmos_levels', None)
                if actual_levels is None:
                    actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    if isinstance(actual_levels, torch.Tensor):
                        if actual_levels.ndim == 0:
                            actual_levels = [int(actual_levels.item())]
                        elif actual_levels.ndim == 1:
                            actual_levels = [int(x.item()) for x in actual_levels]
                        elif actual_levels.ndim > 1:
                            actual_levels = [int(x.item()) for x in actual_levels[0]]
                    elif isinstance(actual_levels, (list, tuple)):
                        if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                            actual_levels = [int(x) for x in actual_levels[0]]
                        else:
                            actual_levels = [int(x) for x in actual_levels]

                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    max_levels = prediction.atmos_vars['z'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    atmos_levels_n = prediction.atmos_vars['z'].shape[1]
                    level_idx = atmos_levels_n // 2
                    level_idx = min(level_idx, atmos_levels_n - 1)
                    level_idx = max(level_idx, 0)

            else:
                if len(atmos_vars_to_plot) > 1 and any('pressure_level_' in item for item in atmos_vars_to_plot):
                    pressure_level = None
                    for item in atmos_vars_to_plot:
                        if 'pressure_level_' in item:
                            pressure_level = int(item.split('_')[-1])
                            break

                    if pressure_level is not None:
                        actual_levels = ground_truth.get('atmos_levels', None)
                        if actual_levels is not None:
                            if isinstance(actual_levels, torch.Tensor):
                                if actual_levels.ndim == 0:
                                    actual_levels = [int(actual_levels.item())]
                                elif actual_levels.ndim == 1:
                                    actual_levels = [int(x.item()) for x in actual_levels]
                                elif actual_levels.ndim > 1:
                                    actual_levels = [int(x.item()) for x in actual_levels[0]]
                            elif isinstance(actual_levels, (list, tuple)):
                                if len(actual_levels) > 0 and isinstance(actual_levels[0], (list, tuple, np.ndarray, torch.Tensor)):
                                    actual_levels = [int(x) for x in actual_levels[0]]
                                else:
                                    actual_levels = [int(x) for x in actual_levels]

                            level_idx = 0
                            min_diff = float('inf')
                            for i, level in enumerate(actual_levels):
                                diff = abs(level - pressure_level)
                                if diff < min_diff:
                                    min_diff = diff
                                    level_idx = i

                            max_levels = prediction.atmos_vars[var_name].shape[1]
                            level_idx = min(level_idx, max_levels - 1)
                            level_idx = max(level_idx, 0)
                        else:
                            atmos_levels_n = prediction.atmos_vars[var_name].shape[1]
                            level_idx = atmos_levels_n // 2
                            level_idx = min(level_idx, atmos_levels_n - 1)
                            level_idx = max(level_idx, 0)
                    else:
                        atmos_levels_n = prediction.atmos_vars[var_name].shape[1]
                        level_idx = atmos_levels_n // 2
                        level_idx = min(level_idx, atmos_levels_n - 1)
                        level_idx = max(level_idx, 0)
                else:
                    atmos_levels_n = prediction.atmos_vars[var_name].shape[1]
                    level_idx = atmos_levels_n // 2
                    level_idx = min(level_idx, atmos_levels_n - 1)
                    level_idx = max(level_idx, 0)

            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])
            for ax in [ax1, ax2, ax3]:
                ax.set_global()
                gl = ax.gridlines(draw_labels=False)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_tensor = prediction.atmos_vars[actual_var_name]
            gt_tensor = ground_truth['atmos_vars'][actual_var_name]

            if pred_tensor.dim() == 5:
                pred_data = pred_tensor[0, step, level_idx].cpu().numpy()
                gt_data = gt_tensor[0, step, level_idx].cpu().numpy()
            elif pred_tensor.dim() == 4:
                pred_data = pred_tensor[0, level_idx].cpu().numpy()
                gt_data = gt_tensor[0, level_idx].cpu().numpy()
            else:
                pred_data = pred_tensor[0, level_idx].cpu().numpy()
                gt_data = gt_tensor[0, level_idx].cpu().numpy()

            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:
                    pred_data = pred_data[0]
                else:
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:
                    gt_data = gt_data[0]
                else:
                    gt_data = gt_data[step] if step < gt_data.shape[0] else gt_data[-1]

            config = atmos_vars_config[var_name]
            if config['convert_func']:
                pred_data = config['convert_func'](pred_data)
                gt_data = config['convert_func'](gt_data)

            diff_data = pred_data - gt_data

            im1 = ax1.pcolormesh(lon, lat, pred_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax1.add_feature(cfeature.COASTLINE)
            ax1.add_feature(cfeature.BORDERS)
            ax1.gridlines(draw_labels=True)
            ax1.set_title('Prediction')

            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title('Ground Truth')

            diff_vmax = 200 if variable == 'z_500' else 30
            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=diff_vmax)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title('Difference |Pred - GT|')

            level_rmse = np.sqrt(np.mean(diff_data**2))
            print(f"[RMSE] {var_name} Level {level_idx}: {level_rmse:.2f}")

            cb_str = f"{int(codebook_size)}" if codebook_size is not None else "NA"
            tag_str = f"{tag_prefix}-{cb_str}-RMSE-{level_rmse:.2f}"

            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            plt.suptitle(f"{config['title']} - {forecast_time} | {tag_str}", fontsize=18, fontweight='bold')
            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            filename = f"{output_dir}/{var_name}_level{level_idx}_{forecast_time}_{tag_str}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")


def _inference(args, checkpoint_path, kmeans_path):
    """Create Aurora_trainer in testing mode, but do NOT run full test_epoch().

    We only use trainer's model construction/checkpoint loading to guarantee
    quantization placement matches training.
    """

    # Lazy import: keep CLI help usable without importing trainer deps
    from EncoerVQ_trainer import Aurora_trainer

    trainer = Aurora_trainer(
        train_split="test",
        leadtime=args.leadtime,
        peft_config=None,
        checkpoint_path=checkpoint_path,
        root_dir=args.root_dir,
        mode="testing",
        rollout_step=args.steps,
        epochs=1,
        file_prefix=None,
        scheduler_type="cosine",
        warmup_ratio=0.0,
        batch_size=1,
        num_workers=0,
        codebook_size=args.codebook_size,
        reco_weight=5.0,
        softvq_entropy_weight=1.0,
        gradient_accumulation_steps=1,
        lora_checkpoint_path=None,
        kmeans_path=kmeans_path,
        lr_codebook=1e-3,
        weight_decay_codebook=1e-5,
        adam_beta2=0.98,
        ema_decay=0.999,
        dead_code_steps=3000,
        enable_dynamic_weights=False,
        enable_monitoring=False,
        softvq_tau=args.softvq_tau,
        softvq_chunk_size_tokens=args.softvq_chunk_size_tokens,
        softvq_num_codebooks=args.softvq_num_codebooks,
        softvq_show_usage=args.softvq_show_usage,
        hybrid_init_ratio=args.hybrid_ratio,
        align_weight=args.align_weight,
        align_proj_dim=args.align_proj_dim,
        align_use=args.align_use,
    )
    return trainer

def _load_model_via_trainer(trainer, device):
    """Build model architecture exactly like training, then load weights/codebook."""
    trainer.logger = trainer._setup_logger()
    trainer.device = device

    # Build architecture (SoftVQAdapter with pre_ln/pre_proj lives in aurora/softvq_adapter.py)
    # Match trainer.testing path: load_weights=False then load checkpoint via _load_checkpoint
    trainer._load_model(log_flag=True, load_optimizer_state=False, load_weights=False)
    if trainer.checkpoint_path:
        # Load weights directly so we can report missing/unexpected keys (like plot_era5.py)
        sd = _load_state_dict_from_path(trainer.checkpoint_path, map_location="cpu")
        # Normalize common key patterns and (if needed) merge LoRA adapter weights into base weights
        sd = _normalize_state_dict_for_load(sd, logger=trainer.logger)
        missing_keys, unexpected_keys = trainer.model.load_state_dict(sd, strict=False)
        _print_load(
            tag=f"Trained checkpoint={os.path.basename(trainer.checkpoint_path)} (strict=False)",
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            logger=trainer.logger,
            max_examples=5,
            ignore_missing_prefixes=("aurora_vq.",),
        )

    trainer.model = trainer.model.to(device)
    trainer.model.eval()

    # Optionally override codebook with kmeans (same as training script testing path)
    if trainer.kmeans_path is not None:
        trainer._load_codebook(log_flag=True)

    # Ensure tau reflects CLI (since tau is not necessarily persisted in state_dict)
    trainer._update_softvq_params(log_flag=True)
    return trainer.model


def _load_state_dict_from_path(path, map_location="cpu"):
    import torch
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unsupported checkpoint format at: {path}")

def _looks_like_unmerged_peft(state_dict):
    """Heuristic: detect if checkpoint is LoRA adapter (unmerged) rather than merged weights."""
    try:
        for k in state_dict.keys():
            if ("lora_" in k) or ("lora_A" in k) or ("lora_B" in k):
                return True
    except Exception:
        pass
    return False


def _strip_known_prefixes_from_key(k: str) -> str:
    """Make checkpoint keys match model keys by stripping common wrappers."""
    prefixes = ("base_model.model.", "base_model.", "model.", "module.")
    changed = True
    while changed:
        changed = False
        for p in prefixes:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def _strip_known_prefixes_from_state_dict(state_dict: dict) -> dict:
    remapped = {}
    collisions = 0
    for k, v in state_dict.items():
        nk = _strip_known_prefixes_from_key(k)
        if nk in remapped and nk != k:
            collisions += 1
            continue
        remapped[nk] = v
    if collisions > 0:
        print(f"[Key Strip] collisions_dropped={collisions}")
    return remapped


def _merge_lora_adapters_into_weights(state_dict: dict, logger=None) -> dict:
    """Merge PEFT LoRA adapter weights stored as base_layer + lora_A/B into plain Linear weights.

    Expected keys pattern:
      <prefix>.base_layer.weight
      <prefix>.base_layer.bias (optional)
      <prefix>.lora_A.default.weight
      <prefix>.lora_B.default.weight

    Output:
      <prefix>.weight (+ merged)
      <prefix>.bias (if available)
    """
    import torch

    # Keep everything except LoRA/base_layer internals; we will add merged .weight/.bias back.
    out = {}
    for k, v in state_dict.items():
        if ".lora_A." in k or ".lora_B." in k or ".base_layer." in k:
            continue
        out[k] = v

    lora_a_suffix = ".lora_A.default.weight"
    lora_b_suffix = ".lora_B.default.weight"
    prefixes = set()
    for k in state_dict.keys():
        if k.endswith(lora_a_suffix):
            prefixes.add(k[:-len(lora_a_suffix)])
    merged_cnt = 0

    for pfx in sorted(prefixes):
        a_key = pfx + lora_a_suffix
        b_key = pfx + lora_b_suffix
        bw_key = pfx + ".base_layer.weight"
        bb_key = pfx + ".base_layer.bias"

        if a_key not in state_dict or b_key not in state_dict or bw_key not in state_dict:
            continue

        A = state_dict[a_key]
        B = state_dict[b_key]
        W = state_dict[bw_key]
        bias = state_dict.get(bb_key, None)

        if not (isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor) and isinstance(W, torch.Tensor)):
            continue
        if A.ndim != 2 or B.ndim != 2 or W.ndim != 2:
            continue

        r = int(A.shape[0])
        if r <= 0:
            continue
        alpha = int(r * 2)  # match plot_era5 common setting: alpha=2r
        scale = float(alpha) / float(r)

        # deltaW = (B @ A) * (alpha/r)
        delta = (B @ A).to(dtype=torch.float32) * scale
        merged = (W.to(dtype=torch.float32) + delta).to(dtype=W.dtype)

        out[pfx + ".weight"] = merged
        if bias is not None:
            out[pfx + ".bias"] = bias

        merged_cnt += 1

    msg = f"[LoRA Merge] merged_modules={merged_cnt} (alpha=2r heuristic)"
    if logger is not None:
        try:
            logger.info(msg)
        except Exception:
            pass
    print(msg)
    return out


def _normalize_state_dict_for_load(state_dict: dict, logger=None) -> dict:
    """Unify checkpoint keys and merge LoRA adapters if present.

    This avoids PEFT/bitsandbytes/triton dependency and matches plot_era5's end goal: merged weights.
    """
    sd = _strip_known_prefixes_from_state_dict(state_dict)
    if _looks_like_unmerged_peft(sd):
        sd = _merge_lora_adapters_into_weights(sd, logger=logger)
    return sd


def _print_load(tag, missing_keys, unexpected_keys, logger=None, max_examples=5, ignore_missing_prefixes=()):
    """Print missing/unexpected keys like plot_era5.py for sanity checking.

    ignore_missing_prefixes: prefixes to treat as intentionally missing (e.g., aurora_vq.* when loading LoRA-only weights).
    """
    mk_all = list(missing_keys) if missing_keys is not None else []
    uk = list(unexpected_keys) if unexpected_keys is not None else []

    ignore_missing_prefixes = tuple(ignore_missing_prefixes or ())
    mk_ignored = []
    mk_effective = []
    if ignore_missing_prefixes:
        for k in mk_all:
            if any(k.startswith(p) for p in ignore_missing_prefixes):
                mk_ignored.append(k)
            else:
                mk_effective.append(k)
    else:
        mk_effective = mk_all

    lines = [f"[Checkpoint Loading Info] {tag}"]
    lines.append(f"Missing keys (total): {len(mk_all)}")
    if ignore_missing_prefixes:
        lines.append(f"Missing keys (excluding {list(ignore_missing_prefixes)}): {len(mk_effective)}")
    if mk_effective:
        lines.append(f"  Missing examples: {mk_effective[:max_examples]}")
    elif mk_all:
        # only ignored keys are missing
        lines.append(f"  Missing examples (ignored): {mk_ignored[:max_examples]}")

    lines.append(f"Unexpected keys (checkpoint has but model doesn't): {len(uk)}")
    if uk:
        lines.append(f"  Unexpected examples: {uk[:max_examples]}")

    msg = "\n".join(lines)
    if logger is not None:
        try:
            logger.info(msg)
        except Exception:
            pass
    print(msg)

def _filter_out_vq_keys(state_dict):
    filtered = {}
    for k, v in state_dict.items():
        low = k.lower()
        if k.startswith("aurora_vq.") or "aurora_vq" in low or "codebook" in low or "vq_dconv" in low:
            continue
        filtered[k] = v
    return filtered


def _load_lora(args, device):
    """Init baseline：
    official Aurora pretrained -> load merged LoRA/base weights -> kmeans init codebook（未訓練 codebook）。
    """
    # Build a trainer but do not load any trained checkpoint.
    class _Tmp:
        pass
    tmp = _Tmp()
    tmp.root_dir = args.root_dir
    tmp.leadtime = args.leadtime
    tmp.steps = args.steps
    tmp.codebook_size = args.codebook_size
    tmp.softvq_tau = args.softvq_tau
    tmp.softvq_chunk_size_tokens = args.softvq_chunk_size_tokens
    tmp.softvq_num_codebooks = args.softvq_num_codebooks
    tmp.softvq_show_usage = args.softvq_show_usage
    tmp.hybrid_ratio = args.hybrid_ratio
    tmp.align_use = args.align_use
    tmp.align_weight = args.align_weight
    tmp.align_proj_dim = args.align_proj_dim
    tmp.checkpoint_path = None
    tmp.kmeans_path = args.kmeans_path

    trainer = _inference(tmp, checkpoint_path=None, kmeans_path=args.kmeans_path)
    trainer.checkpoint_path = None
    trainer.kmeans_path = args.kmeans_path
    trainer.hybrid_init_ratio = args.hybrid_ratio

    trainer.logger = trainer._setup_logger()
    trainer.device = device

    # 1) Build architecture (quantization placement matches training)
    trainer._load_model(log_flag=True, load_optimizer_state=False, load_weights=False)
    trainer.model = trainer.model.to(device)

    # 2) Load official pretrained (same startpoint as training when no checkpoint provided)
    trainer.logger.info("[Init Baseline] Loading official Aurora pretrained weights...")
    trainer.model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt")

    # 3) Load merged LoRA/base weights (optional but recommended for fair comparison)
    if getattr(args, "lora_path", None):
        trainer.logger.info(f"[Init Baseline] Loading merged LoRA/base checkpoint: {args.lora_path}")
        sd = _load_state_dict_from_path(args.lora_path, map_location="cpu")
        sd = _filter_out_vq_keys(sd)
        # Normalize and merge LoRA adapter weights into plain weights (no PEFT/bnb/triton needed)
        sd = _normalize_state_dict_for_load(sd, logger=trainer.logger)
        missing_keys, unexpected_keys = trainer.model.load_state_dict(sd, strict=False)
        _print_load(
            tag=f"Init baseline merge lora_path={os.path.basename(args.lora_path)} (filtered non-VQ, normalized/merged, strict=False)",
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            logger=trainer.logger,
            max_examples=5,
            ignore_missing_prefixes=("aurora_vq.",),
        )
    else:
        trainer.logger.warning(
            "[Init Baseline] lora_path not provided; using official pretrained weights only."
        )

    # 4) Apply kmeans codebook (required for init baseline)
    if args.kmeans_path is None:
        raise ValueError("Init baseline requires --kmeans_path (k-means init codebook).")
    trainer._load_codebook(log_flag=True)

    # 5) Ensure tau reflects CLI
    trainer._update_softvq_params(log_flag=True)
    trainer.model.eval()
    return trainer.model


def _run_rollout_and_collect(model, device, input_batch, steps, leadtime):
    """Run rollout and immediately move predictions to CPU to reduce GPU memory."""
    import torch
    from aurora.batch import Batch
    from aurora import rollout

    preds = []
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float32, enabled=(device.type == "cuda")):
            for pred in rollout(model, input_batch, steps=steps, leadtime=leadtime):
                pred_cpu = Batch(
                    surf_vars={k: v.cpu() for k, v in pred.surf_vars.items()},
                    static_vars={k: v.cpu() for k, v in pred.static_vars.items()},
                    atmos_vars={k: v.cpu() for k, v in pred.atmos_vars.items()},
                    metadata=pred.metadata,
                )
                preds.append(pred_cpu)
    return preds

def main():
    parser = argparse.ArgumentParser(description="Inference + plotting using Codebook_encoder trainer/model modules.")
    parser.add_argument('--root_dir', type=str, required=True, help="root dir path of the dataset")
    parser.add_argument('--output_dir', type=str, default='plots', help='Output directory for plots')
    parser.add_argument('--leadtime', type=int, default=6, help='Lead time in hours')
    parser.add_argument('--steps', type=int, default=1, help='Number of forecast steps')

    # Trained checkpoint
    parser.add_argument('--checkpoint_path', type=str, default=None)

    # Init baseline inputs
    parser.add_argument('--lora_path', type=str, default=None)
    parser.add_argument('--kmeans_path', type=str, default=None)
    parser.add_argument('--hybrid_ratio', type=float, default=0.0)

    # SoftVQ params (match EncoerVQ_trainer defaults)
    parser.add_argument('--codebook_size', type=int, default=64, help='Codebook size (must match training)')
    parser.add_argument('--softvq_tau', type=float, default=0.05)
    parser.add_argument('--softvq_chunk_size_tokens', type=int, default=1024)
    parser.add_argument('--softvq_num_codebooks', type=int, default=1)
    parser.add_argument('--softvq_show_usage', type=bool, default=True)

    # Align loss knobs (affect model architecture if enabled during training)
    parser.add_argument('--align_use', type=bool, default=False)
    parser.add_argument('--align_weight', type=float, default=0.1)
    parser.add_argument('--align_proj_dim', type=int, default=256)

    # Plot controls copied from plot_codebook.py
    parser.add_argument('--date', type=str, required=True, help='Input date in YYYYMMDDHH format')
    parser.add_argument('--variable', type=str, required=True, help='Single variable to predict/plot (e.g. "2t" or "z_500" or "t_850")')
    parser.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'])

    args = parser.parse_args()

    # Lazy imports (required for real inference)
    import torch
    from dataset import Global_ERA5_month
    from aurora.batch import Batch, Metadata
    # rollout is used via _run_rollout_and_collect (still needs aurora installed)

    # Auto mode:
    # - checkpoint only  => trained
    # - kmeans provided  => init baseline (optionally with lora_path)
    # - both provided    => auto-compare (trained + init) into subfolders
    want_trained = bool(args.checkpoint_path)
    want_init = bool(args.kmeans_path)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    model_trained = None
    model_init = None
    if want_trained:
        # IMPORTANT: when doing auto-compare, trained model should use checkpoint's own codebook
        # so we pass kmeans_path=None here.
        trainer = _inference(args, checkpoint_path=args.checkpoint_path, kmeans_path=None)
        model_trained = _load_model_via_trainer(trainer, device=device)
    if want_init:
        model_init = _load_lora(args, device=device)

    # Dataset (same dataset module as training)
    dataset = Global_ERA5_month(split='test', root=args.root_dir, leadtime=args.leadtime, step=args.steps)

    # Find index by date
    start_time = dataset.start_time
    input_time = datetime.strptime(args.date, "%Y%m%d%H")
    hours_diff = int((input_time - start_time).total_seconds() / 3600)
    dataset_index = hours_diff

    test_input, test_labels = dataset[dataset_index]

    vars_cfg = {
        "surf_vars": ["2t", "10u", "10v", "msl"],
        "atmos_vars": ["t", "u", "v", "q", "z"],
        "static_vars": ["z", "slt", "lsm"],
    }

    # Build Batch exactly like plot_codebook.py (single-sample -> add batch dim)
    with torch.inference_mode():
        # time
        if isinstance(test_input["time"], str):
            current_times = [datetime.strptime(test_input["time"], '%Y%m%d%H')]
        else:
            current_times = [datetime.strptime(t, '%Y%m%d%H') for t in test_input["time"]]

        if isinstance(test_labels[0]["time"], str):
            predict_times = [datetime.strptime(test_labels[0]["time"], '%Y%m%d%H')]
        else:
            predict_times = [datetime.strptime(t, '%Y%m%d%H') for t in test_labels[0]["time"]]

        static_vars = {}
        for k in vars_cfg["static_vars"]:
            sv = test_input["static_vars"][k]
            if sv.dim() == 3 and sv.shape[0] == 1:
                static_vars[k] = sv[0]
            else:
                static_vars[k] = sv

        lat = test_input["lat"]
        lon = test_input["lon"]
        if not isinstance(lat, torch.Tensor):
            lat = torch.tensor(lat, dtype=torch.float32)
        if not isinstance(lon, torch.Tensor):
            lon = torch.tensor(lon, dtype=torch.float32)

        al = test_input["atmos_levels"]
        if isinstance(al, torch.Tensor):
            if al.dim() == 0:
                atmos_levels = (int(al.item()),)
            elif al.dim() == 1:
                atmos_levels = tuple(int(x.item()) for x in al)
            else:
                atmos_levels = tuple(int(x.item()) for x in al[0])
        else:
            atmos_levels = tuple(int(x) for x in al)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        surf_vars_batched = {k: v.unsqueeze(0) for k, v in test_input["surf_vars"].items()}
        atmos_vars_batched = {k: v.unsqueeze(0) for k, v in test_input["atmos_vars"].items()}

        input_batch = Batch(
            surf_vars=surf_vars_batched,
            static_vars=static_vars,
            atmos_vars=atmos_vars_batched,
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=current_times,
                atmos_levels=atmos_levels,
            )
        ).to(device)

        # labels (keep CPU for plotting)
        labels = []
        for step_i in range(args.steps):
            label_step_data = test_labels[step_i]
            label_surf_vars = {k: v.unsqueeze(0) for k, v in label_step_data["surf_vars"].items()}
            label_atmos_vars = {k: v.unsqueeze(0) for k, v in label_step_data["atmos_vars"].items()}
            labels.append(Batch(
                surf_vars=label_surf_vars,
                static_vars=static_vars,
                atmos_vars=label_atmos_vars,
                metadata=Metadata(
                    lat=lat,
                    lon=lon,
                    time=[predict_times[step_i]] if isinstance(predict_times, list) else predict_times,
                    atmos_levels=atmos_levels,
                )
            ))

        # Rollout(s)
        predictions_trained = None
        predictions_init = None
        if model_trained is not None:
            predictions_trained = _run_rollout_and_collect(
                model_trained, device, input_batch, steps=args.steps, leadtime=args.leadtime
            )
        if model_init is not None:
            predictions_init = _run_rollout_and_collect(
                model_init, device, input_batch, steps=args.steps, leadtime=args.leadtime
            )

        del input_batch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    input_data_for_plot = {
        'lat': lat.cpu() if isinstance(lat, torch.Tensor) else lat,
        'lon': lon.cpu() if isinstance(lon, torch.Tensor) else lon,
        'atmos_levels': atmos_levels,
    }

    variable = args.variable.strip()

    def _emit_plots(predictions, out_dir, tag_prefix):
        os.makedirs(out_dir, exist_ok=True)
        for step_i in range(args.steps):
            forecast_time = input_time + timedelta(hours=(step_i + 1) * args.leadtime)
            forecast_time_str = forecast_time.strftime("%Y-%m-%d %H:%M")

            prediction = predictions[step_i]
            ground_truth_batch = labels[step_i]
            ground_truth = {
                'surf_vars': ground_truth_batch.surf_vars,
                'atmos_vars': ground_truth_batch.atmos_vars,
                'atmos_levels': ground_truth_batch.metadata.atmos_levels,
            }

            plot_results(
                prediction,
                ground_truth,
                input_data_for_plot,
                forecast_time_str,
                out_dir,
                step_i,
                variable,
                codebook_size=args.codebook_size,
                tag_prefix=tag_prefix,
            )

    if want_trained and not want_init:
        _emit_plots(predictions_trained, args.output_dir, tag_prefix="Codebooksize")
    elif want_init and not want_trained:
        _emit_plots(predictions_init, args.output_dir, tag_prefix="Kmeans")
    else:
        _emit_plots(predictions_trained, os.path.join(args.output_dir, "trained"), tag_prefix="Codebooksize")
        _emit_plots(predictions_init, os.path.join(args.output_dir, "init"), tag_prefix="Kmeans")

if __name__ == "__main__":
    main()


