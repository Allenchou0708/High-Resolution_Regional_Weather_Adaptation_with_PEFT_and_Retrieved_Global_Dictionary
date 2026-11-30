import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime, timedelta
import argparse
import os
from dataset import Raw_ERA5, Global_ERA5, Global_ERA5_month
import sys
sys.path.append('./aurora')
from peft import LoraConfig, get_peft_model
from aurora.model.aurora import Aurora, AuroraSmall
from aurora.batch import Batch, Metadata
from aurora import rollout

def kelvin_to_celsius(temp_k):
    return temp_k - 273.15

def geopotential_to_height(z):
    return z / 9.80665

def get_batch(dataset, date, leadtime):
    start_time = dataset.start_time
    input_time = datetime.strptime(date, "%Y%m%d%H")
    target_time = input_time + timedelta(hours=leadtime)

    # index
    hours_diff = int((input_time - start_time).total_seconds() / 3600)
    dataset_index = hours_diff
    input_data, labels = dataset[dataset_index]

    for var_type in ['surf_vars', 'atmos_vars']:
        for var_name in input_data[var_type]:
            if var_type == 'surf_vars':
                input_data[var_type][var_name] = input_data[var_type][var_name].unsqueeze(0)
            else:  # atmos_vars
                input_data[var_type][var_name] = input_data[var_type][var_name].unsqueeze(0)

    return input_data, labels

def plot_results(prediction, ground_truth, input_data, forecast_time, output_dir, step=0, variable=None):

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
        # Plot all variables
        surf_vars_to_plot = ['2t', '10u', '10v', 'msl']
        atmos_vars_to_plot = ['t', 'u', 'v', 'q', 'z']
    else:
        # Parse variable name for pressure level (e.g., t_850, z_500)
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

        # Plot only the specified variable
        if var_name in ['2t', '10u', '10v', 'msl']:
            surf_vars_to_plot = [var_name]
            atmos_vars_to_plot = []
        elif var_name in ['t', 'u', 'v', 'q', 'z']:
            surf_vars_to_plot = []
            # Special handling for t_850 and z_500
            if variable == 't_850':
                atmos_vars_to_plot = ['t850']  # Use special t850 config
            elif variable == 'z_500':
                atmos_vars_to_plot = ['z500']  # Use special z500 config
            else:
                atmos_vars_to_plot = [var_name]
                # Store pressure level for later use
                if pressure_level is not None:
                    atmos_vars_to_plot.append(f"pressure_level_{pressure_level}")
        else:
            print(f"Warning: Variable '{var_name}' not found in available variables")
            return

    # Plot surface variables
    for var_name in surf_vars_to_plot:
        if var_name in prediction.surf_vars:
            import matplotlib.gridspec as gridspec
            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            # Use thinner, modern colorbars below the plots
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])  # below left/mid
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])  # below right
            for i, ax in enumerate([ax1, ax2, ax3]):
                ax.set_xlim([lon.min(), lon.max()])
                ax.set_ylim([lat.min(), lat.max()])
                gl = ax.gridlines(draw_labels=True)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_data = prediction.surf_vars[var_name][0].cpu().numpy()
            gt_data = ground_truth['surf_vars'][var_name][0].cpu().numpy()

            ######################################################################################
            # # 先取出 batch 和 time
            # pred_data = prediction.surf_vars[var_name][0, 0].cpu().numpy()  # shape: [720, 1440]
            # gt_data = ground_truth['surf_vars'][var_name][0, 0].cpu().numpy()

            # # 再切 patch
            # pred_data = pred_data[0:140, 0:180]  # shape: [140, 180]
            # gt_data = gt_data[0:140, 0:180]
            ######################################################################################

            # Handle time dimension - select the specific step
            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:  # batch dimension
                    pred_data = pred_data[0]
                else:  # time dimension
                    print(step)
                    print(pred_data.shape)
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:  # batch dimension
                    gt_data = gt_data[0]
                else:  # time dimension
                    gt_data = gt_data[step] if step < gt_data.shape[0] else gt_data[-1]

            print("pred_data shape before patch:", pred_data.shape)
            print("gt_data shape before patch:", gt_data.shape)

            config = surf_vars_config[var_name]

            if config['convert_func']:
                pred_data = config['convert_func'](pred_data)
                gt_data = config['convert_func'](gt_data)

            diff_data = pred_data - gt_data

            # prediction
            im1 = ax1.pcolormesh(lon, lat, pred_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax1.add_feature(cfeature.COASTLINE)
            ax1.add_feature(cfeature.BORDERS)
            ax1.gridlines(draw_labels=True)
            ax1.set_title('Prediction')

            # ground truth
            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title('Ground Truth')

            # difference
            # # Set vmax based on variable type
            # if variable == 'z_500':
            #     diff_vmax = 200
            # else:
            #     diff_vmax = 30
            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=30)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title('Difference |Pred - GT|')

            # colorbar for pred/gt
            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            # colorbar for diff
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            # Make colorbars less visually dominant
            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            # title
            plt.suptitle(f"{config['title']} - {forecast_time}", fontsize=18, fontweight='bold')

            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            filename = f"{output_dir}/{var_name}_{forecast_time}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            from PIL import Image
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")

    # Plot atmospheric variables
    for var_name in atmos_vars_to_plot:
        # Determine the actual variable name to check in prediction.atmos_vars
        if var_name == 't850':
            actual_var_name = 't'
        elif var_name == 'z500':
            actual_var_name = 'z'
        else:
            actual_var_name = var_name

        if actual_var_name in prediction.atmos_vars:
            # Determine pressure level for special cases
            level_idx = 0
            if var_name == 't850':
                # Use pressure level 850 for t850
                target_pressure = 850
                actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    # Convert to list if it's a tensor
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

                    # Find the closest level index based on actual pressure levels
                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    # Ensure level_idx is within bounds
                    max_levels = prediction.atmos_vars['t'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    # Fallback to default middle level
                    atmos_levels = prediction.atmos_vars['t'].shape[1]
                    level_idx = atmos_levels // 2
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            elif var_name == 'z500':
                # Use pressure level 500 for z500
                target_pressure = 500
                actual_levels = ground_truth.get('atmos_levels', None)
                if actual_levels is not None:
                    # Convert to list if it's a tensor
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

                    # Find the closest level index based on actual pressure levels
                    min_diff = float('inf')
                    for i, level in enumerate(actual_levels):
                        diff = abs(level - target_pressure)
                        if diff < min_diff:
                            min_diff = diff
                            level_idx = i

                    # Ensure level_idx is within bounds
                    max_levels = prediction.atmos_vars['z'].shape[1]
                    level_idx = min(level_idx, max_levels - 1)
                    level_idx = max(level_idx, 0)
                else:
                    # Fallback to default middle level
                    atmos_levels = prediction.atmos_vars['z'].shape[1]
                    level_idx = atmos_levels // 2
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            else:
                # Original logic for other variables
                if len(atmos_vars_to_plot) > 1 and any('pressure_level_' in item for item in atmos_vars_to_plot):
                    # Find the pressure level from the list
                    pressure_level = None
                    for item in atmos_vars_to_plot:
                        if 'pressure_level_' in item:
                            pressure_level = int(item.split('_')[-1])
                            break

                    if pressure_level is not None:
                        # Get actual pressure levels from the data
                        actual_levels = ground_truth.get('atmos_levels', None)
                        if actual_levels is not None:
                            # Convert to list if it's a tensor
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

                            # Find the closest level index based on actual pressure levels
                            level_idx = 0
                            min_diff = float('inf')
                            for i, level in enumerate(actual_levels):
                                diff = abs(level - pressure_level)
                                if diff < min_diff:
                                    min_diff = diff
                                    level_idx = i

                            # Ensure level_idx is within bounds
                            max_levels = prediction.atmos_vars[var_name].shape[1]
                            level_idx = min(level_idx, max_levels - 1)
                            level_idx = max(level_idx, 0)
                        else:
                            # Fallback to default middle level
                            atmos_levels = prediction.atmos_vars[var_name].shape[1]
                            level_idx = atmos_levels // 2
                            # Ensure level_idx is within bounds
                            level_idx = min(level_idx, atmos_levels - 1)
                            level_idx = max(level_idx, 0)
                    else:
                        # Default to middle level
                        atmos_levels = prediction.atmos_vars[var_name].shape[1]
                        level_idx = atmos_levels // 2
                        # Ensure level_idx is within bounds
                        level_idx = min(level_idx, atmos_levels - 1)
                        level_idx = max(level_idx, 0)
                else:
                    # Default to middle level
                    atmos_levels = prediction.atmos_vars[var_name].shape[1]
                    level_idx = atmos_levels // 2
                    # Ensure level_idx is within bounds
                    level_idx = min(level_idx, atmos_levels - 1)
                    level_idx = max(level_idx, 0)

            import matplotlib.gridspec as gridspec
            fig = plt.figure(figsize=(18, 6))
            gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1], wspace=0.32)
            ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
            ax2 = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
            ax3 = fig.add_subplot(gs[0, 2], projection=ccrs.PlateCarree())
            # Use thinner, modern colorbars below the plots
            cax1 = fig.add_axes([0.30, 0.06, 0.16, 0.018])  # below left/mid
            cax2 = fig.add_axes([0.54, 0.06, 0.16, 0.018])  # below right
            for i, ax in enumerate([ax1, ax2, ax3]):
                ax.set_xlim([lon.min(), lon.max()])
                ax.set_ylim([lat.min(), lat.max()])
                gl = ax.gridlines(draw_labels=False)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = False
                gl.bottom_labels = False
                gl.xlabel_style = {'size': 4}
                gl.ylabel_style = {'size': 4}

            pred_data = prediction.atmos_vars[actual_var_name][0, level_idx].cpu().numpy()
            gt_data = ground_truth['atmos_vars'][actual_var_name][0, level_idx].cpu().numpy()

            #####################################################################################################
            # global data -> regional slicing after reducing to (T, H, W) or (H, W)
            # y_slice = slice(200, 340)
            # x_slice = slice(400, 580)
            # # prediction slicing
            # if pred_data.ndim == 3:       # (T, H, W)
            #     pred_data = pred_data[:, y_slice, x_slice]
            # elif pred_data.ndim == 2:     # (H, W)
            #     pred_data = pred_data[y_slice, x_slice]
            # # ground truth slicing
            # if gt_data.ndim == 3:         # (T, H, W)
            #     gt_data = gt_data[:, y_slice, x_slice]
            # elif gt_data.ndim == 2:       # (H, W)
            #     gt_data = gt_data[y_slice, x_slice]
            #####################################################################################################

            # Handle time dimension - select the specific step
            if pred_data.ndim == 3:
                if pred_data.shape[0] == 1:  # batch dimension
                    pred_data = pred_data[0]
                else:  # time dimension
                    pred_data = pred_data[step] if step < pred_data.shape[0] else pred_data[-1]
            if gt_data.ndim == 3:
                if gt_data.shape[0] == 1:  # batch dimension
                    gt_data = gt_data[0]
                else:  # time dimension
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
            ax1.set_title(f'Prediction (Level {level_idx})')

            # ground truth
            im2 = ax2.pcolormesh(lon, lat, gt_data, cmap=config['cmap'],
                                vmin=config['vmin'], vmax=config['vmax'])
            ax2.add_feature(cfeature.COASTLINE)
            ax2.add_feature(cfeature.BORDERS)
            ax2.gridlines(draw_labels=True)
            ax2.set_title(f'Ground Truth (Level {level_idx})')

            # difference
            # Set vmax based on variable type
            if variable == 'z_500':
                diff_vmax = 200
            else:
                diff_vmax = 30
            im3 = ax3.pcolormesh(lon, lat, np.abs(diff_data), cmap='binary',
                                vmin=0, vmax=diff_vmax)
            ax3.add_feature(cfeature.COASTLINE)
            ax3.add_feature(cfeature.BORDERS)
            ax3.gridlines(draw_labels=True)
            ax3.set_title(f'Difference |Pred - GT| (Level {level_idx})')

            # colorbar for pred/gt
            fig.colorbar(im1, cax=cax1, orientation='horizontal')
            # colorbar for diff
            fig.colorbar(im3, cax=cax2, orientation='horizontal')

            # Make colorbars less visually dominant
            for cax in [cax1, cax2]:
                cax.tick_params(labelsize=10, length=2)
                cax.set_title("", fontsize=10)

            plt.suptitle(f"{config['title']} - {forecast_time}", fontsize=18, fontweight='bold')
            plt.subplots_adjust(left=0.04, right=0.97, top=0.92, bottom=0.12, wspace=0.18)
            if var_name in ['t850', 'z500']:
                filename = f"{output_dir}/{variable}_{forecast_time}.png"
            else:
                filename = f"{output_dir}/{var_name}_level{level_idx}_{forecast_time}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            from PIL import Image
            img = Image.open(filename).convert('RGB')
            img.save(filename)
            plt.close()
            print(f"Saved: {filename}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_dir', type = str, help = "root dir path of the dataset", required=True)
    parser.add_argument('--output_dir', type=str, default='plots', help='Output directory for plots')
    parser.add_argument('--leadtime', type=int, default=6, help='Lead time in hours')
    parser.add_argument('--steps', type=int, default=4, help='Number of forecast steps')
    parser.add_argument('--checkpoint_path', type=str, default='lora-128-256-1e4-cosine_warmup_12.pth', help='Model checkpoint path')
    parser.add_argument('--date', type=str, required=True, help='Input date in YYYYMMDDHH format')
    parser.add_argument('--variable', type=str, required=True, help='Single variable to predict/plot (e.g. "2t" or "z500" or "t850")')
    parser.add_argument('--model_type', type=str, default='lora', choices=['lora', 'full_finetune'], help='Model type: lora (PEFT LoRA) or full_finetune')

    args = parser.parse_args()

    variable = args.variable.strip()
    print(f"Variable to predict/plot: {variable}")

    os.makedirs(args.output_dir, exist_ok=True)

    #############################################################
    dataset = Raw_ERA5(split='plot', root=args.root_dir, leadtime=args.leadtime, step=args.steps)
    # dataset = Global_ERA5_month(split='test', root=args.root_dir, leadtime=args.leadtime, step=args.steps)
    #############################################################

    # model - initialize based on model type
    if args.model_type == 'lora':
        # For LoRA models, use PEFT configuration
        model = AuroraSmall(
            use_lora=False,  # Don't use Aurora's built-in LoRA
            autocast=True,
        )
        model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False)

        peft_config = LoraConfig(
            target_modules=["proj", "qkv"],
            inference_mode=True,
            r=128,  # Match the checkpoint's r value
            lora_alpha=256,  # Match the checkpoint's alpha value
            lora_dropout=0.1,
            use_rslora=True,
        )
        model = get_peft_model(model, peft_config)
        model.configure_activation_checkpointing()
    else:
        # For full-finetune models, use standard Aurora model
        model = AuroraSmall(
            use_lora=False,  # Don't use Aurora's built-in LoRA
            autocast=True,
        )
        model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False)

    try:
        # First try with weights_only=True for security
        checkpoint_weights = torch.load(args.checkpoint_path, weights_only=True)
        print(f"[Info] Successfully loaded checkpoint with weights_only=True")
        # Check if it's a full checkpoint structure
        if isinstance(checkpoint_weights, dict) and 'model_state_dict' in checkpoint_weights:
            checkpoint_weights = checkpoint_weights['model_state_dict']
            print(f"[Info] Extracted model_state_dict from full checkpoint")
    except Exception as e:
        print(f"[Warning] weights_only=True failed: {e}")
        print(f"[Info] Trying with weights_only=False (trusted source)")
        # Fallback to weights_only=False for trusted checkpoints
        checkpoint_weights = torch.load(args.checkpoint_path, weights_only=False)
        # Extract only the model state dict if it's a full checkpoint
        if isinstance(checkpoint_weights, dict) and 'model_state_dict' in checkpoint_weights:
            checkpoint_weights = checkpoint_weights['model_state_dict']
            print(f"[Info] Extracted model_state_dict from full checkpoint")

    # Debug: Print some checkpoint keys to understand the structure
    # print(f"[Debug] Checkpoint keys examples:")
    # checkpoint_keys = list(checkpoint_weights.keys())
    # for i, key in enumerate(checkpoint_keys[:10]):
    #     print(f"  {i}: {key}")

    # Debug: Print some model keys to understand the expected structure
    # print(f"[Debug] Model keys examples:")
    # model_keys = list(model.state_dict().keys())
    # for i, key in enumerate(model_keys[:10]):
    #     print(f"  {i}: {key}")

    # Create weight mapping to handle namespace mismatch
    mapped_weights = {}
    for key, value in checkpoint_weights.items():
        if args.model_type == 'lora':
            # For LoRA models, handle PEFT naming patterns
            if key.startswith('base_model.model.'):
                # Already has the expected prefix
                new_key = key
            elif key.startswith('model.'):
                # Has 'model.' prefix but missing 'base_model.'
                new_key = f'base_model.{key}'
            elif key.startswith('encoder.'):
                # Has 'encoder.' prefix but missing 'base_model.model.'
                new_key = f'base_model.model.{key}'
            else:
                # No prefix, add the full expected prefix
                new_key = f'base_model.model.{key}'
        else:
            # For full-finetune models, handle different naming patterns
            if key.startswith('base_model.model.'):
                # Remove the base_model.model prefix for full-finetune models
                new_key = key.replace('base_model.model.', '')
            elif key.startswith('model.'):
                # Remove the model prefix
                new_key = key.replace('model.', '')
            elif key.startswith('encoder.'):
                # Keep encoder prefix as is (model expects this format)
                new_key = key
            elif key.startswith('backbone.'):
                # Keep backbone prefix
                new_key = key
            elif key.startswith('decoder.'):
                # Keep decoder prefix
                new_key = key
            elif key.startswith('surf_mlp.'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('atmos_mlp.'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('pos_embed.'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('surf_norm.'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('atmos_norm.'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('atmos_latents'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            elif key.startswith('surf_level_encoding'):
                # Add encoder prefix
                new_key = f'encoder.{key}'
            else:
                # Keep as is for other keys
                new_key = key

        mapped_weights[new_key] = value

    missing_keys, unexpected_keys = model.load_state_dict(mapped_weights, strict=False)

    print(f"[Checkpoint Loading Info]")
    print(f"Missing keys (model has but checkpoint doesn't): {len(missing_keys)}")
    if missing_keys:
        print(f"  Examples: {missing_keys[:5]}")
    print(f"Unexpected keys (checkpoint has but model doesn't): {len(unexpected_keys)}")
    if unexpected_keys:
        print(f"  Examples: {unexpected_keys[:5]}")

    model.eval()

    # Handle model-specific post-processing
    if args.model_type == 'lora':
        # For PEFT models, we need to merge LoRA weights for inference
        print(f"[Info] Merging LoRA weights for inference...")
        model = model.merge_and_unload()
    else:
        # For full-finetune models, no additional processing needed
        print(f"[Info] Full-finetune model loaded, no additional processing needed")

    # Move model to CPU for inference (if not already on CPU)
    device = torch.device('cpu')
    model = model.to(device)
    print(f"[Info] Model moved to {device}")

    checkpoint_name = os.path.basename(args.checkpoint_path)
    print(f"[Notify] checkpoint={checkpoint_name}")

    # get batch
    input_data, labels = get_batch(dataset, args.date, args.leadtime)

    # predict
    with torch.no_grad():
        # input_data -> Batch
        static_vars = {}
        if "static_vars" in input_data:
            for k in ["z", "slt", "lsm"]:
                if k in input_data["static_vars"]:
                    var_data = input_data["static_vars"][k]
                    # static_vars -> (H, W)
                    if isinstance(var_data, (list, np.ndarray, torch.Tensor)):
                        if hasattr(var_data, '__len__') and len(var_data) > 0:
                            static_vars[k] = var_data[0] if isinstance(var_data[0], (np.ndarray, torch.Tensor)) else var_data
                        else:
                            static_vars[k] = var_data
                    else:
                        static_vars[k] = var_data

                    if not isinstance(static_vars[k], torch.Tensor):
                        static_vars[k] = torch.tensor(static_vars[k], dtype=torch.float32)

                    if static_vars[k].dim() == 1:  # (W,) - only lon
                        # -> (H, W)
                        ##############################################################
                        H = 140  # lat
                        # H = 720 # global
                        ##############################################################
                        W = static_vars[k].shape[0]  # lon
                        static_vars[k] = static_vars[k].unsqueeze(0).expand(H, W)
                    elif static_vars[k].dim() == 3:  # (B, H, W)
                        static_vars[k] = static_vars[k][0]
                    elif static_vars[k].dim() == 4:  # (B, T, H, W)
                        static_vars[k] = static_vars[k][0, 0]

        if "lat" in input_data:
            lat_data = input_data["lat"]
            if isinstance(lat_data, (list, np.ndarray, torch.Tensor)):
                if hasattr(lat_data, '__len__') and len(lat_data) > 0:
                    if isinstance(lat_data[0], (np.ndarray, torch.Tensor)):
                        lat = lat_data[0]
                    else:
                        lat = lat_data
                else:
                    lat = lat_data
            else:
                lat = lat_data
        else:
            lat = torch.linspace(90, -90, 140)

        if "lon" in input_data:
            lon_data = input_data["lon"]
            if isinstance(lon_data, (list, np.ndarray, torch.Tensor)):
                if hasattr(lon_data, '__len__') and len(lon_data) > 0:
                    if isinstance(lon_data[0], (np.ndarray, torch.Tensor)):
                        lon = lon_data[0]
                    else:
                        lon = lon_data
                else:
                    lon = lon_data
            else:
                lon = lon_data
        else:
            lon = torch.linspace(0, 360, 180, endpoint=False)

        if not isinstance(lat, torch.Tensor):
            lat = torch.tensor(lat, dtype=torch.float32)
        if not isinstance(lon, torch.Tensor):
            lon = torch.tensor(lon, dtype=torch.float32)

        if lat.dim() == 0 or lat.shape[0] == 1:
            lat = torch.linspace(90, -90, 140, dtype=torch.float32)
        elif lat.dim() == 2:  # (H, W)
            lat = lat[:, 0]

        if lon.dim() == 0 or lon.shape[0] == 1:
            lon = torch.linspace(0, 359.5, 180, dtype=torch.float32)
        elif lon.dim() == 2:  # (H, W)
            lon = lon[0, :]

        if lat.dim() != 1:
            lat = lat.flatten()
        if lon.dim() != 1:
            lon = lon.flatten()

        #############################################################
        # regional
        if lat.shape[0] != 140:
            lat = torch.linspace(90, -90, 140, dtype=torch.float32)
        if lon.shape[0] != 180:
            lon = torch.linspace(0, 359.5, 180, dtype=torch.float32)
        #############################################################

        # robust atmos_levels
        atmos_levels = ()
        if "atmos_levels" in input_data:
            al = input_data["atmos_levels"]
            if isinstance(al, torch.Tensor):
                if al.ndim == 0:
                    atmos_levels = (int(al.item()),)
                elif al.ndim == 1:
                    atmos_levels = tuple(int(x.item()) for x in al)
                elif al.ndim > 1:
                    atmos_levels = tuple(int(x.item()) for x in al[0])
            elif isinstance(al, (list, tuple)):
                if len(al) == 0:
                    atmos_levels = ()
                elif isinstance(al[0], (list, tuple, np.ndarray, torch.Tensor)):
                    atmos_levels = tuple(int(x) for x in al[0])
                else:
                    atmos_levels = tuple(int(x) for x in al)
            elif isinstance(al, np.ndarray):
                if al.ndim == 0:
                    atmos_levels = (int(al.item()),)
                elif al.ndim == 1:
                    atmos_levels = tuple(int(x) for x in al)
                elif al.ndim > 1:
                    atmos_levels = tuple(int(x) for x in al[0])
        # time
        if "time" in input_data:
            time_data = input_data["time"]
            if isinstance(time_data, str):
                # -> datetime
                times = [datetime.strptime(time_data, "%Y%m%d%H")]
            elif isinstance(time_data, (list, tuple)):
                times = []
                for t in time_data:
                    if isinstance(t, str):
                        times.append(datetime.strptime(t, "%Y%m%d%H"))
                    else:
                        times.append(t)
            else:
                times = [time_data] if not isinstance(time_data, (list, tuple)) else time_data
        else:
            times = [datetime.now()]

        surf_vars = {}
        if "surf_vars" in input_data:
            for k, v in input_data["surf_vars"].items():
                if not isinstance(v, torch.Tensor):
                    surf_vars[k] = torch.tensor(v, dtype=torch.float32)
                else:
                    surf_vars[k] = v
                # (B, T, H, W)
                if surf_vars[k].dim() == 2:  # (H, W)
                    surf_vars[k] = surf_vars[k].unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                elif surf_vars[k].dim() == 3:  # (T, H, W)
                    surf_vars[k] = surf_vars[k].unsqueeze(0)  # (1, T, H, W)

        atmos_vars = {}
        if "atmos_vars" in input_data:
            for k, v in input_data["atmos_vars"].items():
                if not isinstance(v, torch.Tensor):
                    atmos_vars[k] = torch.tensor(v, dtype=torch.float32)
                else:
                    atmos_vars[k] = v
                # (B, T, C, H, W)
                if atmos_vars[k].dim() == 3:  # (C, H, W)
                    atmos_vars[k] = atmos_vars[k].unsqueeze(0).unsqueeze(0)  # (1, 1, C, H, W)
                elif atmos_vars[k].dim() == 4:  # (T, C, H, W)
                    atmos_vars[k] = atmos_vars[k].unsqueeze(0)  # (1, T, C, H, W)

        batch_input = Batch(
            surf_vars=surf_vars,
            static_vars=static_vars,
            atmos_vars=atmos_vars,
            metadata=Metadata(
                lat=lat,
                lon=lon,
                time=times,
                atmos_levels=atmos_levels,
            )
        )

        predictions = list(rollout(model, batch_input, steps=args.steps, leadtime=args.leadtime))

    # time
    input_time = datetime.strptime(args.date, "%Y%m%d%H")
    target_time = input_time + timedelta(hours=args.leadtime)

    # plot
    for step in range(args.steps):
        forecast_time = input_time + timedelta(hours=(step+1)*args.leadtime)
        forecast_time_str = forecast_time.strftime("%Y-%m-%d %H:%M")

        print(f"\nStep {step+1}: Forecast time = {forecast_time_str}")

        prediction = predictions[step]
        ground_truth = labels[step]

        if isinstance(ground_truth, dict) and 'time' in ground_truth:
            correct_time = input_time + timedelta(hours=(step+1)*args.leadtime)
            correct_time_str = correct_time.strftime("%Y%m%d%H")

            if isinstance(ground_truth['time'], (list, tuple)):
                if len(ground_truth['time']) > step:
                    ground_truth['time'][step] = correct_time_str
                else:
                    ground_truth['time'] = [correct_time_str]
            else:
                ground_truth['time'] = [correct_time_str]

            print(f"Corrected ground truth time: {correct_time_str}")
        else:
            print(f"Ground truth time: {ground_truth.get('time', 'Unknown')}")

        plot_results(prediction, ground_truth, input_data, forecast_time_str, args.output_dir, step, variable)

if __name__ == "__main__":
    main()