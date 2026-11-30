import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature # needed for coastlines
from datetime import datetime, timedelta

from peft import LoraConfig, get_peft_model
from aurora.model.aurora import AuroraSmall, Aurora, AuroraHighRes
from aurora.batch import Batch, Metadata
from aurora import rollout

# ← Change this if you want to use HRRR instead
from dataset_ph import Raw_ERA5    
from dataset_hrrr import HRRR
import sys

"""
    Input : model checkpoint and selected t
    Output : each var prediction on the map
"""

import argparse

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="era5",
                        choices=["era5", "hrrr"],
                        help="Dataset to use")

    parser.add_argument("--model_name", type=str, default="divergence_model",
                        help="Name of the selected model")

    parser.add_argument("--checkpoint_num", type=str, default="49",
                        help="Checkpoint number to load")

    parser.add_argument("--leadtime", type=int, default=6,
                        help="Leadtime for prediction")

    parser.add_argument("--steps", type=int, default=1,
                        help="Number of steps")

    parser.add_argument("--date", type=str, default="2022060112",
                        help="Datetime string, e.g. 2022060112")

    parser.add_argument('--dev', action='store_true', help='Use dev plot')
    parser.add_argument('--lora_finetune', action='store_true', help='Use lora model')
    parser.add_argument('--zero_shot', action='store_true', help='Use zero shot model')
    parser.add_argument('--patch_size', type = int, default=4)
    parser.add_argument('--aurora_model', type=str, choices=["small", "big", "highres"] ,required=True, help='Type of the model')


    args = parser.parse_args()
    return args

# -------------------------------------------------
# Unit conversions
# -------------------------------------------------
def kelvin_to_celsius(x): return x - 273.15
def geopotential_to_height(x): return x / 9.80665




# -------------------------------------------------
# Build Batch object from your Raw_ERA5 loader
# -------------------------------------------------
def make_batch(input_data):

    lat = input_data["lat"].float()
    lon = input_data["lon"].float()

    # ---------------- Surface vars ----------------
    surf_vars = {}
    for k, v in input_data["surf_vars"].items():
        t = v.float()                 # (T,H,W)
        if t.ndim == 3:
            t = t.unsqueeze(0)        # → (1,T,H,W)
        surf_vars[k] = t

    # ---------------- Atmos vars ----------------
    atmos_vars = {}
    for k, v in input_data["atmos_vars"].items():
        t = v.float()                 # (T,C,H,W)
        if t.ndim == 4:
            t = t.unsqueeze(0)        # → (1,T,C,H,W)
        atmos_vars[k] = t

    # ---------------- Static vars ----------------
    static_vars = {}
    for k, v in input_data["static_vars"].items():
        static_vars[k] = v.float()    # shape (H,W)

    # ---------------- Atmos levels ----------------
    atmos_levels = input_data["atmos_levels"]
    if isinstance(atmos_levels, torch.Tensor):
        atmos_levels = tuple(int(x.item()) for x in atmos_levels)

    # ---------------- Time (datetime) ----------------
    t = datetime.strptime(input_data["time"], "%Y%m%d%H")

    batch = Batch(
        surf_vars=surf_vars,
        atmos_vars=atmos_vars,
        static_vars=static_vars,
        metadata=Metadata(
            lat=lat,
            lon=lon,
            time=[t],
            atmos_levels=atmos_levels,
        )
    )
    return batch


# -------------------------------------------------
# FIXED PLOTTING FUNCTION (aligned + correct extent)
# -------------------------------------------------
def plot_map(lat, lon, pred, gt, title, fname, vmin=None, vmax=None):

    lat = np.array(lat)
    lon = np.array(lon)

    fig, axes = plt.subplots(
        1, 3, figsize=(20, 6),
        subplot_kw={"projection": ccrs.PlateCarree()}
    )

    labels = ["Prediction", "Ground Truth", "Diff |Pred-GT|"]
    extent = [lon.min(), lon.max(), lat.min(), lat.max()] # refine the map to certain region like TW, USA

    for ax in axes:
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        ax.add_feature(cfeature.COASTLINE, linewidth=0.6) # use Cartopy to draw coastline
        ax.add_feature(cfeature.BORDERS, linewidth=0.4) # use Catropy to draw border between nation

        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="gray", alpha=0.6)
        gl.top_labels = True
        gl.right_labels = False
        gl.bottom_labels = False
        gl.left_labels = True

    diff = np.abs(pred - gt)

    if vmin is None:
        vmin = min(pred.min(), gt.min())
    if vmax is None:
        vmax = max(pred.max(), gt.max())

    im_pred = axes[0].pcolormesh(lon, lat, pred, cmap="RdBu_r", vmin=vmin, vmax=vmax)
    im_gt   = axes[1].pcolormesh(lon, lat, gt,  cmap="RdBu_r", vmin=vmin, vmax=vmax)
    im_diff = axes[2].pcolormesh(lon, lat, diff, cmap="Greys")

    axes[0].set_title(labels[0])
    axes[1].set_title(labels[1])
    axes[2].set_title(labels[2])

    # ------------- Consistent bottom colorbars -------------
    cax_pred = fig.add_axes([0.15, 0.12, 0.18, 0.02])
    cax_gt   = fig.add_axes([0.41, 0.12, 0.18, 0.02])
    cax_diff = fig.add_axes([0.67, 0.12, 0.18, 0.02])

    fig.colorbar(im_pred, cax=cax_pred, orientation='horizontal')
    fig.colorbar(im_gt,   cax=cax_gt,   orientation='horizontal')
    fig.colorbar(im_diff, cax=cax_diff, orientation='horizontal')

    fig.suptitle(title, fontsize=20, fontweight="bold")

    fig.subplots_adjust(top=0.86, wspace=0.15, left=0.02, right=0.98)
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print("[Saved]", fname)


# -------------------------------------------------
# Main inference + visualization
# -------------------------------------------------
def main():

    args = parse_args()

    selected_dataset = args.dataset
    selected_model_name = args.model_name
    selected_checkpoint_num = args.checkpoint_num
    leadtime = args.leadtime
    steps = args.steps
    date = args.date

    if args.dev : 
        if args.patch_size == 10 : 
            this_crop_size = (100, 180)
        elif args.patch_size == 30 :
            this_crop_size = (120, 180)
        elif args.patch_size == 4 :
            this_crop_size = (132, 224)
    else :
        if args.patch_size == 10 : 
            this_crop_size = (1050, 1790)
        elif args.patch_size == 30 :
            this_crop_size = (1020, 1770)
        elif args.patch_size == 4 :
            this_crop_size = (1056, 1796)

    if selected_dataset == "era5" : 
        root =  "/home/aimlab/13level_local" # NTU
        checkpoint_path = f"/home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/weights_era5_us/{selected_model_name}/checkpoint_{selected_checkpoint_num}.pth" # NTU
        outdir = f"plots/plots_era5_us/{selected_model_name}"
        dataset = Raw_ERA5(split="test", root=root, leadtime=leadtime, step=steps)

    elif selected_dataset == "hrrr" : 
        root = "/home/oopd1011/aurora/hrrr_nc_check/" # 115
        checkpoint_path = f"/home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/weights_hrrr/{selected_model_name}/checkpoint_{selected_checkpoint_num}.pth" # 115

        # root = "/home/aimlab/ylchou109/data_transmit/little_hrrr" # NTU
        # checkpoint_path = f"/home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/weights_hrrr/{selected_model_name}/checkpoint_{selected_checkpoint_num}.pth" # NTU
        outdir = f"plots/plots_hrrr_us/{selected_model_name}"

        dataset = HRRR(split="test", root=root, leadtime=leadtime, step=steps, crop_size=this_crop_size, use_month=True) # 528, 896 # 132, 224
    else : 
        raise ValueError(f"Unknown dataset type: {selected_dataset}")
    
    os.makedirs(outdir, exist_ok=True)

    start = dataset.start_time
    input_time = datetime.strptime(date, "%Y%m%d%H")
    idx = int((input_time - start).total_seconds() / 3600)

    input_data, labels = dataset[idx]

    batch_input = make_batch(input_data)

    # Load model

    if args.aurora_model == "small":
        model = AuroraSmall(use_lora=False, autocast=True)
        model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=True)
    elif args.aurora_model == "big":
        model = Aurora(
            use_lora=False,
            autocast=True
        )
    elif args.aurora_model == "highres":
        model = AuroraHighRes(
            use_lora=False,
            autocast=True,
            patch_size=args.patch_size
        )
        model.load_checkpoint("microsoft/aurora", "aurora-0.1-finetuned.ckpt", strict=False)
    else : 
        raise ValueError("Invalid aurora_model. Choose from ['small', 'big', 'highres']")


    if args.zero_shot :
        pass
    else :
        ckpt = torch.load(checkpoint_path, weights_only=False)
        if "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
            
        if args.lora_finetune : 
            lora_cfg = LoraConfig(
                target_modules=["proj", "qkv"],
                inference_mode=True,
                r=128,
                lora_alpha=256,
                lora_dropout=0.1,
            )
            model = get_peft_model(model, lora_cfg)

            mapped = {}
            for k, v in ckpt.items():
                if not k.startswith("base_model.model."):
                    mapped[f"base_model.model.{k}"] = v
                else:
                    mapped[k] = v

            missing, unexpected = model.load_state_dict(mapped, strict=True)
            print("Missing keys:", missing) # model 有 key 沒有
            print("Unexpected keys:", unexpected) # key 有 model 沒有

            model = model.merge_and_unload()
            
        else : 
            
            mapped = {}
            for k, v in ckpt.items():
                mapped[k] = v

            missing, unexpected = model.load_state_dict(mapped, strict=True)
            print("Missing keys:", missing) # model 有 key 沒有
            print("Unexpected keys:", unexpected) # key 有 model 沒有


    model.eval().cpu()

    # 這個是 rollout 的用法嗎? 只要這樣就可以 rollout steps 次?
    preds = list(rollout(model, batch_input, steps=steps))


    pred = preds[0]
    gt   = labels[0]

    lat = input_data["lat"].numpy()
    lon = input_data["lon"].numpy()

    # ---------------- Variables to plot ----------------
    VARS = {
        "2t": ("surf_vars", kelvin_to_celsius, None),
        "10u": ("surf_vars", None, None),
        "10v": ("surf_vars", None, None),
        "t850": ("atmos_vars", kelvin_to_celsius, 850),
        "z500": ("atmos_vars", geopotential_to_height, 500),
    }

    for vname, (vtype, convert, target_level) in VARS.items():

        if vtype == "surf_vars":
            pred_v = pred.surf_vars[vname][0, 0].cpu().detach().numpy()
            gt_v   = gt["surf_vars"][vname][0].cpu().detach().numpy()

        else:
            levels = np.array(input_data["atmos_levels"])
            idx_lv = np.argmin(np.abs(levels - target_level))
            key = vname[0]   # t850 → t, z500 → z

            pred_v = pred.atmos_vars[key][0, 0, idx_lv].cpu().detach().numpy()
            gt_v   = gt["atmos_vars"][key][0, idx_lv].cpu().detach().numpy()

        if convert:
            pred_v = convert(pred_v)
            gt_v = convert(gt_v)
            # 這兩個 conversion 在做甚麼呢?

        fname = f"{outdir}/{vname}_{date}.png"
        plot_map(lat, lon, pred_v, gt_v, f"{vname.upper()} - {date}", fname)


if __name__ == "__main__":
    main()