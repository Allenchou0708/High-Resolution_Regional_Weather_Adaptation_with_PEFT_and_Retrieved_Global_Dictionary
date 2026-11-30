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

# -------------------------------------------------
# Unit conversions
# -------------------------------------------------
def kelvin_to_celsius(x): return x - 273.15
def geopotential_to_height(x): return x / 9.80665





# -------------------------------------------------
# FIXED PLOTTING FUNCTION (aligned + correct extent)
# -------------------------------------------------
def plot_map(lat, lon, pred, gt, title, fname, vmin=None, vmax=None):

    lat = np.array(lat)
    lon = np.array(lon)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6), subplot_kw={"projection": ccrs.PlateCarree()})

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

    vmin = min(pred.min(), gt.min()) if vmin is None else vmin
    vmax = max(pred.max(), gt.max()) if vmax is None else vmax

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

    outdir = f"plots/plots_hrrr_us/{selected_model_name}"    
    os.makedirs(outdir, exist_ok=True)

    preds = list(rollout(model, batch_input, steps=steps))


    pred = preds[0]
    gt   = labels[0]

    lat = input_data["lat"].numpy()
    lon = input_data["lon"].numpy()

    # ---------------- Variables to plot ----------------
    VARS = {
        "2t": ("surf_vars", kelvin_to_celsius, None),
        "10u": ("surf_vars", None, None),
        # "10v": ("surf_vars", None, None),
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


