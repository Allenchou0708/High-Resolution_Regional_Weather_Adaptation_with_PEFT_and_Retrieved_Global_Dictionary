import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import glob
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta
from tqdm import tqdm
from netCDF4 import Dataset
import sys
import os
import argparse


# 是不是要反過來
pressure_level = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]

CWA_var_to_Aurora_var = {
    "T2" : "t2m",
    "umet10" : "u10",
    "vmet10" : "v10",
    "PSFC" : "msl",
    "tk_p" : "t",
    "umet_p" : "u",
    "vmet_p" : "v",
    "QVAPOR_p" : "q",
    "z_p" : "z",
    "z" : "z",
    "lsm" : "lsm",
    "slt" : "slt",
}


"""
inputs : 
r = regrid, o = original
arr = array, o_lat = lat array, o_lon = lon array


outputs : 

"""

# original / both


def draw_on_map(r_arr, o_arr, r_lat, r_lon, o_lat, o_lon, output_filename, showed_key):

    rect_lon_min, rect_lon_max, rect_lat_min, rect_lat_max = np.min(r_lon), np.max(r_lon), np.min(r_lat), np.max(r_lat)

    # adjust original arr (because upside-down)

    # o_lat = o_lat[::-1, :]
    # o_lon = o_lon[::-1, :]
    # o_arr = o_arr[::-1, :]


    # Coordinate transform
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(1, 2, figsize=(20, 8), subplot_kw={'projection': proj})

    # use the same range for drawing
    vmin = min(o_arr.min(), r_arr.min())
    vmax = max(o_arr.max(), r_arr.max())

    # ---- PLOT ----
    # Step 6. 統整範圍數值
    # 改名稱
    olat_min = np.min(o_lat)
    olat_max = np.max(o_lat)
    olon_min = np.min(o_lon)
    olon_max = np.max(o_lon)

    ax[0].set_title(f"Original CWA : {showed_key}")
    ax[1].set_title(f"Regrid CWA : {showed_key}")
    

    ax[0].set_extent([olon_min, olon_max, olat_min, olat_max], crs=proj)
    ax[1].set_extent([rect_lon_min, rect_lon_max, rect_lat_min, rect_lat_max], crs=proj)

    # Add coastline and borders
    ax[0].coastlines(resolution='50m', linewidth=1)
    ax[0].add_feature(cfeature.BORDERS, linewidth=0.8)
    ax[1].coastlines(resolution='50m', linewidth=1)
    ax[1].add_feature(cfeature.BORDERS, linewidth=0.8)

    # print(f"o_lon.shape = {o_lon.shape}, o_lat.shape = {o_lat.shape}")
    # print(f"r_lon.shape = {r_lon.shape}, r_lat.shape = {r_lat.shape}")
    # print(f"r_arr.shape = {r_arr.shape}")


    r_lon, r_lat = np.meshgrid(r_lon, r_lat)

    # Plot domain using pcolormesh to match grid shape
    # return colormap
    pcm0 = ax[0].pcolormesh(o_lon, o_lat, o_arr, transform=proj, alpha=0.3, vmin=vmin, vmax=vmax, cmap='coolwarm')
    pcm1 = ax[1].pcolormesh(r_lon, r_lat, r_arr, transform=proj, alpha=0.3, vmin=vmin, vmax=vmax, cmap='coolwarm')

    # Draw the rectangle boundary
    
    # xs = [rect_lon_min, rect_lon_max, rect_lon_max, rect_lon_min, rect_lon_min]
    # ys = [rect_lat_min, rect_lat_min, rect_lat_max, rect_lat_max, rect_lat_min]
    # ax[0].plot(xs, ys, transform=proj, color='red', linewidth=2)


    fig.colorbar(pcm1, ax=ax.ravel().tolist(), orientation='horizontal', fraction=0.05, pad=0.05)

    # 儲存
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Map saved as: {output_filename}")



def read_data_and_draw(regrid_data_root, original_data_root, output_root):


    regrid_ncfile_path = f"{regrid_data_root}/cwa_static_regrided.nc"
    original_ncfile_path = f"{original_data_root}/cwa_static_original.nc"

    # print(f"regrid_ncfile_path = {regrid_ncfile_path}")
    # print(f"original_ncfile_path = {original_ncfile_path}")

    """
        Read static Vars and Draw
    """

    if os.path.exists(regrid_ncfile_path) and os.path.exists(original_ncfile_path):
        regrid_sfc_file = xr.open_dataset(regrid_ncfile_path)
        original_sfc_file = xr.open_dataset(original_ncfile_path)
        selected_static_key = ["z", "lsm", "slt"]

        for static_key in selected_static_key : 

            output_path = f"{output_root}/static"
            # print(f"output_path = {output_path}")
            os.makedirs(output_path ,exist_ok=True)

            regrid_arr = regrid_sfc_file[static_key].values[0]
            original_arr = original_sfc_file[static_key].values[0]
            r_lat, r_lon = regrid_sfc_file["latitude"].values, regrid_sfc_file["longitude"].values
            o_lat, o_lon = original_sfc_file["latitude"].values, original_sfc_file["longitude"].values

            # print(f"regrid_arr.shape = {regrid_arr.shape}")
            # print(f"original_arr.shape = {original_arr.shape}")
            # print(f"r_lat.shape = {r_lat.shape}")
            # print(f"r_lon.shape = {r_lon.shape}")
            # print(f"o_lat.shape = {o_lat.shape}")
            # print(f"o_lon.shape = {o_lon.shape}")
            
            
            draw_on_map(regrid_arr, original_arr, r_lat, r_lon, o_lat, o_lon, output_filename = f"{output_path}/compare_static_{static_key}.png", showed_key = f"{static_key}")



"""
    Draw Two Picture, one is original ,another is after regrid 
    You can indict original_data_root = regrid_data_root to draw single picture
"""

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--regrid_data_root', type=str, required=True)
    parser.add_argument('--original_data_root', type=str, required=True)
    parser.add_argument('--output_root', type=str, required=True)
    args = parser.parse_args()

    matplotlib.use('Agg')  # ensure headless rendering works

    read_data_and_draw(regrid_data_root=args.regrid_data_root, original_data_root=args.original_data_root, output_root=args.output_root)



    