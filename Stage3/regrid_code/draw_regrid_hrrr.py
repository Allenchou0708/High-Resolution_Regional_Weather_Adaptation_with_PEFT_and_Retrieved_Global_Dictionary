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


# if levels == "13_levels":
#     pressure_level = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
# elif levels == "8_levels":
#     pressure_level = [1000, 925, 850, 700, 500, 300, 150, 50]

pressure_level = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

def draw_on_map(r_arr, o_arr, r_lat, r_lon, output_file, selected_key):

    rect_lon_min, rect_lon_max, rect_lat_min, rect_lat_max = min(r_lon), max(r_lon), min(r_lat), max(r_lat)


    # Step 1. 讀取 numpy 檔案
    lat = np.load("hrrr_original_latitude.npy")   # shape: (H, W)
    lon = np.load("hrrr_original_longitude.npy")

    # Step 2. 翻轉纬度南北方向 (上下反轉)
    lat = lat[::-1, :]
    lon = lon[::-1, :]
    o_arr = o_arr[::-1, :]

    # Step 6. 統整範圍數值
    lat_min = np.min(lat)
    lat_max = np.max(lat)
    lon_min = np.min(lon)
    lon_max = np.max(lon)

    # Coordinate transform
    proj = ccrs.PlateCarree()

    # ---- PLOT ----
    
    vmin = min(o_arr.min(), r_arr.min())
    vmax = max(o_arr.max(), r_arr.max())

    fig, ax = plt.subplots(1, 2, figsize=(20, 8), subplot_kw={'projection': proj})

    ax[0].set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)
    ax[1].set_extent([rect_lon_min, rect_lon_max, rect_lat_min, rect_lat_max], crs=proj)

    # Add coastline and borders
    ax[0].coastlines(resolution='50m', linewidth=1)
    ax[0].add_feature(cfeature.BORDERS, linewidth=0.8)
    ax[1].coastlines(resolution='50m', linewidth=1)
    ax[1].add_feature(cfeature.BORDERS, linewidth=0.8)

    # print(f"lon.shape = {lon.shape}, lat.shape = {lat.shape}")
    # print(f"r_lon.shape = {r_lon.shape}, r_lat.shape = {r_lat.shape}")
    # print(f"r_arr.shape = {r_arr.shape}")

    # Plot domain using pcolormesh to match grid shape
    pcm0 = ax[0].pcolormesh(lon, lat, o_arr, transform=proj, alpha=0.3, vmin=vmin, vmax=vmax, cmap='coolwarm')
    pcm1 = ax[1].pcolormesh(r_lon, r_lat, r_arr, transform=proj, alpha=0.3, vmin=vmin, vmax=vmax, cmap='coolwarm')

    # Draw the rectangle boundary
    
    xs = [rect_lon_min, rect_lon_max, rect_lon_max, rect_lon_min, rect_lon_min]
    ys = [rect_lat_min, rect_lat_min, rect_lat_max, rect_lat_max, rect_lat_min]
    ax[0].plot(xs, ys, transform=proj, color='red', linewidth=2)
    ax[0].set_title(f"Original Hrrr : {selected_key}")

    ax[1].set_title(f"Regrid Hrrr : {selected_key}")

    fig.colorbar(pcm1, ax=ax.ravel().tolist(), orientation='horizontal', fraction=0.05, pad=0.05)

    # 儲存
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Map saved as: {output_file}")



def read_regrid_hrrr(split, start_time, regrid_root, original_root, target_root, leadtime, step, dev=False, crop_size=None):


    print(f"[HRRR] Crop size = {crop_size if crop_size != None else (1059, 1799)}")


    

    # Determine dataset start time from filename

    # static_ds = xr.open_mfdataset(f"{regrid_root}/static/*.nc")

    # static_vars = {}
    # for varname in ["z", "slt", "lsm"]:
    #     r_arr = static_ds[varname].values[0]
    #     r_arr = crop_to_multiple_of_4_numpy(r_arr, crop_size).astype(np.float32)

    #     # >>> CHANGED: flip static fields <<<
    #     r_arr = flip_south_to_north(r_arr)

    #     static_vars[varname] = torch.tensor(r_arr)


    start_time = datetime.strptime(start_time, "%Y%m%d%H")
    
    
    """
        Draw SFC
    """

    regrid_sfc_path = f'{regrid_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc'
    original_sfc_path = f'{original_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc'

    # print(f"regrid_sfc_path = {regrid_sfc_path}")
    # print(f"original_sfc_path = {original_sfc_path}")

    if os.path.exists(regrid_sfc_path) and os.path.exists(original_sfc_path):
        regrid_sfc_file = xr.open_dataset(regrid_sfc_path)
        original_sfc_file = xr.open_dataset(original_sfc_path)
        selected_surf_key = ["t2m", "u10", "v10", "msl"]

        for surf_key in selected_surf_key : 
            regrid_target_path = f"{target_root}/{start_time}/{surf_key}"
            original_target_path = f"{target_root}/{start_time}/{surf_key}"

            # print(f"regrid_target_path = {regrid_target_path}")
            # print(f"original_target_path = {original_target_path}")

            os.makedirs(regrid_target_path ,exist_ok=True)
            os.makedirs(original_target_path ,exist_ok=True)

            regrid_arr = regrid_sfc_file[surf_key].values[0]
            original_arr = original_sfc_file[surf_key].values[0]
            r_lat, r_lon = regrid_sfc_file["latitude"], regrid_sfc_file["longitude"]
            
            
            draw_on_map(regrid_arr, original_arr, r_lat, r_lon, f"{regrid_target_path}/compare_{surf_key}.png", f"{surf_key}")

    """
        Draw Atmos
    """

    regrid_sfc_path = f'{regrid_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc'
    original_sfc_path = f'{original_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc'

    # print(f"regrid_sfc_path = {regrid_sfc_path}")
    # print(f"original_sfc_path = {original_sfc_path}")

    if os.path.exists(regrid_sfc_path) and os.path.exists(original_sfc_path):
        regrid_sfc_file = xr.open_dataset(regrid_sfc_path)
        original_sfc_file = xr.open_dataset(original_sfc_path)
        selected_sfc_key = ["t", "u", "v", "q", "z"]

        for surf_key in selected_sfc_key : 

            regrid_arr_model = regrid_sfc_file[surf_key].values[0]

            C, H, W = regrid_arr_model.shape

            for c_idx in range(C) : 

                regrid_target_path = f"{target_root}/{start_time}/{surf_key}_{c_idx}"
                original_target_path = f"{target_root}/{start_time}/{surf_key}_{c_idx}"

                os.makedirs(regrid_target_path ,exist_ok=True)
                os.makedirs(original_target_path ,exist_ok=True)

                regrid_arr = regrid_sfc_file[surf_key].values[0][c_idx] # need time dim
                original_arr = original_sfc_file[surf_key].values[0][c_idx]
                r_lat, r_lon = regrid_sfc_file["latitude"], regrid_sfc_file["longitude"]
            
            
                draw_on_map(regrid_arr, original_arr, r_lat, r_lon, f"{regrid_target_path}/compare_{surf_key}{pressure_level[c_idx]}.png", f"{surf_key}{pressure_level[c_idx]}")



if __name__ == "__main__":
    dev = True
    regrid_root = "/work/allenchou78/regrid_hrrr_nc"
    original_root = "/work/allenchou78/hrrr_nc_check"
    target_root = "/work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/draw_regrid_original_hrrr"
    start_time = "2021010101"
    matplotlib.use('Agg')  # ensure headless rendering works

    read_regrid_hrrr(split='train', start_time=start_time, regrid_root=regrid_root, original_root=original_root, target_root=target_root, leadtime=6, step=1, dev=dev)


    

    


    