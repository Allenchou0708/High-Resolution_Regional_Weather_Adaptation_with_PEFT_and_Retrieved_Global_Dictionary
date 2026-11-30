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

# ============================================================
# Helper: Crop Height, Weight to multiple-of-4 (for Aurora) 
# ============================================================
def crop_to_multiple_of_4_numpy(arr, crop_size=None):
    """Crop array to multiple-of-4 and optionally to fixed (H,W)."""
    if arr.ndim == 2:
        h, w = arr.shape
        new_h, new_w = (h // 4) * 4, (w // 4) * 4
        arr = arr[:new_h, :new_w]
    elif arr.ndim == 3:
        c, h, w = arr.shape
        new_h, new_w = (h // 4) * 4, (w // 4) * 4
        arr = arr[:, :new_h, :new_w]
    elif  arr.ndim == 1 : 
        l = arr.shape[0]
        new_l = (l // 4) * 4
        arr = arr[:new_l]

    if crop_size is not None:
        H, W = crop_size
        if arr.ndim == 2:
            arr = arr[:H, :W]
        elif arr.ndim == 3:
            arr = arr[:, :H, :W]

    return arr


# ============================================================
# >>> NEW: Flip helper function <<<
# ============================================================
def flip_south_to_north(arr):
    """Flip SOUTH→NORTH (HRRR) to NORTH→SOUTH for Aurora."""
    if arr.ndim == 2:
        return np.flipud(arr).copy()  # <<< FIX HERE
    elif arr.ndim == 3:
        return np.flip(arr, axis=1).copy()  # <<< FIX HERE
    return arr.copy()

# ============================================================
# HRRR Dataset for Aurora
# ============================================================


def regrid_hrrr_static(xr_field, weight_array, idx_array):
    """Load xarray var → numpy → crop → flip SOUTH→NORTH."""
    arr = xr_field.values[0]

    if arr.ndim == 2 : 

        arr = arr.flatten()

        neighbor_values = arr[idx_array]
        H, W, k = weight_array.shape
        weight_array = weight_array.reshape(-1, k)
        interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(1059, 1799)

        interpolated_grid = crop_to_multiple_of_4_numpy(interpolated_grid, None).astype(np.float32)
    
    elif arr.ndim == 3 : 

        C, H, W = arr.shape
        H, W, k = weight_array.shape
        weight_array = weight_array.reshape(-1, k)

        interpolated_grid = []

        for c_idx in range(C) : 

            arr_c = arr[c_idx].flatten()
            neighbor_values = arr_c[idx_array]
            this_interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(1059, 1799)
            this_interpolated_grid = crop_to_multiple_of_4_numpy(this_interpolated_grid, None).astype(np.float32)
            interpolated_grid.append(this_interpolated_grid)

        interpolated_grid = np.stack(interpolated_grid, axis=0)

    else : 
        raise "arr.shape error"

    interpolated_grid = np.expand_dims(interpolated_grid, axis=0)

    print(f"interpolated_grid min = {np.min(interpolated_grid)}, max = {np.max(interpolated_grid)}")


    return interpolated_grid


def nearest_neighbor(xr_field, idx_array):
    arr = xr_field.values[0]

    if arr.ndim == 2 : 

        arr = arr.flatten()

        neighbor_values = arr[idx_array]
        # print(f"in nearest_neighbor, neighbor_values.shape = {neighbor_values.shape}")
        interpolated_grid = neighbor_values.reshape(1059, 1799)

        interpolated_grid = crop_to_multiple_of_4_numpy(interpolated_grid, None).astype(np.float32)

    else : 
        raise "arr.shape error"

    interpolated_grid = np.expand_dims(interpolated_grid, axis=0)

    print(f"interpolated_grid min = {np.min(interpolated_grid)}, max = {np.max(interpolated_grid)}")

    return interpolated_grid




def regrid_hrrr(split, root, target_root, leadtime, step, dev=False, crop_size=None):

    print(f"[HRRR] Crop size = {crop_size if crop_size != None else (1059, 1799)}")

    weight_array = np.load("static_weight_array.npy")  # shape: (1059,)
    idx_array = np.load("static_nearst_4_location.npy") # shape: (1799,)


    new_lat = np.load("hrrr_regrid_latitude.npy")
    new_lon = np.load("hrrr_regrid_longitude.npy")

    new_lat = crop_to_multiple_of_4_numpy(new_lat)
    new_lon = crop_to_multiple_of_4_numpy(new_lon)


    target_sfc_file = f'{target_root}/static.nc'
    
    if not os.path.exists(target_sfc_file):
        folder = os.path.dirname(target_sfc_file)
        os.makedirs(folder, exist_ok=True)

        sfc_list = xr.open_mfdataset(f"{root}/*.nc")
        selected_surf_key = ["z", "lsm"]

        nc_out = Dataset(target_sfc_file, "w", format="NETCDF4")
        time_dim = nc_out.createDimension("valid_time", 1)
        lat_dim = nc_out.createDimension("lat", len(new_lat))
        lon_dim = nc_out.createDimension("lon", len(new_lon))

        v_time = nc_out.createVariable("v_time", np.float32, ("valid_time",), zlib=True, complevel=4, shuffle=True, chunksizes=(1,))
        latitudes = nc_out.createVariable("latitude", np.float32, ("lat",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        longitudes = nc_out.createVariable("longitude", np.float32, ("lon",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        v_time[:] = [1]
        latitudes[:] = new_lat
        longitudes[:] = new_lon
        v_time.units = "s"
        latitudes.units = "degrees_north"
        longitudes.units = "degrees_east"

        for surf_key in selected_surf_key : 
            regrid_value = regrid_hrrr_static(sfc_list[surf_key], weight_array, idx_array)
            
            var = nc_out.createVariable(surf_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
            var[:] = regrid_value
            var.units = sfc_list[surf_key].units if hasattr(sfc_list[surf_key], "units") else ""

        # "lsm"
        surf_key = "slt"
        idx_array = np.load("static_nearst_1_location.npy") # shape: (1799,)
        regrid_value = nearest_neighbor(sfc_list[surf_key], idx_array)
        var = nc_out.createVariable(surf_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
        var[:] = regrid_value
        var.units = sfc_list[surf_key].units if hasattr(sfc_list[surf_key], "units") else ""


        nc_out.close()
        print(f"Saved regridded variables to {target_sfc_file}")




if __name__ == "__main__":
    dev = True
    root = "/work/allenchou78/static"
    target_root = "/work/allenchou78/static_hrrr_regrid/static" 
    regrid_hrrr(split='train', root=root, target_root=target_root, leadtime=6, step=1, dev=dev)