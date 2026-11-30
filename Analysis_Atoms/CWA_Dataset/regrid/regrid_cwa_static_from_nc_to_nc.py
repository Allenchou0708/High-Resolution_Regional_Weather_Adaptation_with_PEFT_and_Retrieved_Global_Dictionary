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
from Stage3.dataset_cwa import crop_helper, flip_south_to_north, regrid_nc_var

def nearest_neighbor(xr_field, idx_array):
    arr = xr_field.values[0]

    if arr.ndim == 2 : 

        arr = arr.flatten()

        neighbor_values = arr[idx_array]
        # print(f"in nearest_neighbor, neighbor_values.shape = {neighbor_values.shape}")
        interpolated_grid = neighbor_values.reshape(450, 450) # IMPORTANT

        interpolated_grid = crop_helper(interpolated_grid, PATCH_SIZE).astype(np.float32)

    else : 
        raise "arr.shape error"

    interpolated_grid = np.expand_dims(interpolated_grid, axis=0)

    print(f"interpolated_grid min = {np.min(interpolated_grid)}, max = {np.max(interpolated_grid)}")

    return interpolated_grid

def regrid_static(regrid_weight_idx_path, original_static_ncfile_path, output_path):

    weight_array = np.load(f"{regrid_weight_idx_path}/static_weight_array.npyy")  # shape: (1059,)
    idx_array = np.load(f"{regrid_weight_idx_path}/static_nearst_4_location.npyy") # shape: (1799,)

    H, W, k = weight_array.shape
    weight_array = weight_array.transpose(2, 0, 1)
    weight_array = crop_helper(
        weight_array, PATCH_SIZE
    )
    k, new_H, new_W = weight_array.shape 
    weight_array = weight_array.transpose(1, 2, 0)
    weight_array = weight_array.reshape(-1, k) # 448 * 448,  4


    print(f"weight_array.shape = {weight_array.shape}")
    print(f"idx_array.shape = {idx_array.shape}")


    new_lat = np.load(f"{regrid_weight_idx_path}/cwa_regrid_latitude.npyy")
    new_lon = np.load(f"{regrid_weight_idx_path}/cwa_regrid_longitude.npyy")

    new_lat = crop_helper(new_lat, PATCH_SIZE)
    new_lon = crop_helper(new_lon, PATCH_SIZE)

    output_static_file = f'{output_path}/cwa_static_regrided.nc'
    
    if not os.path.exists(output_static_file):
        folder = os.path.dirname(output_static_file)
        os.makedirs(folder, exist_ok=True)

        static_file = xr.open_mfdataset(f"{original_static_ncfile_path}/*.nc")
        nc_out = Dataset(output_static_file, "w", format="NETCDF4")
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

        interpolation_keys = ["z", "lsm"]

        for inter_key in interpolation_keys : 
            # print(f"static_arr.shape = {static_file[inter_key].shape}")
            static_arr = flip_south_to_north(static_file[inter_key]) # because regrid_nc_var will flip to south to north, so we need to flip first
            regrid_value = regrid_nc_var(static_arr, weight_array, idx_array, PATCH_SIZE)
            regrid_value = regrid_value.numpy()
            regrid_value = np.expand_dims(regrid_value, axis = 0)
            print(f"var {inter_key} regrid_value min = {np.min(regrid_value)}, max = {np.max(regrid_value)}")


            var = nc_out.createVariable(inter_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
            var[:] = regrid_value
            var.units = static_file[inter_key].units if hasattr(static_file[inter_key], "units") else ""

        # "lsm"
        nearest_key = "slt"
        idx_array = np.load(f"{regrid_weight_idx_path}/static_nearst_1_location.npyy") # shape: (1799,)
        regrid_value = nearest_neighbor(static_file[nearest_key], idx_array)
        var = nc_out.createVariable(nearest_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
        var[:] = regrid_value
        var.units = static_file[nearest_key].units if hasattr(static_file[nearest_key], "units") else ""

        nc_out.close()
        print(f"Saved regridded variables to {output_static_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Aurora Trainer')
    parser.add_argument('--regrid_weight_idx_path', type=str, required=True, help='Type of the model')
    parser.add_argument('--original_static_ncfile_path', type=str, required=True, help='Type of the model')
    parser.add_argument('--output_path', type=str, required=True, help='Type of the model')

    args = parser.parse_args()

    PATCH_SIZE = 4

    regrid_static(regrid_weight_idx_path = args.regrid_weight_idx_path, original_static_ncfile_path=args.original_static_ncfile_path, output_path=args.output_path)