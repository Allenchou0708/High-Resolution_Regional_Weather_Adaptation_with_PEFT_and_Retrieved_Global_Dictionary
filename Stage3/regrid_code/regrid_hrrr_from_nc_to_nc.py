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
from concurrent.futures import ProcessPoolExecutor
from functools import partial

# ============================================================
# Helper: Crop Height, Weight to multiple-of-4 (for Aurora) 
# ============================================================
def crop_to_multiple_of_4_numpy(arr, crop_mode, crop_size=None, patch_size=4):
    """Crop array to multiple-of-4 and optionally to fixed (H,W)."""

    if crop_size is not None:
        if crop_mode == "1/4" : 
            H, W = crop_size
            if arr.ndim == 2:
                arr = arr[:H, :W]
            elif arr.ndim == 3:
                arr = arr[:, :H, :W]
            elif arr.ndim == 4:
                arr = arr[:, :, :H, :W]

        # bug with patch_size == 10, patch_size ==  30

        elif crop_mode == "1/16" : 

            if ZONE == "central" : 
                print(f"central")
                lat_slice = slice(265, 533)
                lon_slice = slice(450, 902)
            elif ZONE == "west" :
                print(f"west") 
                lat_slice = slice(0, 268)
                lon_slice = slice(0, 452)
            else :
                print(f"east")
                lat_slice = slice(265, 533)
                lon_slice = slice(1349, 1799) # 900 1349 1799


            if arr.ndim == 2:
                h, w = arr.shape # 1059, 1799 265, 450
                arr = arr[lat_slice, lon_slice]
            elif arr.ndim == 3:
                c, h, w = arr.shape
                arr = arr[:, lat_slice, lon_slice]
            elif arr.ndim == 4:
                b, c, h, w = arr.shape
                arr = arr[:, :, lat_slice, lon_slice]
        elif crop_mode == "1/9" : 
            if arr.ndim == 2:
                h, w = arr.shape # 1059, 1799 353, 600
                arr = arr[353:709, 600:1200]
            elif arr.ndim == 3:
                c, h, w = arr.shape
                arr = arr[:, 353:709, 600:1200]
            elif arr.ndim == 4:
                b, c, h, w = arr.shape
                arr = arr[:, :, 353:709, 600:1200]


    else : 
        if arr.ndim == 2:
            h, w = arr.shape
            new_h, new_w = (h // patch_size) * patch_size, (w // patch_size) * patch_size
            arr = arr[:new_h, :new_w]
        elif arr.ndim == 3:
            c, h, w = arr.shape
            new_h, new_w = (h // patch_size) * patch_size, (w // patch_size) * patch_size
            arr = arr[:, :new_h, :new_w]
        elif  arr.ndim == 1 : 
            l = arr.shape[0]
            new_l = (l // patch_size) * patch_size
            arr = arr[:new_l]
        elif arr.ndim == 4:
            b, c, h, w = arr.shape
            new_h, new_w = (h // patch_size) * patch_size, (w // patch_size) * patch_size
            arr = arr[:, :, :new_h, :new_w]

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

def crop_size_lat_lon(lat, lon, crop_size, crop_mode):
    
    print(f"all maps lat, lon : ")
    print(f"lat[0] = {lat[0]}")
    print(f"lat[-1] = {lat[-1]}")
    print(f"lon[0] = {lon[0]}")
    print(f"lon[-1] = {lon[-1]}")
        
    if crop_size is not None:
        if crop_mode == "1/4" : 
            W, H = crop_size
            lat = lat[:W]
            lon = lon[:H]
        elif crop_mode == "1/16" : 

# 268       

            print(f"lat.shape = {lat.shape}")
            print(f"lon.shape = {lon.shape}")

            if ZONE == "central" : 
                lat = lat[265:533]
                lon = lon[450:902]
            elif ZONE == "west" : 
                lat = lat[0:268]
                lon = lon[0:452]
            else :
                lat = lat[265:533]
                lon = lon[1349:1799] # 900 1349 1799

            print(f"local lat, lon = ")
            print(f"lat[0] = {lat[0]}")
            print(f"lat[-1] = {lat[-1]}")
            print(f"lon[0] = {lon[0]}")
            print(f"lon[-1] = {lon[-1]}")



        elif crop_mode == "1/9" : 
            lat = lat[353:709]
            lon = lon[600:1200]
    
    return lat, lon




def regrid_nc_var(xr_field, weight_array, idx_array, crop_mode, crop_size):
    """Load xarray var → numpy → crop → flip SOUTH→NORTH."""
    arr = xr_field.values[0]
    arr = flip_south_to_north(arr)

    _, k = weight_array.shape

    if arr.ndim == 2 : 

        H, W = arr.shape
        arr = arr.flatten()

        neighbor_values = arr[idx_array] # HW * K
        neighbor_values = neighbor_values.reshape(H, W, k)
        neighbor_values = neighbor_values.transpose(2, 0, 1)
        neighbor_values = crop_to_multiple_of_4_numpy(
            neighbor_values, crop_mode, crop_size
        )
        neighbor_values = neighbor_values.transpose(1, 2, 0)
        new_H, new_W, k = neighbor_values.shape
        neighbor_values = neighbor_values.reshape(-1, k)
        
        interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(new_H, new_W).astype(np.float32)
    
    elif arr.ndim == 3 : 

        C, H, W = arr.shape

        interpolated_grid = []

        for c_idx in range(C) : 

            arr_c = arr[c_idx].flatten()
            neighbor_values = arr_c[idx_array]
            neighbor_values = neighbor_values.reshape(H, W, k)
            neighbor_values = neighbor_values.transpose(2, 0, 1)
            neighbor_values = crop_to_multiple_of_4_numpy(
                neighbor_values, crop_mode, crop_size
            )
            neighbor_values = neighbor_values.transpose(1, 2, 0)
            new_H, new_W, k = neighbor_values.shape
            neighbor_values = neighbor_values.reshape(-1, k)
            this_interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(new_H, new_W).astype(np.float32)
            interpolated_grid.append(this_interpolated_grid)

        interpolated_grid = np.stack(interpolated_grid, axis=0)

    else : 
        raise "arr.shape error"

    interpolated_grid = np.expand_dims(interpolated_grid, axis=0)

    return interpolated_grid


def process_one_index(index, sfc_dir, root, target_root, weight_array, idx_array, new_lat, new_lon, crop_mode, crop_size):

    first_name = sfc_dir[index].split("/")[-1].split("_")[0]
    start_time = datetime.strptime(first_name, "%Y%m%d%H")

    # target root have, then pass
    target_sfc_file = f'{target_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc'
    
    if not os.path.exists(target_sfc_file):
        folder = os.path.dirname(target_sfc_file)
        os.makedirs(folder, exist_ok=True)
        sfc_list = xr.open_dataset(f'{root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc')
        selected_surf_key = ["t2m", "u10", "v10", "msl"]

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
            regrid_value = regrid_nc_var(sfc_list[surf_key], weight_array, idx_array, crop_mode, crop_size) # crop
            # print(f"regrid_value.shape = {regrid_value.shape}")
            var = nc_out.createVariable(surf_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
            var[:] = regrid_value
            var.units = sfc_list[surf_key].units if hasattr(sfc_list[surf_key], "units") else ""

        nc_out.close()
        print(f"Saved regridded variables to {target_sfc_file}")

    target_upper_file = f'{target_root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc'

    if not os.path.exists(target_upper_file):
        folder = os.path.dirname(target_upper_file)
        os.makedirs(folder, exist_ok=True)
        upper_list = xr.open_dataset(f'{root}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc')
        selected_atmos_key = ["t", "u", "v", "q", "z", "w"]

        atmos_levels = upper_list["pressure_level"].values.astype(np.int32)

        nc_out = Dataset(target_upper_file, "w", format="NETCDF4")
        time_dim = nc_out.createDimension("valid_time", 1)
        lat_dim = nc_out.createDimension("lat", len(new_lat))
        lon_dim = nc_out.createDimension("lon", len(new_lon))
        nlev = len(atmos_levels)
        nc_out.createDimension("pressure_level", nlev)  # 一維壓力層維度

        v_time = nc_out.createVariable("v_time", np.float32, ("valid_time",), zlib=True, complevel=4, shuffle=True, chunksizes=(1,))
        latitudes = nc_out.createVariable("latitude", np.float32, ("lat",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        longitudes = nc_out.createVariable("longitude", np.float32, ("lon",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        levels_var = nc_out.createVariable("pressure_level", np.int32, ("pressure_level",), zlib=True, complevel=4, shuffle=True, chunksizes=(13,))

        v_time[:] = [1]
        latitudes[:] = new_lat
        longitudes[:] = new_lon
        levels_var[:] = atmos_levels

        v_time.units = "s"
        latitudes.units = "degrees_north"
        longitudes.units = "degrees_east"   
        levels_var.units = "hPa"  # 可以加單位

        for atmos_key in selected_atmos_key : 
            regrid_value = regrid_nc_var(upper_list[atmos_key], weight_array, idx_array, crop_mode, crop_size) # cut
            # print(f"regrid_value.shape = {regrid_value.shape}")
            var = nc_out.createVariable(atmos_key, np.float32, ("valid_time" ,"pressure_level", "lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 1, 256, 256))
            var[:] = regrid_value
            var.units = upper_list[atmos_key].units if hasattr(upper_list[atmos_key], "units") else ""
        
        nc_out.close()
        print(f"Saved regridded variables to {target_upper_file}")




def regrid_hrrr(years, root, target_root, array_root, leadtime, step, dev=False, crop_size=None, crop_mode="1/4", use_month=False, use_date=False, args = None):

    # if dev : 
    #     crop_size=(528, 896)

    print(f"[HRRR] Crop size = {crop_size}")

    root = root

    # Collect all *_sfc.nc files
    sfc_dir = []
    if use_month:
        for yyyymm in years:
            yyyymm = datetime.strptime(yyyymm, "%Y%m")
            sfc_dir += sorted(glob.glob(f"{root}/{yyyymm:%Y}/{yyyymm:%Y%m}/*/*_sfc.nc"))
    elif use_date:
        for yyyymmdd in years:
            yyyymmdd = datetime.strptime(yyyymmdd, "%Y%m%d")
            sfc_dir += sorted(glob.glob(f"{root}/{yyyymmdd:%Y}/{yyyymmdd:%Y%m}/{yyyymmdd:%Y%m%d}/*_sfc.nc"))
    else : 
        for y in years:
            sfc_dir += sorted(glob.glob(f"{root}/{y}/*/*/*_sfc.nc"))

    if dev : 
        sfc_dir = sfc_dir[:20]
    
    print(f"len(sfc_dir) = {len(sfc_dir)}")
    # sys.exit()

    weight_array = np.load(f"{array_root}/hrrr_regrid_weight_array.npyy")  # shape: (1059,)
    idx_array = np.load(f"{array_root}/hrrr_regrid_nearst_location.npyy") # shape: (1799,)

    weight_array = weight_array.transpose(2, 0, 1)
    weight_array = crop_to_multiple_of_4_numpy(
        weight_array, crop_mode, crop_size
    )
    k, new_H, new_W = weight_array.shape
    weight_array = weight_array.transpose(1, 2, 0)
    weight_array = weight_array.reshape(-1, k)


    new_lat = np.load(f"{array_root}/hrrr_regrid_latitude.npyy")
    new_lon = np.load(f"{array_root}/hrrr_regrid_longitude.npyy")

    # new_lat = crop_to_multiple_of_4_numpy(new_lat)
    # new_lon = crop_to_multiple_of_4_numpy(new_lon)

    # lat, lon crop    
    new_lat, new_lon = crop_size_lat_lon(new_lat, new_lon, crop_size, crop_mode)

    # print(f"new_lat.shape = {new_lat.shape}")
    # print(f"new_lon.shape = {new_lon.shape}")

    worker = partial(
        process_one_index,
        sfc_dir=sfc_dir,
        root=root,
        target_root=target_root,
        weight_array=weight_array,
        idx_array=idx_array,
        new_lat=new_lat,
        new_lon=new_lon,
        crop_mode=crop_mode,
        crop_size=crop_size,
    )

    

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        list(
            tqdm(
                executor.map(worker, range(len(sfc_dir))),
                total=len(sfc_dir)
            )
        ) # use list to iterate over


"""
    Get correct dieraction, not cropped regrid hrrr
"""



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Aurora Trainer')
    parser.add_argument('--array_root', type=str, required=True, help='Type of the model')
    parser.add_argument('--root', type=str, required=True, help='Type of the model')
    parser.add_argument('--target_root', type=str, required=True, help='Type of the model')
    parser.add_argument('--crop_mode', type=str, default="1/4", help='Type of the model')
    parser.add_argument('--dev', action='store_true', help='only training, no testing')
    parser.add_argument('--use_month', action='store_true', help='only training, no testing')
    parser.add_argument('--use_date', action='store_true', help='only training, no testing')
    parser.add_argument('--years', nargs='+', type=str, help='List of years, e.g. --years 2021 2022 2023')
    parser.add_argument('--num_workers', type = int, default=4)
    parser.add_argument('--zone', type=str, required=True, choices=['west', 'central', 'east'] ,help='Type of the model')
    
    

    args = parser.parse_args()
    ZONE = args.zone
    regrid_hrrr(years=args.years, root=args.root, target_root=args.target_root, array_root=args.array_root, leadtime=6, step=1, dev=args.dev, crop_size=(1, 1), crop_mode=args.crop_mode, use_month=args.use_month, use_date=args.use_date, args=args)
