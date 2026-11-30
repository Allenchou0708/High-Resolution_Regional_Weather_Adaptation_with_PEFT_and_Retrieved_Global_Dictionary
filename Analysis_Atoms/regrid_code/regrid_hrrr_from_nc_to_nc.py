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

from Stage3.dataset_hrrr import crop_helper, flip_south_to_north, regrid_nc_var
# the path root is Allen_Taiwan-Aurora-Foundation-Model

def regrid_one_hour(index, sfc_dir, corn_data_path, output_path, weight_array, idx_array, new_lat, new_lon, crop_mode, crop_size):

    first_name = sfc_dir[index].split("/")[-1].split("_")[0]
    start_time = datetime.strptime(first_name, "%Y%m%d%H")

    # target corn_data_path have, then pass
    target_sfc_file = f'{output_path}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc'
    
    if not os.path.exists(target_sfc_file):
        folder = os.path.dirname(target_sfc_file)
        os.makedirs(folder, exist_ok=True)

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

        sfc_ncfile = xr.open_dataset(f'{corn_data_path}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_sfc.nc')
        selected_surf_key = ["t2m", "u10", "v10", "msl"]

        for surf_key in selected_surf_key : 
            regrid_value = regrid_nc_var(sfc_ncfile[surf_key], weight_array, idx_array, PATCH_SIZE, crop_mode, crop_size) # crop
            regrid_value = regrid_value.tonumpy()
            regrid_value = np.expand_dims(regrid_value, axis = 0)
            # print(f"regrid_value.shape = {regrid_value.shape}")
            var = nc_out.createVariable(surf_key, np.float32, ("valid_time","lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
            var[:] = regrid_value
            var.units = sfc_ncfile[surf_key].units if hasattr(sfc_ncfile[surf_key], "units") else ""

        nc_out.close()
        print(f"Saved regridded variables to {target_sfc_file}")

    target_upper_file = f'{output_path}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc'

    if not os.path.exists(target_upper_file):
        
        folder = os.path.dirname(target_upper_file)
        os.makedirs(folder, exist_ok=True)
        
        
        if NOT_REGRID_W : 
            selected_atmos_key = ["t", "u", "v", "q", "z"]        
        else : 
            selected_atmos_key = ["t", "u", "v", "q", "z", "w"]

        upper_list = xr.open_dataset(f'{corn_data_path}/{start_time:%Y}/{start_time:%Y%m}/{start_time:%Y%m%d}/{start_time:%Y%m%d%H}_upper.nc')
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
            regrid_value = regrid_nc_var(upper_list[atmos_key], weight_array, idx_array, PATCH_SIZE, crop_mode, crop_size) # cut
            # print(f"regrid_value.shape = {regrid_value.shape}")
            regrid_value = regrid_value.tonumpy()
            regrid_value = np.expand_dims(regrid_value, axis = 0)

            var = nc_out.createVariable(atmos_key, np.float32, ("valid_time" ,"pressure_level", "lat", "lon"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 1, 256, 256))
            var[:] = regrid_value
            var.units = upper_list[atmos_key].units if hasattr(upper_list[atmos_key], "units") else ""
        
        nc_out.close()
        print(f"Saved regridded variables to {target_upper_file}")

def multiprocess_regrid(selected_time, corn_data_path, output_path, regrid_weight_idx_path, dev=False, crop_size=None, crop_mode="1/4", use_month=False, use_date=False, args = None):

    # if dev : 
    #     crop_size=(528, 896)

    print(f"[HRRR] Crop size = {crop_size}")

    # Collect all *_sfc.nc files
    sfc_dir = []
    if use_month:
        for yyyymm in selected_time:
            yyyymm = datetime.strptime(yyyymm, "%Y%m")
            sfc_dir += sorted(glob.glob(f"{corn_data_path}/{yyyymm:%Y}/{yyyymm:%Y%m}/*/*_sfc.nc"))
    elif use_date:
        for yyyymmdd in selected_time:
            yyyymmdd = datetime.strptime(yyyymmdd, "%Y%m%d")
            sfc_dir += sorted(glob.glob(f"{corn_data_path}/{yyyymmdd:%Y}/{yyyymmdd:%Y%m}/{yyyymmdd:%Y%m%d}/*_sfc.nc"))
    else : 
        for y in selected_time:
            sfc_dir += sorted(glob.glob(f"{corn_data_path}/{y}/*/*/*_sfc.nc"))

    if dev : 
        sfc_dir = sfc_dir[:20]
    
    print(f"len(sfc_dir) = {len(sfc_dir)}")



    weight_array = np.load(f"{regrid_weight_idx_path}/hrrr_regrid_weight_array.npyy")  # shape: (1059,)
    idx_array = np.load(f"{regrid_weight_idx_path}/hrrr_regrid_nearst_location.npyy") # shape: (1799,)

    weight_array = weight_array.transpose(2, 0, 1)
    weight_array = crop_helper(
        weight_array, PATCH_SIZE, crop_mode, crop_size
    )
    k, new_H, new_W = weight_array.shape
    weight_array = weight_array.transpose(1, 2, 0)
    weight_array = weight_array.reshape(-1, k)


    new_lat = np.load(f"{regrid_weight_idx_path}/hrrr_regrid_latitude.npyy")
    new_lon = np.load(f"{regrid_weight_idx_path}/hrrr_regrid_longitude.npyy")

    new_lat_slice, new_lon_slice = crop_helper(new_lat, 4, crop_mode, crop_size)
    new_lat, new_lon = new_lat[new_lat_slice], new_lon[new_lon_slice]

    # print(f"new_lat.shape = {new_lat.shape}")
    # print(f"new_lon.shape = {new_lon.shape}")

    worker = partial(
        regrid_one_hour,
        sfc_dir=sfc_dir,
        corn_data_path=corn_data_path,
        output_path=output_path,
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
    parser.add_argument('--regrid_weight_idx_path', type=str, required=True, help='Type of the model')
    parser.add_argument('--corn_data_path', type=str, required=True, help='Type of the model')
    parser.add_argument('--output_path', type=str, required=True, help='Type of the model')
    
    parser.add_argument('--use_month', action='store_true', help='only training, no testing')
    parser.add_argument('--use_date', action='store_true', help='only training, no testing')
    parser.add_argument('--selected_time', nargs='+', type=str, help='List of years, e.g. --selected_time 2021 2022 2023')
    
    parser.add_argument('--crop_mode', type=str, default="1/4", help='Type of the model')    
    parser.add_argument('--zone', type=str, required=True, choices=['west', 'central', 'east'] ,help='Type of the model')
    parser.add_argument('--not_regrid_w', action='store_true', help='only training, no testing')
    parser.add_argument('--patch_size', type = int, default=4)

    
    parser.add_argument('--num_workers', type = int, default=4)
    parser.add_argument('--dev', action='store_true', help='only training, no testing')

    args = parser.parse_args()
    ZONE = args.zone
    NOT_REGRID_W = args.not_regrid_w
    PATCH_SIZE = args.patch_size
    multiprocess_regrid(selected_time=args.selected_time, corn_data_path=args.corn_data_path, output_path=args.output_path, regrid_weight_idx_path=args.regrid_weight_idx_path, dev=args.dev, crop_size=(1, 1), crop_mode=args.crop_mode, use_month=args.use_month, use_date=args.use_date, args=args)
