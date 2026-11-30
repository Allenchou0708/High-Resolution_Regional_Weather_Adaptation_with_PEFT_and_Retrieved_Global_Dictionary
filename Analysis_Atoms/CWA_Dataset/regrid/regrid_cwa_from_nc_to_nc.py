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
from Stage3.dataset_cwa import crop_helper, flip_south_to_north, regrid_nc_var
from dateutil.relativedelta import relativedelta
# the path root is Allen_Taiwan-Aurora-Foundation-Model


def regrid_one_hour(index, folder_list, corn_data_path, output_path, weight_array, idx_array, new_lat, new_lon):

    selected_folder_t = datetime.strptime(folder_list[index], "%Y-%m-%d_%H")

    folder_name = folder_list[index]
    ncfile_name_t = selected_folder_t + timedelta(hours=TRANDITIONAL_MODEL_LEADTIME)
    ncfile_name = f"wrfout_d01_{ncfile_name_t.strftime('%Y-%m-%d_%H')}_interp.nc"


    # target corn_data_path have, then pass

    if selected_folder_t.year <= 2023:
        output_ncfile_path = os.path.join(output_path, "rwrf")
        input_ncfile_path = os.path.join(corn_data_path, "rwrf")
    else:
        output_ncfile_path = os.path.join(output_path, "rwrf_data")
        input_ncfile_path = os.path.join(corn_data_path, "rwrf_data")

    output_ncfile_path = os.path.join(output_ncfile_path, folder_name, ncfile_name)
    input_ncfile_path = os.path.join(input_ncfile_path, folder_name, ncfile_name)

    
    if not os.path.exists(output_ncfile_path):

        output_folder = os.path.dirname(output_ncfile_path)
        os.makedirs(output_folder, exist_ok=True)

        input_ncfile = xr.open_dataset(input_ncfile_path)
        atmos_levels = input_ncfile["pres_levels"].values.astype(np.int32)
        nlev = len(atmos_levels)


        nc_out = Dataset(output_ncfile_path, "w", format="NETCDF4")
        time_dim = nc_out.createDimension("Time", 1)
        lat_dim = nc_out.createDimension("south_north", len(new_lat))
        lon_dim = nc_out.createDimension("west_east", len(new_lon))
        press_level_dim = nc_out.createDimension("pres_bottom_top", nlev)  # 一維壓力層維度
        
        v_time = nc_out.createVariable("Times", np.float32, ("Time",), zlib=True, complevel=4, shuffle=True, chunksizes=(1,))
        latitudes = nc_out.createVariable("XLAT", np.float32, ("south_north",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        longitudes = nc_out.createVariable("XLONG", np.float32, ("west_east",), zlib=True, complevel=4, shuffle=True, chunksizes=(256,))
        levels_var = nc_out.createVariable("pres_levels", np.int32, ("pres_bottom_top",), zlib=True, complevel=4, shuffle=True, chunksizes=(13,))
        v_time[:] = [1]
        latitudes[:] = new_lat
        longitudes[:] = new_lon
        levels_var[:] = atmos_levels
        v_time.units = "s"
        latitudes.units = "degrees_north"
        longitudes.units = "degrees_east"
        levels_var.units = "hPa"  # 可以加單位

        selected_surf_key = ["T2", "umet10", "vmet10", "PSFC"]

        for surf_key in selected_surf_key : 
            regrid_value = regrid_nc_var(input_ncfile[surf_key], weight_array, idx_array, PATCH_SIZE) # crop
            regrid_value = regrid_value.numpy()
            regrid_value = np.expand_dims(regrid_value, axis = 0)
            # print(f"regrid_value.shape = {regrid_value.shape}")
            var = nc_out.createVariable(surf_key, np.float32, ("Time","south_north", "west_east"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 256, 256))
            var[:] = regrid_value
            var.units = input_ncfile[surf_key].units if hasattr(input_ncfile[surf_key], "units") else ""

        selected_atmos_key = ["tk_p", "umet_p", "vmet_p", "QVAPOR_p", "z_p", "wa_p"]

        for atmos_key in selected_atmos_key : 
            regrid_value = regrid_nc_var(input_ncfile[atmos_key], weight_array, idx_array, PATCH_SIZE) # cut
            # print(f"regrid_value.shape = {regrid_value.shape}")
            regrid_value = regrid_value.numpy()
            regrid_value = np.expand_dims(regrid_value, axis = 0)

            var = nc_out.createVariable(atmos_key, np.float32, ("Time" ,"pres_bottom_top", "south_north", "west_east"), zlib=True, complevel=4, shuffle=True, chunksizes=(1, 1, 256, 256))
            var[:] = regrid_value
            var.units = input_ncfile[atmos_key].units if hasattr(input_ncfile[atmos_key], "units") else ""

        nc_out.close()
        print(f"Saved regridded variables to {output_ncfile_path}")


def multiprocess_regrid(selected_time, corn_data_path, output_path, regrid_weight_idx_path, dev=False, use_month=False, use_date=False, args = None):

    if use_month:
        start_year = int(selected_time[0][:4])
        start_month = int(selected_time[0][4:6])
        start = datetime(start_year, start_month, 1)
        start = start - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) # 2022 12 31 20

        end_year = int(selected_time[-1][:4])
        end_month = int(selected_time[-1][4:6]) 
        end = datetime(end_year, end_month, 1) + relativedelta(months=1) # 2023 04 01
        end = end - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) # 2023 03 31 20

    elif use_date:
        start_year = int(selected_time[0][:4])
        start_month = int(selected_time[0][4:6])
        start_date = int(selected_time[0][6:8])
        start = datetime(start_year, start_month, start_date)
        start = start - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) 

        end_year = int(selected_time[-1][:4])
        end_month = int(selected_time[-1][4:6]) 
        end_data = int(selected_time[-1][6:8]) 
        end = datetime(end_year, end_month, end_data) + timedelta(days=1)
        end = end - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) 

    else:
        start = datetime(int(selected_time[0]), 1, 1)
        start = start - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) # 2020 12 31 20

        end = datetime(int(selected_time[-1]) + 1, 1, 1)
        end = end - timedelta(hours=TRANDITIONAL_MODEL_LEADTIME) # 2023 12 31 20

    print(f"start = {start}, end = {end}")

    current = start # 2022 12 31 20 # 2020 12 31 20
    folder_list = []

    while current < end:
        folder_name = current.strftime("%Y-%m-%d_%H")
        # print(f"folder_name = {folder_name}")
        file_time = current + timedelta(hours=TRANDITIONAL_MODEL_LEADTIME)
        file_name = file_time.strftime("%Y-%m-%d_%H")
        file_name = f"wrfout_d01_{file_name}_interp.nc"


        if current.year <= 2023:
            root = os.path.join(corn_data_path, "rwrf")
        else:
            root = os.path.join(corn_data_path, "rwrf_data")

        folder_path = os.path.join(root, folder_name)
        file_path = os.path.join(folder_path, file_name)

        if os.path.isdir(folder_path) and os.path.isfile(file_path):
            folder_list.append(folder_name)
        else : 
            print(f"Error : Lack Data {folder_path}")
            # raise Exception(f"Error : Lack Data {folder_path}")

        current += timedelta(hours=1)

        if dev and len(folder_list) == 20 : 
            break
    
    folder_list.sort()

    
    print(f"len(folder_list) = {len(folder_list)}")

    weight_array = np.load(f"{regrid_weight_idx_path}/cwa_regrid_weight_array.npyy")  # shape: (1059,)

    H, W, k = weight_array.shape
    weight_array = weight_array.transpose(2, 0, 1)
    weight_array = crop_helper(weight_array, PATCH_SIZE)
    k, new_H, new_W = weight_array.shape
    weight_array = weight_array.transpose(1, 2, 0)
    weight_array = weight_array.reshape(-1, k)


    idx_array = np.load(f"{regrid_weight_idx_path}/cwa_regrid_nearst_location.npyy") # shape: (1799,)

    new_lat = np.load(f"{regrid_weight_idx_path}/cwa_regrid_latitude.npyy") # H
    new_lon = np.load(f"{regrid_weight_idx_path}/cwa_regrid_longitude.npyy") # W

    new_lat = crop_helper(new_lat, PATCH_SIZE)
    new_lon = crop_helper(new_lon, PATCH_SIZE)


    # print(f"new_lat.shape = {new_lat.shape}")
    # print(f"new_lon.shape = {new_lon.shape}")

    worker = partial(
        regrid_one_hour,
        folder_list=folder_list,
        corn_data_path=corn_data_path,
        output_path=output_path,
        weight_array=weight_array,
        idx_array=idx_array,
        new_lat=new_lat,
        new_lon=new_lon
    )

    

    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        list(
            tqdm(
                executor.map(worker, range(len(folder_list))),
                total=len(folder_list)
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
    
    parser.add_argument('--patch_size', type = int, default=4)

    
    parser.add_argument('--num_workers', type = int, default=4)
    parser.add_argument('--dev', action='store_true', help='only training, no testing')

    args = parser.parse_args()
    PATCH_SIZE = args.patch_size
    TRANDITIONAL_MODEL_LEADTIME = 4

    multiprocess_regrid(selected_time=args.selected_time, corn_data_path=args.corn_data_path, output_path=args.output_path, regrid_weight_idx_path=args.regrid_weight_idx_path, dev=args.dev, use_month=args.use_month, use_date=args.use_date, args=args)
