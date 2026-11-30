import xarray as xr
import numpy as np
import pandas as pd
import os, time
from multiprocessing import Pool
from tqdm import tqdm
from functools import partial
from datetime import datetime, timedelta
import sys

"""
    change grib2 dataset to nc and filter/select variable
"""


# ================= CONFIG =================
<<<<<<<< HEAD:Analysis_Atoms/dataset_download_code/grib2_to_nc_check_lon_lat.py
REGRID_PATH = "/home/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/regrid_latlon_hrrr.npz"
HRRR_ROOT   = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us" # hrrr grib2 file store path
OUT_ROOT    = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us_check" # hrrr nc file store path
COMPRESSION_LEVEL = 4 #
G0 = 9.80665  # m/s² # 
========

# nano5
# REGRID_PATH = "/home/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/regrid_latlon_hrrr.npz"
# HRRR_ROOT   = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us" # hrrr grib2 file store path
# OUT_ROOT    = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us_check" # hrrr nc file store path

# ntu
REGRID_PATH = "/home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/regrid_latlon_hrrr.npz"
# HRRR_ROOT   = "/home/aimlab/ylchou109/hrrr_grib2" # hrrr grib2 file store path
OUT_ROOT    = "/home/aimlab/ylchou109/hrrr_nc_check" # hrrr nc file store path

HRRR_ROOT   = "/home/ylchou109/data_transmit/little_hrrr" # 115

>>>>>>>> d4ed210a412df01d14ff1e149f2b68221cb711d1:Stage3/read_dataset/read_grib2.py
ERA5_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
start = datetime(2023, 1, 31)
end   = datetime(2023, 1, 31)

# ================= GRID =================
# grid = np.load(REGRID_PATH)
# LAT_1D = grid["lat"]
# LON_1D = grid["lon"]

# ================= HELPERS =================
def _encoding_for(ds):
    enc = {}
    for v in ds.data_vars:
        nd = ds[v].ndim
        if nd == 4:
            enc[v] = {"zlib": True, "complevel": COMPRESSION_LEVEL, "dtype": "float32",
                      "chunksizes": (1, 1, 256, 256)}
        elif nd == 3:
            enc[v] = {"zlib": True, "complevel": COMPRESSION_LEVEL, "dtype": "float32",
                      "chunksizes": (1, 256, 256)}
        else:
            enc[v] = {"zlib": True, "complevel": COMPRESSION_LEVEL, "dtype": "float32"}
    return enc

# into datetime.datetime
def _to_pytime(v):
    return pd.to_datetime(str(v)).to_pydatetime()

# aurora need valid_time
def _ensure_valid_time_dim_and_coord(ds, vt):
    """Ensure `valid_time` exists as both a dimension and a dataset-level coordinate,
    avoiding mixed coord dtypes or per-variable coord collisions."""
    # 1) Add a size-1 'valid_time' dimension to each variable that lacks it (no values here)
    for v in list(ds.data_vars):
        if "valid_time" not in ds[v].dims:
            ds[v] = ds[v].expand_dims({"valid_time": 1})

    # 2) Assign a single shared dataset-level coordinate (use the SAME type everywhere)
    # Keep `vt` as a Python datetime (what your `_to_pytime` returns)
    ds = ds.assign_coords(valid_time=("valid_time", [vt]))
    return ds

# regrid hrrr to reprojected coordination
def _replace_latlon_with_1d(ds):
    if "y" in ds.dims: ds = ds.rename({"y": "latitude"})
    if "x" in ds.dims: ds = ds.rename({"x": "longitude"})

    # print(f"type of ds = {type(ds)}")
    lat = ds["latitude"].values
    lon = ds["longitude"].values

    print(f"type of lon = {type(lon)}")
    print(f"type of lat = {type(lat)}")

    # print(f"lon shape = {lon.shape}, lat shape = {lat.shape}")
    # np.save("latitude.npy", lat)
    # np.save("longitude.npy", lon)
    # sys.exit()

    ds = ds.drop_vars(["latitude", "longitude"], errors="ignore")
    ds = ds.assign_coords(latitude=("latitude", LAT_1D),
                          longitude=("longitude", LON_1D))
    return ds

def process_hrrr_to_nc(args):
    date, hour = args
    """Convert one hour of HRRR GRIB2 to ERA5-like NetCDF."""
    date = str(date)
    prs_grib = f"{HRRR_ROOT}/{date[:4]}/{date[:6]}/{date}/prs/hrrr.t{hour}z.wrfprsf00.grib2"
    sfc_grib = f"{HRRR_ROOT}/{date[:4]}/{date[:6]}/{date}/sfc/hrrr.t{hour}z.wrfsfcf00.grib2"
    out_dir  = os.path.join(OUT_ROOT, date[:4], date[:6], date)
    # os.makedirs(out_dir, exist_ok=True)
    prs_out = os.path.join(out_dir, f"{date}{hour}_upper.nc")
    sfc_out = os.path.join(out_dir, f"{date}{hour}_sfc.nc")

    vt = _to_pytime(f"{date[:4]}-{date[4:6]}-{date[6:8]}T{hour}:00")

    # --- PRESSURE ---
    try:
        if os.path.exists(prs_grib):
            ds_all = xr.open_dataset(
                prs_grib, engine="cfgrib",
                backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa",
                                                   "stepType": "instant"},
                                "indexpath": ""}
            )
<<<<<<<< HEAD:Analysis_Atoms/dataset_download_code/grib2_to_nc_check_lon_lat.py
            keep_vars = [v for v in ["t", "u", "v", "q", "gh"] if v in ds_all]
========
            print(ds_all.data_vars)
            for v in ds_all.data_vars:
                print(v)
                for k in ds_all[v].attrs:
                    if k.startswith("GRIB"):
                        print(" ", k, ":", ds_all[v].attrs[k])

            sys.exit()
            keep_vars = [v for v in ["t", "u", "v", "q", "gh"] if v in ds_all] # w 
>>>>>>>> d4ed210a412df01d14ff1e149f2b68221cb711d1:Stage3/read_dataset/read_grib2.py
            ds_prs = ds_all[keep_vars]
            if "isobaricInhPa" in ds_prs.coords:
                ds_prs = ds_prs.rename({"isobaricInhPa": "pressure_level"})
            if "gh" in ds_prs:
                ds_prs = ds_prs.rename({"gh": "z"})
                ds_prs["z"] = ds_prs["z"] * G0 # 為什麼這邊要乘以 G0 pression 呢?

            # selected pressure_level
            if "pressure_level" in ds_prs.coords:
                avail = set(map(int, ds_prs["pressure_level"].values.tolist()))
                want  = [lvl for lvl in ERA5_LEVELS if lvl in avail]
                if want:
                    ds_prs = ds_prs.sel(pressure_level=want)

            ds_prs = ds_prs.drop_vars(["time", "step", "heightAboveGround"], errors="ignore")
            ds_prs = _replace_latlon_with_1d(ds_prs)
            ds_prs = _ensure_valid_time_dim_and_coord(ds_prs, vt)
            ds_prs = ds_prs.transpose("valid_time", "pressure_level", "latitude", "longitude", ...)
            ds_prs.to_netcdf(prs_out, encoding=_encoding_for(ds_prs))
        # else: skip silently
    except Exception as e:
        print(f"⚠️ PRS failed for {prs_grib}: {e}")

    sys.exit()

    # --- SURFACE ---
    try:
        if os.path.exists(sfc_grib):
            ds_2m = xr.open_dataset(
                sfc_grib, engine="cfgrib",
                backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround",
                                                   "level": 2, "stepType": "instant"},
                                "indexpath": ""}
            )
            ds_10m = xr.open_dataset(
                sfc_grib, engine="cfgrib",
                backend_kwargs={"filter_by_keys": {"typeOfLevel": "heightAboveGround",
                                                   "level": 10, "stepType": "instant"},
                                "indexpath": ""}
            )
            msl = xr.open_dataset(
                sfc_grib, engine="cfgrib",
                backend_kwargs={"filter_by_keys": {"typeOfLevel": "meanSea",
                                                   "stepType": "instant"},
                                "indexpath": ""}
            )
            if "mslma" in msl:
                msl = msl[["mslma"]].rename({"mslma": "msl"})
            ds_sfc = xr.merge([ds_2m[["t2m"]], ds_10m[["u10", "v10"]], msl], compat="override")
            ds_sfc = ds_sfc.drop_vars(["time", "step"], errors="ignore")
            ds_sfc = _replace_latlon_with_1d(ds_sfc)
            ds_sfc = _ensure_valid_time_dim_and_coord(ds_sfc, vt)
            ds_sfc = ds_sfc.transpose("valid_time", "latitude", "longitude", ...)
            ds_sfc.to_netcdf(sfc_out, encoding=_encoding_for(ds_sfc))
    except Exception as e:
        print(f"⚠️ SFC failed for {sfc_grib}: {e}")

# multi threading
# def run_parallel(date_list, nproc=8):
    
#     tasks = []
#     for date in date_list:
#         for h in range(24):
#             tasks.append((date.strftime("%Y%m%d"), f"{h:02d}"))
#     with Pool(processes=nproc) as pool:
#         # tqdm will update as tasks finish
#         for _ in tqdm(pool.imap_unordered(, tasks),
#                       total=len(tasks), desc="Converting HRRR→NC", dynamic_ncols=True):
#             pass

# ================= MAIN =================
if __name__ == "__main__":
    process_hrrr_to_nc(("20210101", "00"))