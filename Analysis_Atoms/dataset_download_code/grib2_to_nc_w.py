import xarray as xr
import numpy as np
import pandas as pd
import os, time
from multiprocessing import Pool
from tqdm import tqdm
from functools import partial
from datetime import datetime, timedelta
import argparse

"""
    change grib2 dataset to nc and filter/select variable
"""


# ================= CONFIG =================

# nano5
# REGRID_PATH = "/home/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/regrid_latlon_hrrr.npz"
# HRRR_ROOT   = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us" # hrrr grib2 file store path
# OUT_ROOT    = "/home/allenchou78/aurora_datasets/downloaded_hrrr_us_check" # hrrr nc file store path

# ntu
# REGRID_PATH = "/home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/regrid_latlon_hrrr.npz"
# HRRR_ROOT   = "/home/aimlab/ylchou109/hrrr_grib2" # hrrr grib2 file store path
# OUT_ROOT    = "/home/aimlab/ylchou109/hrrr_w_nc_check" # hrrr nc file store path

ERA5_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
# start = datetime(2020, 1, 1)
# end   = datetime(2020, 1, 31) # included

# ================= GRID =================


# ================= HELPERS =================

COMPRESSION_LEVEL = 4 #
G0 = 9.80665  # m/s² # 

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
    ds = ds.drop_vars(["latitude", "longitude"], errors="ignore")
    ds = ds.assign_coords(latitude=("latitude", LAT_1D),
                          longitude=("longitude", LON_1D))
    return ds

def process_hrrr_to_nc(task):
    date, hour, args = task
    """Convert one hour of HRRR GRIB2 to ERA5-like NetCDF."""
    date = str(date)
    prs_grib = f"{HRRR_ROOT}/{date[:4]}/{date[:6]}/{date}/prs/hrrr.t{hour}z.wrfprsf00.grib2"
    sfc_grib = f"{HRRR_ROOT}/{date[:4]}/{date[:6]}/{date}/sfc/hrrr.t{hour}z.wrfsfcf00.grib2"
    out_dir  = os.path.join(OUT_ROOT, date[:4], date[:6], date)
    os.makedirs(out_dir, exist_ok=True)
    prs_out = os.path.join(out_dir, f"{date}{hour}_upper.nc")
    sfc_out = os.path.join(out_dir, f"{date}{hour}_sfc.nc")

    if args.not_read_w : 
        var_list = ["t", "u", "v", "q", "gh"]
    else : 
        var_list = ["t", "u", "v", "q", "gh", "w"]        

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
            keep_vars = [v for v in var_list if v in ds_all] # w 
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
def run_parallel(date_list, args, nproc=8):
    tasks = []
    for date in date_list:
        for h in range(24):
            tasks.append((date.strftime("%Y%m%d"), f"{h:02d}", args))
    with Pool(processes=nproc) as pool:
        # tqdm will update as tasks finish
        for _ in tqdm(pool.imap_unordered(process_hrrr_to_nc, tasks),
                      total=len(tasks), desc="Converting HRRR→NC", dynamic_ncols=True):
            pass

# ================= MAIN =================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Aurora Trainer')
    parser.add_argument('--start', type=str, required=True, help='start of the data date')
    parser.add_argument('--end', type=str, required=True, help='end of the data date (included)')
    parser.add_argument('--grib2_root', type=str, required=True, help='root folder for grib2')
    parser.add_argument('--out_root', type=str, required=True, help='root folder for nc files')
    parser.add_argument('--regrid_npz_root', type=str, required=True, help='root folder for extended grid npz')
    parser.add_argument('--not_read_w', action='store_true', help='Use yyyymm')
    args = parser.parse_args()

    REGRID_PATH = args.regrid_npz_root
    HRRR_ROOT   = args.grib2_root # hrrr grib2 file store path
    OUT_ROOT    = args.out_root # hrrr nc file store path

    start = datetime.strptime(args.start, "%Y%m%d")
    end = datetime.strptime(args.end, "%Y%m%d")

    grid = np.load(REGRID_PATH)
    LAT_1D = grid["lat"]
    LON_1D = grid["lon"]

    date_list = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    t0 = time.time()
    run_parallel(date_list, args, nproc=8)
    print(f"\n✅ {start} ~ {end} HRRR files converted in {(time.time()-t0)/3600:.2f} hr")