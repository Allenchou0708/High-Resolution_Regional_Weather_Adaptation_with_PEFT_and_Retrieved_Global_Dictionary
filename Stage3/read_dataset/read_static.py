import glob
import numpy as np
import torch
import xarray as xr #
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import ipdb



def read_static(root):

    static_dir = glob.glob(f"{root}/static/*.nc")
    static_ds = xr.open_mfdataset(static_dir)

    latitude = static_ds["latitude"].values
    longitude = static_ds["longitude"].values

    print(f"latitude = {latitude[:5]} ~ {latitude[-5:]}")
    print(f"longitude = {longitude[:5]} ~ {longitude[-5:]}")

    np.save("hrrr_static_regrid_latitude.npy", latitude)
    np.save("hrrr_static_regrid_longitude.npy", longitude)

    z  = torch.tensor(static_ds["z"  ].values[0,:,:].astype(np.float32))
    slt = torch.tensor(static_ds["slt"].values[0,:,:].astype(np.float32))
    lsm = torch.tensor(static_ds["lsm"].values[0,:,:].astype(np.float32))
    print(f"z.type = {type(z)}")
    print(f"slt.type = {type(slt)}")
    print(f"lsm.type = {type(lsm)}")

    print(f"z.shape = {z.shape}")
    print(f"slt.shape = {slt.shape}")
    print(f"lsm.shape = {lsm.shape}")

if __name__ == "__main__" : 
    read_static(root = "/work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code")
    r_latitude = np.load("hrrr_regrid_latitude.npy")
    r_longitude = np.load("hrrr_regrid_longitude.npy")

    print(f"r_latitude = {r_latitude[:5]} ~ {r_latitude[-5:]}")
    print(f"r_longitude = {r_longitude[:5]} ~ {r_longitude[-5:]}")