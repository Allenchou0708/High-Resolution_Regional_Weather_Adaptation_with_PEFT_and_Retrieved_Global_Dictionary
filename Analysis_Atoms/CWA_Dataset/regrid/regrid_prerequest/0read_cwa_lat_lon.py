import numpy as np
from netCDF4 import Dataset

# NetCDF 檔案路徑
nc_file = "/scratch6/rwrf/2018-01-01_00/wrfout_d01_2018-01-01_04_interp.nc"

ds = Dataset(nc_file, 'r')

xlat = ds.variables['XLAT'][:]   # shape: (Time, S, W)
xlon = ds.variables['XLONG'][:]
xlat0 = xlat[0].data  # shape: (south_north, west_east)
xlon0 = xlon[0].data

print(f"original cwa lat .shape = {xlat0.shape}")
print(f"original cwa lon .shape = {xlon0.shape}")

np.save("cwa_original_latitude.npy", xlat0) # 450, 450
np.save("cwa_original_longitude.npy", xlon0) # 450, 450


ds.close()


nc_file = "/scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Stage3/CWA_Dataset/original_static/cwa_static_original.nc"

ds = Dataset(nc_file, 'r')

xlat = ds.variables['latitude'][:]   # shape: (Time, S, W)
xlon = ds.variables['longitude'][:]

xlat0 = xlat.data  # shape: (south_north, west_east)
xlon0 = xlon.data

print(f"static lat .shape = {xlat0.shape}") 
print(f"static lon .shape = {xlon0.shape}")

np.save("cwa_original_static_latitude.npy", xlat0) # 37 north to south [28, 27, 26 ... 19]
np.save("cwa_original_static_longitude.npy", xlon0) # 41

# print(xlat0)

ds.close()