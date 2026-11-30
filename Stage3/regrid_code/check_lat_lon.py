import numpy as np
lat = np.load("/scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/hrrr_regrid_latitude.npyy")
lon = np.load("/scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/reusable_resource/hrrr_regrid_longitude.npyy")

print(f"lat min = {np.min(lat)}, max = {np.max(lat)}")
print(f"lon min = {np.min(lon)}, max = {np.max(lon)}")