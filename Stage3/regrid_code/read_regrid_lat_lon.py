import numpy as np

latitude = np.load("hrrr_regrid_latitude.npy")
longitude = np.load("hrrr_regrid_longitude.npy")

print(f"latitude shape: {latitude.shape}")
print(f"longitude shape: {longitude.shape}")

print(f"latitude min: {np.min(latitude)}, max: {np.max(latitude)}")
print(f"longitude min: {np.min(longitude)}, max: {np.max(longitude)}")