import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import matplotlib
matplotlib.use('Agg')  # ensure headless rendering works

# Step 1. 讀取 numpy 檔案
lat = np.load("hrrr_original_latitude.npy")   # shape: (H, W)
lon = np.load("hrrr_original_longitude.npy")

# Step 2. 翻轉纬度南北方向 (上下反轉)
lat = lat[::-1, :]
lon = lon[::-1, :]

# Step 3. 最後二 row 中的最大緯度 (最北)
south_lat = np.max(lat[-10:, :])

# Step 4. 找出 latitude array 中
# 第二 column 與倒數第二 column 中緯度最接近 south_lat 的 index
col_w, col_e = 10, lat.shape[1] - 10

# [ np.argmin(np.abs(lat[:, col_w] - south_lat)), col_w ]
# [ np.argmin(np.abs(lat[:, col_e] - south_lat)), col_e]
west_lon_idx = np.argmin(np.abs(lat[:, col_w] - south_lat))
east_lon_idx = np.argmin(np.abs(lat[:, col_e] - south_lat))
west_lon = lon[west_lon_idx, col_w]
east_lon = lon[east_lon_idx, col_e]


# Step 5. 找 longitude 第二 row 中，最靠近 west_lon/east_lon 的 index
row_n = 10
idx_nw = (row_n, np.argmin(np.abs(lon[row_n, :] - west_lon)))
idx_ne = (row_n, np.argmin(np.abs(lon[row_n, :] - east_lon)))

north_lat = min(lat[idx_nw], lat[idx_ne])



# Step 6. 統整範圍數值
lat_min = np.min(lat)
lat_max = np.max(lat)
lon_min = np.min(lon)
lon_max = np.max(lon)

print("south_lat =", south_lat)
print("north_lat =", north_lat)
print("west_lon =", west_lon)
print("east_lon =", east_lon)
# print("lat_min =", lat_min)
# print("lat_max =", lat_max)
# print("lon_min =", lon_min)
# print("lon_max =", lon_max)

# Coordinate transform
proj = ccrs.PlateCarree()

# ---- PLOT ----
fig = plt.figure(figsize=(10, 8))
ax = plt.axes(projection=proj)
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)

# Add coastline and borders
ax.coastlines(resolution='50m', linewidth=1)
ax.add_feature(cfeature.BORDERS, linewidth=0.8)

# Plot domain using pcolormesh to match grid shape
ax.pcolormesh(lon, lat, np.ones_like(lat), 
              transform=proj, alpha=0.3)

# Draw the rectangle boundary
rect_lon_min = west_lon
rect_lon_max = east_lon
rect_lat_min = north_lat
rect_lat_max = south_lat

xs = [rect_lon_min, rect_lon_max, rect_lon_max, rect_lon_min, rect_lon_min]
ys = [rect_lat_min, rect_lat_min, rect_lat_max, rect_lat_max, rect_lat_min]
ax.plot(xs, ys, transform=proj, color='red', linewidth=2)

ax.set_title("HRRR Grid Coverage with Boundary Rectangle")

# Save to file
output_file = "hrrr_map_boundary.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"Map saved as: {output_file}")


# 緯度切成 1059 段
latitudes = np.linspace(north_lat, south_lat, 1059)

# 經度切成 1799 段
longitudes = np.linspace(west_lon, east_lon, 1799)

# 儲存成 .npy 檔案
np.save("hrrr_regrid_latitude.npy", latitudes)
np.save("hrrr_regrid_longitude.npy", longitudes)

print("Regrid latitude and longitude saved!")