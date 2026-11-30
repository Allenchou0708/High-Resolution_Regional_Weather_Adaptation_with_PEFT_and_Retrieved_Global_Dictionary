import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use('Agg')  # ensure headless rendering works


# Step 1. read corn (original) lat lon and flip to north at top
lat = np.load("cwa_original_latitude.npyy")   # shape: (H, W)
lon = np.load("cwa_original_longitude.npyy")
lat = lat[::-1, :]
lon = lon[::-1, :]

# Step 2. find the south lat (the northest on in the last 8th row )
south_lat = np.max(lat[-8, :])

# Step 3. find east lon and west lon 
# (left 8th and right 8th -> the point closest to south_lat -> use that as east lon and west lon)
col_w, col_e = 8, lat.shape[1] - 8

west_lon_idx = np.argmin(np.abs(lat[:, col_w] - south_lat))
east_lon_idx = np.argmin(np.abs(lat[:, col_e] - south_lat))
west_lon = lon[west_lon_idx, col_w]
east_lon = lon[east_lon_idx, col_e]

# Step 4. find north lat
# 8th row the one closest to west_lon and east_lon
# find the min one for the smallest rectangle
row_n = 8
idx_nw = (row_n, np.argmin(np.abs(lon[row_n, :] - west_lon)))
idx_ne = (row_n, np.argmin(np.abs(lon[row_n, :] - east_lon)))

north_lat = min(lat[idx_nw], lat[idx_ne])

print(f"after regrid,")
print("south_lat =", south_lat)
print("north_lat =", north_lat)
print("west_lon =", west_lon)
print("east_lon =", east_lon)


##################################################

# Draw rectangle on the corn (original) map
proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(10, 8))
ax = plt.axes(projection=proj)

ax.set_title("CWA Grid Coverage with Boundary Rectangle on Original CWA")
lon_min, lon_max, lat_min, lat_max = np.min(lon), np.max(lon), np.min(lat), np.max(lat)
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)
# Add coastline and borders
ax.coastlines(resolution='50m', linewidth=1)
ax.add_feature(cfeature.BORDERS, linewidth=0.8)
ax.pcolormesh(lon, lat, np.ones_like(lat), transform=proj, alpha=0.3)

# Draw the rectangle boundary
rect_lon_min, rect_lon_max, rect_lat_min, rect_lat_max = west_lon, east_lon, north_lat, south_lat
xs = [rect_lon_min, rect_lon_max, rect_lon_max, rect_lon_min, rect_lon_min]
ys = [rect_lat_min, rect_lat_min, rect_lat_max, rect_lat_max, rect_lat_min]
ax.plot(xs, ys, transform=proj, color='red', linewidth=2)

# Save to file
output_file = "corn_cwa_vs_regrid_boundary.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"Map saved as: {output_file}")

###########################################################

# 緯度切成 1059 段, 經度切成 1799 段
latitudes = np.linspace(north_lat, south_lat, 450) 
longitudes = np.linspace(west_lon, east_lon, 450)

np.save("cwa_regrid_latitude.npyy", latitudes) # north to south
np.save("cwa_regrid_longitude.npyy", longitudes)

print("Regrid latitude and longitude saved!")