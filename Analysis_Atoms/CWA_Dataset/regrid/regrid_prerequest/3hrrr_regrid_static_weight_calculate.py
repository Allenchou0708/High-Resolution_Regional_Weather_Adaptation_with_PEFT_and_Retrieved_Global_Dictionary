
import numpy as np
from haversine import haversine
from scipy.spatial import cKDTree
import sys
from tqdm import tqdm

def haversine_distance(lat1, lon1, lat2, lon2): # lat pi/2 ~ -pi/2, lon -pi ~ pi
    lon1 = (lon1 + 180) % 360 - 180 # new
    lon2 = (lon2 + 180) % 360 - 180 # neightbor

    k = lon2.shape[1]

    distance_list = []

    for idx in tqdm(range(lat1.shape[0])) : 
    
        k_distance_list = []

        for near_idx in range(k) : 
            s_lon1, s_lon2, s_lat1, s_lat2 = lon1[idx, 0], lon2[idx, near_idx], lat1[idx, 0], lat2[idx, near_idx]
            distance = haversine((s_lat1, s_lon1), (s_lat2, s_lon2))
            k_distance_list.append(distance)

        distance_list.append(k_distance_list)
        
    distance_list = np.array(distance_list)
    distance_list = distance_list.reshape(lat2.shape)

    return distance_list


def latlon_to_xyz(lat, lon): # lat pi/2 ~ -pi/2, lon -pi ~ pi
    lon = (lon + 180) % 360 - 180
    lat = np.radians(lat)
    lon = np.radians(lon)
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    return np.stack([x, y, z], axis=-1)

# read the new lat and new lon generate from find_rectangle_and_grid.py
new_lat = np.load(f"../reusable_resource/cwa_regrid_latitude.npyy")  # shape: (1059,)
new_lon = np.load(f"../reusable_resource/cwa_regrid_longitude.npyy") # shape: (1799,)
new_lon_grid, new_lat_grid = np.meshgrid(new_lon, new_lat)  # meshgrid to 2d
new_coordinates = np.stack([new_lat_grid, new_lon_grid], axis=-1)  # shape: (1059, 1799, 2) stack = 新增一個「新的維度」
new_lat_flat = new_coordinates[...,0].ravel() # (1059 * 1799)
new_lon_flat = new_coordinates[...,1].ravel() # (1059 * 1799)

# 讀取原始網格
orig_lat = np.load(f"../reusable_resource/cwa_original_static_latitude.npyy")  
orig_lon = np.load(f"../reusable_resource/cwa_original_static_longitude.npyy")

print(f"orig_lat.shape = {orig_lat.shape}")
print(f"orig_lon.shape = {orig_lon.shape}")

orig_lon_grid, orig_lat_grid = np.meshgrid(orig_lon, orig_lat)  # meshgrid 順序 lon, lat
original_coordinates = np.stack([orig_lat_grid, orig_lon_grid], axis=-1)  # shape: (1059, 1799, 2)

orig_coords_flat = original_coordinates.reshape(-1, 2)  # shape: (1059*1799, 2)

# ========== Step 2: Convert to spherical xyz for KDTree ==========

orig_xyz = latlon_to_xyz(orig_coords_flat[:, 0], orig_coords_flat[:, 1])
tree = cKDTree(orig_xyz)
new_xyz = latlon_to_xyz(new_lat_flat, new_lon_flat)

print(f"orig_xyz = {orig_xyz.shape}")
print(f"new_xyz = {new_xyz.shape}")

# ========== Step 3: KDTree 找前 4 名鄰居 ==========
k = 4
_, idx = tree.query(new_xyz, k=k)  # shape: (n_points, 4)


# 取得 4 個鄰居的經緯度
neighbor_coords = orig_coords_flat[idx]  # (n_points, 4, 2) IMPORTANT

# ========== Step 4: Haversine 計算真實球面距離 ==========

distances = haversine_distance(
    new_lat_flat[:, None], new_lon_flat[:, None], #  # (1059 * 1799, 1)
    neighbor_coords[...,0], neighbor_coords[...,1]  # (1059 * 1799, 4)
)

distances = np.maximum(distances, 1e-12)  # 避免除以 0

# ========== Step 5: 計算權重 (反距離權重) ==========
weights = 1.0 / distances # (1059 * 1799, 4)
weights /= weights.sum(axis=1, keepdims=True)  # normalize
weights_array = weights.reshape(450, 450, 4)

print("Weight array shape:", weights_array.shape)  # (450, 450, 4)
print("Nearst 4 Location array shape : ", idx.shape)
np.save("static_weight_array.npy", weights_array)
np.save("static_nearst_4_location.npy", idx)

_, nearest_idx = tree.query(new_xyz, k=1)  # shape: (202500, 4)
print("Nearst Neighbor Location array shape : ", nearest_idx.shape)
np.save("static_nearst_1_location.npy", nearest_idx) # (202500,)



# # 如果還想算插值後的資料網格
# interpolated_grid = (neighbor_values * weights).sum(axis=1).reshape(1059, 1799)