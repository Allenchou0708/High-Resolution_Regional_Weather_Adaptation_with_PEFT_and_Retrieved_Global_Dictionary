# read_wrf_corners.py

import numpy as np
from netCDF4 import Dataset

# NetCDF 檔案路徑
nc_file = "/scratch6/rwrf/2018-01-01_00/wrfout_d01_2018-01-01_00_interp.nc"

# 開啟 NetCDF 檔
ds = Dataset(nc_file, 'r')

# 讀取 XLAT 與 XLONG (shape: [Time, south_north, west_east])
xlat = ds.variables['XLAT'][:]   # shape: (Time, S, W)
xlon = ds.variables['XLONG'][:]

pres_levels = ds.variables['pres_levels'][:]
print(f"pres_levels = {pres_levels}")

# 取 time = 0 的 slice
xlat0 = xlat[0]  # shape: (south_north, west_east)
xlon0 = xlon[0]

# 取得南北東西邊界 index
sn_max, we_max = xlat0.shape
sn_min = 0
we_min = 0

# 取每個角落的前三個格點
def get_corners(arr):
    corners = {}
    # 左上 corner (top-left)
    corners['tl'] = arr[sn_min:sn_min+3, we_min:we_min+3]
    # 左下 corner (bottom-left)
    corners['bl'] = arr[sn_max-3:sn_max, we_min:we_min+3]
    # 右上 corner (top-right)
    corners['tr'] = arr[sn_min:sn_min+3, we_max-3:we_max]
    # 右下 corner (bottom-right)
    corners['br'] = arr[sn_max-3:sn_max, we_max-3:we_max]
    return corners

xlat_corners = get_corners(xlat0)
xlon_corners = get_corners(xlon0)


def print_corners_layout(corners):
    # 假設每個 corner 是 3x3
    block_size = corners['tl'].shape[0]

    # 建立水平空白填充（中間間隔）
    pad = np.full((block_size, block_size), np.nan)
    hpad = np.full((1, 3 * block_size), np.nan)

    # 上半部：tl 和 tr 水平拼接，中間用 pad
    top = np.hstack([corners['tl'], pad, corners['tr']])
    # 下半部：bl 和 br 水平拼接，中間用 pad
    bottom = np.hstack([corners['bl'], pad, corners['br']])


    # 垂直拼接上半部和下半部
    layout = np.vstack([top, hpad, bottom])

    # 印出結果
    np.set_printoptions(precision=3, suppress=True)
    
    print(layout)


# 呼叫函數
print("XLAT corners layout:")
print_corners_layout(xlat_corners) 

print("\nXLONG corners layout:")
print_corners_layout(xlon_corners)

# 取 time = 0 的 slice
xlat0 = xlat[0]  # shape: (south_north, west_east)
xlon0 = xlon[0]

print("xlat0 : ")
print(xlat0[224:227, 224:227])

print("xlon0 : ")
print(xlon0[224:227, 224:227])


# 關閉 NetCDF 檔
ds.close()

# (120.824, 23.774) -> (120.824, 23.755) : 2 km
# (120.824, 23.774) -> (120.845, 23.774) : 2 km
# (120.824, 23.774) -> (120.824, 23.792) : 2 km
# (120.824, 23.774) -> (120.804, 23.774) : 2 km
