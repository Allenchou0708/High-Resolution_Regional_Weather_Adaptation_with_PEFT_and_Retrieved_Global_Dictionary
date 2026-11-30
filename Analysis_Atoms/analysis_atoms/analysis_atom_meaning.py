
import os
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import timedelta, datetime
from matplotlib.patches import Rectangle
import json

from tqdm import tqdm
from scipy.ndimage import zoom

from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def upsample_patch_map_to_grid(patch_map: np.ndarray, patch_size: int):
    patch_map = patch_map.astype(np.float32)
    return zoom(patch_map, zoom=patch_size, order=1)  # order=1 = bilinear



# ===== Visualization =====
def visualize_similarity(sim_grid, lat, lon, title, save_path, region_bounds=None, vmin=None, vmax=None):

    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    ax.set_global()
    ax.set_aspect('auto')

    vmin_val = float(vmin) if vmin is not None else float(np.nanmin(sim_grid))
    vmax_val = float(vmax) if vmax is not None else float(np.nanmax(sim_grid))

    im = ax.pcolormesh(
        lon,
        lat,
        sim_grid,
        cmap='RdYlBu_r',
        vmin=vmin_val,
        vmax=vmax_val,
        transform=ccrs.PlateCarree(),
        shading='auto',
    )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)

    gl = ax.gridlines(draw_labels=True, linewidth=0.2,
                      color='gray', alpha=0.4, linestyle='--')
    try:
        gl.top_labels = False
        gl.right_labels = False
    except Exception:
        pass


    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, fraction=0.035)
    cbar.ax.tick_params(labelsize=9)

    plt.title(title, fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def process_one_k(args_tuple):
    b, k, global_similarity, patch_size, lat, lon, select_time, save_root, draw_mode, region_bounds = args_tuple

    sim_map = global_similarity[b, :, :, :, k]  # (c, h, w)

    sim_map = upsample_patch_map_to_grid(sim_map, patch_size)

    if draw_mode == "2d":
        sim_2d = sim_map.mean(axis=0)
    else:
        pass

    title = f"{select_time}, codeword NO.{k}"
    save_path = os.path.join(save_root, f"codeword_{k}.png")

    visualize_similarity(sim_2d, lat, lon, title, save_path, region_bounds=region_bounds)


def main(args):

    # ===== load global similarity vector and meta data =====
    pt_path = os.path.join(args.load_path, f"{args.select_date}.pt")
    global_similarity = torch.load(pt_path, map_location="cpu")
    global_similarity = global_similarity.numpy()

    B, c, h, w, K = global_similarity.shape
    print("shape:", global_similarity.shape)

    meta_path = os.path.join(args.load_path, "metadata.json")

    with open(meta_path, "r") as f:
        data = json.load(f)

    lat = np.array(data["lat"])
    lon = np.array(data["lon"])


    atmos_level = np.array(data["atmos_level"])

    region_bounds = (
        data["region_bounds"]["lat_min"],
        data["region_bounds"]["lat_max"],
        data["region_bounds"]["lon_min"],
        data["region_bounds"]["lon_max"],
    )

    patch_size = data["patch_size"]



    for b in range(B):

        select_year = int(args.select_date[:4])
        select_month = int(args.select_date[4:6])
        select_date = int(args.select_date[6:8])
        select_hour = int(args.select_date[8:10])

        select_time = datetime(select_year, select_month, select_date, select_hour) + timedelta(hours=b)
        select_time = select_time.strftime("%Y%m%d%H")

        save_root = os.path.join(args.save_atom_photo_dir, select_time)
        os.makedirs(save_root, exist_ok=True)


        num_workers = 8  # 可調整

        tasks = [
            (b, k, global_similarity, patch_size, lat, lon, select_time, save_root, args.draw_mode, region_bounds)
            for k in range(K)
        ]

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            list(tqdm(executor.map(process_one_k, tasks), total=K))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--load_path", type=str, required=True)
    parser.add_argument("--save_atom_photo_dir", type=str, required=True)
    parser.add_argument("--select_date", type=str, required=True)
    parser.add_argument("--draw_mode", type=str, choices=["2d", "3d"], default="2d")

    args = parser.parse_args()

    main(args)