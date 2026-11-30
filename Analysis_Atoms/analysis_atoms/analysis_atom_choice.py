import torch
import argparse
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from netCDF4 import Dataset
from datetime import datetime, timedelta
import os
from pathlib import Path
from tqdm import tqdm
from PIL import Image  # 處理圖片拼合

parser = argparse.ArgumentParser()

parser.add_argument("--atom_choice_path", type=str, required=True)
parser.add_argument("--atom_meaning_path", type=str, required=True)
parser.add_argument("--regrid_hrrr_data_path", type=str, required=True)
parser.add_argument("--save_atom_choice_dir", type=str, required=True)
parser.add_argument("--num_atoms", type=int, required=True)
parser.add_argument("--patch_size", type=int, required=True)
parser.add_argument("--test_batch_size", type=int, required=True)

args = parser.parse_args()


# load atom_choice in the zone

path = args.atom_choice_path

data = torch.load(path, map_location="cpu")


# set (# of atoms) colors

num_atoms = args.num_atoms

cmap = plt.colormaps["viridis"].resampled(num_atoms)
norm = mcolors.Normalize(vmin=0, vmax=num_atoms - 1)

# read lat, lon

with Dataset(args.regrid_hrrr_data_path, "r") as ds:
    lat = ds.variables["latitude"][:] # 268
    lon = ds.variables["longitude"][:] # 452



lon2d, lat2d = np.meshgrid(lon, lat)



def unpatchify(patch_map, patch_size):
    return np.repeat(
        np.repeat(patch_map, patch_size, axis=0),
        patch_size, axis=1
    )


def combine_images_horizontally(img1_path, img2_path, save_path):

    imgA = Image.open(img1_path)
    imgB = Image.open(img2_path)

    target_height = imgA.height
    
    if imgB.height != target_height:
        ratio = target_height / imgB.height
        new_width_B = int(imgB.width * ratio)
        imgB_resized = imgB.resize((new_width_B, target_height), Image.Resampling.LANCZOS)
    else:
        imgB_resized = imgB

    combined_width = imgA.width + imgB_resized.width
    combined_img = Image.new('RGB', (combined_width, target_height), (255, 255, 255))

    combined_img.paste(imgA, (0, 0)) 
    combined_img.paste(imgB_resized, (imgA.width, 0))

    combined_img.save(save_path, dpi=(150, 150))
    # print(f"Combined image saved to: {save_path}")

def plot_map(data_2d, lat, lon, cmap, norm, save_path, atom_meaning_path, title):
    fig = plt.figure(figsize=(10, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())

    ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())

    mesh = ax.pcolormesh(lon, lat, data_2d, cmap=cmap, norm=norm, shading='auto' )

    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS)
    ax.add_feature(cfeature.STATES, linewidth=0.5)


    cbar = plt.colorbar(mesh, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label("Atom ID (0 ~ 4095)")

    # # ===== flatten =====
    flat = data_2d.view(-1)

    # # ===== count =====
    values, counts = torch.unique(flat, return_counts=True)

    # # ===== sort by frequency (descending) =====
    counts, idx = counts.sort(descending=True)
    values = values[idx]

    # # ===== print top 20 =====
    max_indice = values[0].item()

    total_elements = flat.numel()  # 或是 counts.sum()
    max_proportion = counts[0].item() / total_elements

    ax.set_title(f"{title}, atom # {max_indice} was the most chosen atom ({max_proportion:.2%})")
    values[:10]
    
    save_atom_choice_path = os.path.join(save_path, "single_choice")
    os.makedirs(save_atom_choice_path, exist_ok=True)
    save_atom_choice_path = os.path.join(save_atom_choice_path, f"{select_date}.png")

    plt.savefig(save_atom_choice_path, dpi=150, bbox_inches='tight')

    meaning_date = atom_meaning_path.split("/")[-1]
    specific_atom_meaning_path = os.path.join(atom_meaning_path, f"codeword_{max_indice}.png")

    if os.path.exists(specific_atom_meaning_path):
        save_choice_and_meaning = os.path.join(save_path, "choice_meaning", meaning_date)
        os.makedirs(save_choice_and_meaning, exist_ok=True)
        save_choice_and_meaning = os.path.join(save_choice_and_meaning, f"{select_date}.png")
        combine_images_horizontally(save_atom_choice_path, specific_atom_meaning_path, save_choice_and_meaning)
    else:
        print(f"Warning: Atom meaning file not found at {specific_atom_meaning_path}. Saving analysis map only.")

entropy_setting = args.atom_choice_path.split("/")[-3]
filename = os.path.basename(args.atom_choice_path)
batch_idx = int(filename.split(".pt")[0])

for i in tqdm(range(data.shape[0])):  # iterate batch
    patch_map = data[i]  # (67, 113)

    # unpatchify
    full_map = unpatchify(patch_map, args.patch_size)

    select_date = datetime(2024, 1, 1, 0) + timedelta(hours=args.test_batch_size * batch_idx + i)
    select_date = select_date.strftime("%Y%m%d%H")

    save_root = os.path.join(args.save_atom_choice_dir, "analysis_atoms_log", "atom_choice_image", entropy_setting)


    plot_map(full_map, lat2d, lon2d, cmap, norm, save_root, args.atom_meaning_path, title=f"{select_date}")

