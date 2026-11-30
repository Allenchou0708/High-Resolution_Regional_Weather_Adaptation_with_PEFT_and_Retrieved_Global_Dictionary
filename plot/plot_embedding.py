import os
import sys
import argparse
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import xarray as xr

# dataset
from dataset import Global_ERA5_month

# aurora
sys.path.append('./aurora')
from aurora.model.aurora import AuroraSmall
from aurora.batch import Batch, Metadata


def ensure_lat_lon(lat, lon, H: int | None = None, W: int | None = None):
    """根據實際 H/W 對齊緯經度長度；若未提供 H/W，僅做張量化與攤平，不強制 140/180"""
    if not isinstance(lat, torch.Tensor):
        lat = torch.tensor(lat, dtype=torch.float32)
    if not isinstance(lon, torch.Tensor):
        lon = torch.tensor(lon, dtype=torch.float32)

    # 攤平成 1D
    if lat.dim() == 2:
        lat = lat[:, 0]
    elif lat.dim() > 1:
        lat = lat.flatten()
    if lon.dim() == 2:
        lon = lon[0, :]
    elif lon.dim() > 1:
        lon = lon.flatten()

    # 依 H/W 校正長度
    if H is not None and (lat.numel() != H):
        lat = torch.linspace(90, -90, H, dtype=torch.float32)
    if W is not None and (lon.numel() != W):
        # 均勻分佈於 [0, 360) 區間
        lon = torch.linspace(0, 360.0 - 360.0 / W, W, dtype=torch.float32)

    return lat, lon


def build_batch_from_input(input_data):
    """plot.py 的 Batch 構建，將 dict 轉成 Batch 物件"""
    # static
    static_vars = {}
    if "static_vars" in input_data:
        for k in ["z", "slt", "lsm"]:
            if k in input_data["static_vars"]:
                v = input_data["static_vars"][k]
                if not isinstance(v, torch.Tensor):
                    v = torch.tensor(v, dtype=torch.float32)
                # (H, W) 或 (B, H, W) 或 (B, T, H, W)
                if v.dim() == 1:
                    # (W,) -> (H, W) 假設先暫存，稍後再依 H 對齊
                    W = v.shape[0]
                    H = 140
                    v = v.unsqueeze(0).expand(H, W)
                elif v.dim() == 3:
                    v = v[0]
                elif v.dim() == 4:
                    v = v[0, 0]
                static_vars[k] = v

    # lat / lon（先取原始，之後依 H/W 校正）
    lat = input_data.get("lat", None)
    lon = input_data.get("lon", None)

    # time
    if "time" in input_data:
        t = input_data["time"]
        if isinstance(t, str):
            times = [datetime.strptime(t, "%Y%m%d%H")]
        elif isinstance(t, (list, tuple)):
            times = []
            for _t in t:
                if isinstance(_t, str):
                    times.append(datetime.strptime(_t, "%Y%m%d%H"))
                else:
                    times.append(_t)
        else:
            times = [t] if not isinstance(t, (list, tuple)) else t
    else:
        times = [datetime.now()]

    # surf -> (B, T, H, W)
    surf_vars = {}
    if "surf_vars" in input_data:
        for k, v in input_data["surf_vars"].items():
            if not isinstance(v, torch.Tensor):
                v = torch.tensor(v, dtype=torch.float32)
            if v.dim() == 2:  # (H, W)
                v = v.unsqueeze(0).unsqueeze(0)
            elif v.dim() == 3:  # (T, H, W)
                v = v.unsqueeze(0)
            surf_vars[k] = v

    # atmos -> (B, T, C, H, W)
    atmos_vars = {}
    if "atmos_vars" in input_data:
        for k, v in input_data["atmos_vars"].items():
            if not isinstance(v, torch.Tensor):
                v = torch.tensor(v, dtype=torch.float32)
            if v.dim() == 3:  # (C, H, W)
                v = v.unsqueeze(0).unsqueeze(0)
            elif v.dim() == 4:  # (T, C, H, W)
                v = v.unsqueeze(0)
            atmos_vars[k] = v

    # 依實際資料決定 H/W，並回頭校正 lat/lon
    H = W = None
    if len(surf_vars) > 0:
        sample = next(iter(surf_vars.values()))  # (B, T, H, W)
        H, W = sample.shape[-2], sample.shape[-1]
    elif len(atmos_vars) > 0:
        sample = next(iter(atmos_vars.values()))  # (B, T, C, H, W)
        H, W = sample.shape[-2], sample.shape[-1]

    if lat is None:
        lat = torch.linspace(90, -90, H if H is not None else 140, dtype=torch.float32)
    if lon is None:
        W_guess = W if W is not None else 180
        lon = torch.linspace(0, 360.0 - 360.0 / W_guess, W_guess, dtype=torch.float32)

    lat, lon = ensure_lat_lon(lat, lon, H, W)

    # pressure layer
    atmos_levels = ()
    if "atmos_levels" in input_data:
        al = input_data["atmos_levels"]
        if isinstance(al, torch.Tensor):
            if al.ndim == 0:
                atmos_levels = (int(al.item()),)
            elif al.ndim == 1:
                atmos_levels = tuple(int(x.item()) for x in al)
            elif al.ndim > 1:
                atmos_levels = tuple(int(x.item()) for x in al[0])
        elif isinstance(al, (list, tuple)):
            if len(al) == 0:
                atmos_levels = ()
            elif isinstance(al[0], (list, tuple, np.ndarray, torch.Tensor)):
                atmos_levels = tuple(int(x) for x in al[0])
            else:
                atmos_levels = tuple(int(x) for x in al)

    batch = Batch(
        surf_vars=surf_vars,
        static_vars=static_vars,
        atmos_vars=atmos_vars,
        metadata=Metadata(lat=lat, lon=lon, time=times, atmos_levels=atmos_levels),
    )
    return batch


def get_dataset_index(start_time: datetime, date_str: str, leadtime: int) -> int:
    input_time = datetime.strptime(date_str, "%Y%m%d%H")
    hours_diff = int((input_time - start_time).total_seconds() / 3600)
    return hours_diff


def get_global_batch(dataset: Global_ERA5_month, date_str: str, leadtime: int):
    idx = get_dataset_index(dataset.start_time, date_str, leadtime)
    input_data, labels = dataset[idx]
    # plot.py：在 __getitem__ 已經堆好了時間維度，這裡只需擴 batch 維度
    for var_type in ['surf_vars', 'atmos_vars']:
        for var_name in input_data[var_type]:
            input_data[var_type][var_name] = input_data[var_type][var_name].unsqueeze(0)
    return input_data, labels


def encode_patches(model: AuroraSmall, batch: Batch, leadtime_hours: int):
    """Aurora.forward 的前處理並直接呼叫 encoder 取得 (B, L, D)"""
    p = next(model.parameters())

    # norm、 crop patch、to device
    batch = batch.type(p.dtype)
    batch = batch.normalise(surf_stats=model.surf_stats)
    batch = batch.crop(patch_size=model.patch_size)
    batch = batch.to(p.device)

    # H, W patch nums
    H, W = batch.spatial_shape
    P = model.patch_size
    h_patches = H // P
    w_patches = W // P

    # insert static batch/history dim (B, T)
    B, T = next(iter(batch.surf_vars.values())).shape[:2]
    batch = Batch(
        surf_vars=batch.surf_vars,
        static_vars={k: v[None, None].repeat(B, T, 1, 1) for k, v in batch.static_vars.items()},
        atmos_vars=batch.atmos_vars,
        metadata=batch.metadata,
    )

    # get encoder output (B, L, D)
    x = model.encoder(batch, lead_time=timedelta(hours=leadtime_hours))

    # L = latent_levels * h_patches * w_patches
    c_levels = model.encoder.latent_levels
    D = x.shape[-1]
    x = x.reshape(B, c_levels, h_patches, w_patches, D)

    # 聚合不同 latent level，得到 (B, h_patches, w_patches, D)
    x_spatial = x.mean(dim=1)
    return x_spatial, (h_patches, w_patches, P)


def build_region_mask(lat: torch.Tensor, lon: torch.Tensor, bounds):
    """建立區域 mask；bounds=(lat_min, lat_max, lon_min, lon_max)"""
    lat_np = lat.cpu().numpy()
    lon_np = lon.cpu().numpy()
    lat_grid, lon_grid = np.meshgrid(lat_np, lon_np, indexing='ij')
    lat_min, lat_max, lon_min, lon_max = bounds
    mask = (lat_grid >= lat_min) & (lat_grid <= lat_max) & (lon_grid >= lon_min) & (lon_grid <= lon_max)
    return mask  # (H, W)


def region_patch_indices(mask_hw: np.ndarray, P: int):
    """將像素級 mask 匯總到 patch 級別，回傳落在區域內的 patch 索引清單"""
    H, W = mask_hw.shape
    h_patches = H // P
    w_patches = W // P
    patch_ids = []
    for i in range(h_patches):
        for j in range(w_patches):
            hs, he = i * P, (i + 1) * P
            ws, we = j * P, (j + 1) * P
            if mask_hw[hs:he, ws:we].any():
                patch_ids.append(i * w_patches + j)
    return np.array(patch_ids, dtype=np.int64), (h_patches, w_patches)


def upsample_patch_map_to_grid(patch_map_hw: np.ndarray, P: int):
    """將 (h_patches, w_patches) 的 patch 地圖上採樣到 (H, W) = (h_patches*P, w_patches*P)"""
    return np.kron(patch_map_hw, np.ones((P, P), dtype=patch_map_hw.dtype))


def visualise_similarity(sim_grid: np.ndarray, lat: torch.Tensor, lon: torch.Tensor, title: str, save_path: str, region_bounds=None, patch_bounds=None, vmin=None, vmax=None):
    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
    # global extent with safe limits (avoid 0 == 360 wrap issue) and keep aspect
    ax.set_global()
    ax.set_aspect('auto')

    # 固定色階（若未提供則使用資料本身範圍）
    vmin_val = float(vmin) if vmin is not None else float(np.nanmin(sim_grid))
    vmax_val = float(vmax) if vmax is not None else float(np.nanmax(sim_grid))

    im = ax.pcolormesh(
        lon.cpu().numpy(),
        lat.cpu().numpy(),
        sim_grid,
        cmap='RdYlBu_r',
        vmin=vmin_val,
        vmax=vmax_val,
        transform=ccrs.PlateCarree(),
        shading='auto',
    )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)
    gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4, linestyle='--')
    try:
        gl.top_labels = False
        gl.right_labels = False
    except Exception:
        pass

    # draw region bounds as black rectangle
    if region_bounds is not None:
        try:
            from matplotlib.patches import Rectangle
            lat_min, lat_max, lon_min, lon_max = region_bounds
            rect = Rectangle((lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                             linewidth=1.2, edgecolor='black', facecolor='none',
                             transform=ccrs.PlateCarree(), zorder=5)
            ax.add_patch(rect)
        except Exception:
            pass

    # draw single patch bounds as red rectangle (for mode==single)
    if patch_bounds is not None:
        try:
            from matplotlib.patches import Rectangle
            plat_min, plat_max, plon_min, plon_max = patch_bounds
            prect = Rectangle((plon_min, plat_min), plon_max - plon_min, plat_max - plat_min,
                              linewidth=1.5, edgecolor='red', facecolor='none',
                              transform=ccrs.PlateCarree(), zorder=6)
            ax.add_patch(prect)
        except Exception:
            pass

    # right vertical, narrow colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, fraction=0.035)
    # cbar.set_label('Cosine similarity', fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    plt.title(title, fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='out')
    parser.add_argument('--leadtime', type=int, default=6)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--date', type=str, required=True, help='2023010100')
    parser.add_argument('--region_bounds', type=float, nargs=4, default=[40.0, 100.0, 5.0, 145.0], help='lat_min lat_max lon_min lon_max')
    parser.add_argument('--similarity', type=str, choices=['cosine', 'pearson'], default='cosine', help='similarity metric')
    parser.add_argument('--mode', type=str, choices=['average', 'single'], default='average')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Global_ERA5_month -> Batch
    dataset = Global_ERA5_month(split='test', root=args.root_dir, leadtime=args.leadtime, step=args.steps)
    input_data, labels = get_global_batch(dataset, args.date, args.leadtime)

    batch = build_batch_from_input(input_data)

    # 2) load AuroraSmall ck, through encoder to generate 3D patch embeddings
    model = AuroraSmall(use_lora=False, autocast=True)
    model.load_checkpoint("microsoft/aurora", "aurora-0.25-small-pretrained.ckpt", strict=False)
    model.eval()
    device = torch.device('cpu')
    model = model.to(device)

    # get global patch embidding：x_spatial -> (B, h_patches, w_patches, D)
    with torch.no_grad():
        x_spatial, (h_patches, w_patches, P) = encode_patches(model, batch, args.leadtime)
    # 只取 batch 維度 0
    global_patch_embeddings = x_spatial[0]  # (h_patches, w_patches, D)

    # get their lat and lon
    lat = batch.metadata.lat
    lon = batch.metadata.lon

    # 3) define reginal and get patch embedding
    region_bounds = tuple(args.region_bounds)  # (lat_min, lat_max, lon_min, lon_max)
    mask_hw = build_region_mask(lat, lon, region_bounds)
    region_ids, (hp, wp) = region_patch_indices(mask_hw, P)

    if region_ids.size == 0:
        print('[Warning] This area did not cover any patch, redefine bounds')
        return

    # 4) reginal average embedding (A representative)
    # (h_patches, w_patches, D) flatten to (N, D) for index
    N = h_patches * w_patches
    D = global_patch_embeddings.shape[-1]
    global_flat = global_patch_embeddings.reshape(N, D)  # (N, D)

    region_vecs = global_flat[region_ids]  # (N_region, D)

    # 5) Similarity and visualisation
    input_time = datetime.strptime(args.date, "%Y%m%d%H")
    forecast_time = input_time + timedelta(hours=args.leadtime)
    forecast_time_str = forecast_time.strftime("%Y-%m-%d %H:%M")

    def compute_similarity_map(query_vec: torch.Tensor) -> np.ndarray:
        # query_vec: (1, D)
        if args.similarity == 'cosine':
            q_n = F.normalize(query_vec, dim=-1)
            g_n = F.normalize(global_flat, dim=-1)
            s_flat = torch.matmul(g_n, q_n.T).squeeze(-1)
        else:  # pearson (centered cosine)
            q_c = query_vec - query_vec.mean(dim=-1, keepdim=True)
            g_c = global_flat - global_flat.mean(dim=-1, keepdim=True)
            q_std = q_c.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
            g_std = g_c.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
            q_u = q_c / q_std
            g_u = g_c / g_std
            s_flat = torch.matmul(g_u, q_u.T).squeeze(-1)
        return s_flat.reshape(h_patches, w_patches).cpu().numpy()

    if getattr(args, 'mode', 'average') == 'single':
        # 逐一針對區域內每個 patch 輸出一張全球相似度圖，並記錄其邊界與編號
        patch_infos = []  # list of (k, (lat_min, lat_max, lon_min, lon_max))
        for k, ridx in enumerate(region_ids.tolist(), start=1):
            query = global_flat[ridx:ridx+1]  # (1, D)
            sim_map = compute_similarity_map(query)
            sim_grid = upsample_patch_map_to_grid(sim_map, P)

            # 單一 patch 邊框（覆蓋 region_bounds 以標示該 patch）
            i = ridx // w_patches
            j = ridx % w_patches
            hs, he = i * P, (i + 1) * P
            ws, we = j * P, (j + 1) * P
            # use cell-edge aware bounds to cover exactly P×P cells
            dlon = float(lon[1] - lon[0]) if lon.numel() > 1 else 0.0
            dlat = float(lat[1] - lat[0]) if lat.numel() > 1 else 0.0
            cell_w = abs(dlon)
            cell_h = abs(dlat)
            lat_high = max(float(lat[hs]), float(lat[he-1])) + cell_h / 2.0
            lat_low  = min(float(lat[hs]), float(lat[he-1])) - cell_h / 2.0
            lon_left = float(lon[ws]) - cell_w / 2.0
            lon_right = lon_left + cell_w * P
            patch_bounds = (
                lat_low, lat_high, lon_left, lon_right
            )
            patch_infos.append((k, patch_bounds))

            title = (
                f'Single-patch vs Global {args.similarity} similarity (#{k})\n'
                f'Init: {input_time.strftime("%Y-%m-%d %H:%M")}, Lead: {args.leadtime}h, Forecast: {forecast_time_str}'
            )
            save_path = os.path.join(
                args.output_dir,
                f'{args.similarity}_patch{k:03d}_{args.date}.png'
            )
            visualise_similarity(
                sim_grid, lat, lon, title, save_path,
                region_bounds=region_bounds, patch_bounds=patch_bounds,
                vmin=0.5 if args.similarity in ['cosine', 'pearson'] else None,
                vmax=1.0 if args.similarity in ['cosine', 'pearson'] else None,
            )
            print(f"Saved: {save_path}")

        # 繪製區域內 patch 網格與編號的索引圖（非全球視圖）
        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            fig = plt.figure(figsize=(9, 7))
            ax = fig.add_subplot(111, projection=ccrs.PlateCarree())
            # 設置只顯示區域範圍
            lat_min, lat_max, lon_min, lon_max = region_bounds
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.4)
            gl = ax.gridlines(draw_labels=True, linewidth=0.2, color='gray', alpha=0.4, linestyle='--')
            try:
                gl.top_labels = False
                gl.right_labels = False
            except Exception:
                pass

            # 畫出 region 黑框
            rrect = Rectangle((lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
                               linewidth=1.2, edgecolor='black', facecolor='none',
                               transform=ccrs.PlateCarree(), zorder=3)
            ax.add_patch(rrect)

            # 畫出每個 patch 的格線與編號（紅框＋居中數字）
            for k, (plat_min, plat_max, plon_min, plon_max) in patch_infos:
                prect = Rectangle((plon_min, plat_min), plon_max - plon_min, plat_max - plat_min,
                                  linewidth=1.0, edgecolor='red', facecolor='none',
                                  transform=ccrs.PlateCarree(), zorder=4)
                ax.add_patch(prect)
                # 標註編號於中心
                cx = (plon_min + plon_max) / 2.0
                cy = (plat_min + plat_max) / 2.0
                ax.text(cx, cy, f"{k}", color='red', fontsize=8, fontweight='bold',
                        ha='center', va='center', transform=ccrs.PlateCarree(), zorder=5)

            plt.title(f'Region patch index map (N={len(patch_infos)})', fontweight='bold')
            index_save = os.path.join(args.output_dir, f'{args.similarity}_patch_index_map_{args.date}.png')
            plt.tight_layout()
            plt.savefig(index_save, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved: {index_save}")
        except Exception as e:
            print(f"[Warn] Failed to draw patch index map: {e}")
    else:
        # average mode（區域代表向量）
        region_repr = region_vecs.mean(dim=0, keepdim=True)  # (1, D)
        sim_map = compute_similarity_map(region_repr)
        sim_grid = upsample_patch_map_to_grid(sim_map, P)

        title = (
            f'Region versus Global Embedding {args.similarity} similarity\n'
            f'Init: {input_time.strftime("%Y-%m-%d %H:%M")}, Lead: {args.leadtime}h, Forecast: {forecast_time_str}'
        )
        save_path = os.path.join(args.output_dir, f'{args.similarity}_similarity_{args.date}.png')
        visualise_similarity(
            sim_grid, lat, lon, title, save_path,
            region_bounds=region_bounds,
            vmin=0.5 if args.similarity in ['cosine', 'pearson'] else None,
            vmax=1.0 if args.similarity in ['cosine', 'pearson'] else None,
        )
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
