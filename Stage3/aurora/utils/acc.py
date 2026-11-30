"""
ACC (Anomaly Correlation Coefficient) 與 WeatherBench 2 ERA5 小時氣候態對齊的工具。

與主流天氣深度學習評估一致：對相對於氣候態的異常場，以 cos(lat) 加權後計算
空間 Pearson 相關（見 WeatherBench 2 官方評估與 Pangu / GraphCast 等文獻常用寫法）。
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

log = logging.getLogger(__name__)

DEFAULT_WB2_CLIM_ZARR = (
    "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_1440x721.zarr"
)

# Aurora 變數簡名 -> WeatherBench2 era5-hourly-climatology zarr 內變數名
AURORA_TO_WB2: Dict[str, Optional[str]] = {
    "2t": "2m_temperature",
    "10u": "10m_u_component_of_wind",
    "10v": "10m_v_component_of_wind",
    "msl": "mean_sea_level_pressure",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "q": "specific_humidity",
    "z": "geopotential",
    "w": None,
}

_ds_clim_cache: Dict[str, xr.Dataset] = {}


def vars_config_for_acc(vars_config: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """僅保留在 WB2 氣候態有對應的變數（例如排除垂直速度 w）。"""
    return {
        "surf_vars": [k for k in vars_config.get("surf_vars", []) if AURORA_TO_WB2.get(k)],
        "atmos_vars": [k for k in vars_config.get("atmos_vars", []) if AURORA_TO_WB2.get(k)],
    }


def normalize_climatology_uri(uri: Optional[str]) -> str:
    """將 CLI 誤傳的字面常數或空字串還原為預設 GCS zarr。"""
    if uri is None:
        return DEFAULT_WB2_CLIM_ZARR
    u = str(uri).strip()
    if u == "" or u == "DEFAULT_WB2_CLIM_ZARR":
        return DEFAULT_WB2_CLIM_ZARR
    return u


def _local_climatology_sample_ok(ds: xr.Dataset) -> bool:
    """
    抽樣檢查本機 zarr 是否含有效數值。
    若寫入不完整（僅 .zarray、無 chunk 或全為 fill NaN），樣本會幾乎全 NaN。
    """
    cand = [v for v in ("2m_temperature", "mean_sea_level_pressure", "temperature") if v in ds.data_vars]
    if not cand:
        cand = list(ds.data_vars.keys())[:2]
    for v in cand:
        da = ds[v]
        idx: Dict[str, int] = {}
        for d in ("hour", "dayofyear"):
            if d in da.dims:
                idx[d] = 0
        if "level" in da.dims:
            idx["level"] = 0
        try:
            sl = da.isel(idx) if idx else da
            arr = sl.values
            if hasattr(arr, "compute"):
                arr = arr.compute()
            arr = np.asarray(arr, dtype=np.float64)
        except Exception:
            continue
        if arr.size == 0:
            continue
        if float(np.isfinite(arr).mean()) > 0.01:
            return True
    return False


def open_wb2_climatology(uri: str = DEFAULT_WB2_CLIM_ZARR) -> xr.Dataset:
    """延遲開啟 WB2 zarr（可為 gs:// 或本機路徑），並做簡單快取。"""
    uri = normalize_climatology_uri(uri)
    if uri in _ds_clim_cache:
        return _ds_clim_cache[uri]

    if uri.startswith("gs://") or uri.startswith("gcs://"):
        try:
            import gcsfs
        except ImportError as e:
            raise ImportError("從 GCS 讀取氣候態需要安裝 gcsfs") from e
        fs = gcsfs.GCSFileSystem(token="anon")
        store = fs.get_mapper(uri.replace("gcs://", "gs://"))
    else:
        store = uri

    try:
        ds = xr.open_zarr(store, consolidated=True)
    except KeyError:
        ds = xr.open_zarr(store, consolidated=False)
    except ValueError as e:
        if "zmetadata" in str(e).lower():
            ds = xr.open_zarr(store, consolidated=False)
        else:
            raise

    is_remote = uri.startswith("gs://") or uri.startswith("gcs://")
    if not is_remote and not _local_climatology_sample_ok(ds):
        log.warning(
            "本機氣候態「%s」抽樣幾乎全為 NaN（常見於 zarr 未完整寫入）。"
            "改載入 GCS 全球氣候態以計算 ACC：%s",
            uri,
            DEFAULT_WB2_CLIM_ZARR,
        )
        ds.close()
        return open_wb2_climatology(DEFAULT_WB2_CLIM_ZARR)

    _ds_clim_cache[uri] = ds
    return ds


def _find_coord_name(ds_or_da: Union[xr.Dataset, xr.DataArray], candidates: Sequence[str]) -> str:
    for c in candidates:
        if c in ds_or_da.coords or c in ds_or_da.dims:
            return c
    raise ValueError(f"找不到緯度/經度座標，候選 {candidates}；實際 coords={list(ds_or_da.coords)}")


def _lat_lon_names(ds: xr.Dataset) -> Tuple[str, str]:
    lat_n = _find_coord_name(ds, ("latitude", "lat"))
    lon_n = _find_coord_name(ds, ("longitude", "lon"))
    return lat_n, lon_n


def _query_lat_lon_2d(
    lat_t: torch.Tensor,
    lon_t: torch.Tensor,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    由 Batch metadata 還原與 surf (H,W) 對齊的查詢網格。
    支援 1D（長度 H 的 lat × 長度 W 的 lon）與 2D（regrid 常見的 (H,W) lat/lon）。
    """
    lat_np = lat_t.detach().cpu().numpy().astype(np.float64)
    lon_np = lon_t.detach().cpu().numpy().astype(np.float64)
    if lat_np.ndim == 1 and lon_np.ndim == 1:
        if lat_np.shape[0] != H or lon_np.shape[0] != W:
            raise ValueError(
                f"1D lat/lon 與張量 (H,W) 不符: lat={lat_np.shape}, lon={lon_np.shape}, 需要 ({H},{W})"
            )
        lat2d, lon2d = np.meshgrid(lat_np, lon_np, indexing="ij")
        return lat2d, lon2d
    if lat_np.ndim == 2 and lon_np.ndim == 2:
        if lat_np.shape != (H, W) or lon_np.shape != (H, W):
            raise ValueError(
                f"2D lat/lon 形狀須為 ({H},{W})，實際 lat={lat_np.shape}, lon={lon_np.shape}"
            )
        return lat_np, lon_np
    raise ValueError(
        f"不支援的 lat/lon 形狀: lat.ndim={lat_np.ndim}, lon.ndim={lon_np.ndim}"
    )


def _interp_wb2_field_to_target(
    da: xr.DataArray,
    lat_query_2d: np.ndarray,
    lon_query_2d: np.ndarray,
) -> np.ndarray:
    """
    WB2 氣候場在規則 latitude/longitude 上，以雙線性插值到目標 (H,W) 查詢點
    （可為等度經緯網或任意曲線網格）。避免 xarray 對多維無標籤陣列 interp 的限制。
    """
    lat_n = _find_coord_name(da, ("latitude", "lat"))
    lon_n = _find_coord_name(da, ("longitude", "lon"))
    dims = list(da.dims)
    vals = np.asarray(da.values, dtype=np.float64)
    if vals.ndim != 2:
        raise ValueError(f"預期 2D 氣候場，實際 dims={dims} shape={vals.shape}")

    lat_coord = np.asarray(da[lat_n].values, dtype=np.float64)
    lon_coord = np.asarray(da[lon_n].values, dtype=np.float64)

    i_lat = dims.index(lat_n)
    i_lon = dims.index(lon_n)
    if i_lat == 0 and i_lon == 1:
        field = vals
    elif i_lat == 1 and i_lon == 0:
        field = vals.T
    else:
        raise ValueError(f"無法對應 lat/lon 軸順序: dims={dims}")

    if lat_coord[0] > lat_coord[-1]:
        lat_coord = lat_coord[::-1].copy()
        field = field[::-1, :].copy()
    if lon_coord[0] > lon_coord[-1]:
        lon_coord = lon_coord[::-1].copy()
        field = field[:, ::-1].copy()

    lq = lon_query_2d.astype(np.float64)
    lc_min, lc_max = float(lon_coord.min()), float(lon_coord.max())
    if lc_min >= 0 and np.nanmin(lq) < 0:
        lq = np.where(lq < 0, lq + 360.0, lq)
    elif lc_max <= 180.0 and np.nanmax(lq) > 180.0:
        lq = np.where(lq > 180.0, lq - 360.0, lq)

    interp = RegularGridInterpolator(
        (lat_coord, lon_coord),
        field,
        bounds_error=False,
        fill_value=np.nan,
        method="linear",
    )
    pts = np.stack([lat_query_2d.ravel(), lq.ravel()], axis=-1)
    out = interp(pts).reshape(lat_query_2d.shape).astype(np.float32)
    return out


def _squeeze_non_spatial(da: xr.DataArray) -> xr.DataArray:
    spatial = {"latitude", "longitude", "lat", "lon"}
    out = da
    for d in list(out.dims):
        if d not in spatial and out.sizes[d] == 1:
            out = out.isel({d: 0}, drop=True)
    return out


def _sel_time_surface(
    ds: xr.Dataset,
    wb2_var: str,
    when: datetime,
) -> xr.DataArray:
    """對 6-hourly 氣候態以 dayofyear / hour 最近鄰選取一層場。"""
    doy = int(when.timetuple().tm_yday)
    hr = int(when.hour)
    da = ds[wb2_var]
    out = da.sel(dayofyear=doy, method="nearest").sel(hour=hr, method="nearest")
    return _squeeze_non_spatial(out)


def _sel_time_level(
    ds: xr.Dataset,
    wb2_var: str,
    when: datetime,
    level_hpa: float,
) -> xr.DataArray:
    doy = int(when.timetuple().tm_yday)
    hr = int(when.hour)
    da = ds[wb2_var]
    s = da.sel(dayofyear=doy, method="nearest").sel(hour=hr, method="nearest")
    level_name = None
    for c in ("level", "pressure_level"):
        if c in s.dims:
            level_name = c
            break
    if level_name is None:
        raise ValueError(f"變數 {wb2_var} 無 level / pressure_level 維度，實際 dims={s.dims}")
    out = s.sel({level_name: level_hpa}, method="nearest")
    return _squeeze_non_spatial(out)


def _normalize_times_for_batch(times: Sequence[datetime], batch_size: int) -> Tuple[datetime, ...]:
    if len(times) == batch_size:
        return tuple(times)
    if len(times) == 1:
        return tuple(times[0] for _ in range(batch_size))
    raise ValueError(
        f"氣候態時間長度 {len(times)} 與 batch_size={batch_size} 不符，請傳每筆樣本一個 valid time"
    )


def build_climatology_batch_for_acc(
    reference_batch,
    ds_clim: xr.Dataset,
    times_per_sample: Sequence[datetime],
    vars_config: Dict[str, List[str]],
    device: torch.device,
):
    """
    依 WB2 氣候態與各樣本 valid time，在 reference_batch 的 lat/lon 網格上插值，組出與 pred/label 可廣播的 Batch。

    Args:
        reference_batch: aurora.batch.Batch（與 pred、label 同形狀之參考，通常用 label）。
        ds_clim: open_wb2_climatology() 回傳的 Dataset。
        times_per_sample: 長度為 B 的 valid time（或長度 1 則廣播）。
        vars_config: 與訓練相同的 surf_vars / atmos_vars 名單（可略過無 WB2 對應的變數）。
        device: 目標 device。
    """
    from aurora.batch import Batch, Metadata

    lat_t = reference_batch.metadata.lat
    lon_t = reference_batch.metadata.lon

    ref_key = next(iter(reference_batch.surf_vars.keys()))
    surf0 = reference_batch.surf_vars[ref_key]
    B, Th, H, W = surf0.shape
    lat2d_q, lon2d_q = _query_lat_lon_2d(lat_t, lon_t, H, W)
    times_t = _normalize_times_for_batch(list(times_per_sample), B)

    surf_clim: Dict[str, torch.Tensor] = {}
    atmos_clim: Dict[str, torch.Tensor] = {}

    for k in vars_config["surf_vars"]:
        wb2 = AURORA_TO_WB2.get(k)
        if wb2 is None or wb2 not in ds_clim:
            if wb2 is not None:
                log.warning("氣候態資料集中無變數 %s（Aurora 鍵 %s），略過 ACC 該項", wb2, k)
            continue
        planes = np.zeros((B, Th, H, W), dtype=np.float32)
        for b in range(B):
            da = _sel_time_surface(ds_clim, wb2, times_t[b])
            g = _interp_wb2_field_to_target(da, lat2d_q, lon2d_q)
            for ti in range(Th):
                planes[b, ti] = g
        surf_clim[k] = torch.from_numpy(planes).to(device=device, dtype=torch.float32)

    atmos_levels = tuple(int(x) for x in reference_batch.metadata.atmos_levels)
    for k in vars_config["atmos_vars"]:
        wb2 = AURORA_TO_WB2.get(k)
        if wb2 is None or wb2 not in ds_clim:
            if wb2 is not None:
                log.warning("氣候態資料集中無變數 %s（Aurora 鍵 %s），略過 ACC 該項", wb2, k)
            continue
        ref_a = reference_batch.atmos_vars[k]
        _, _, C, _, _ = ref_a.shape
        if C != len(atmos_levels):
            log.warning("變數 %s 層數與 metadata.atmos_levels 不一致，略過", k)
            continue
        vol = np.zeros((B, Th, C, H, W), dtype=np.float32)
        for b in range(B):
            for ci, lev in enumerate(atmos_levels):
                da = _sel_time_level(ds_clim, wb2, times_t[b], float(lev))
                g = _interp_wb2_field_to_target(da, lat2d_q, lon2d_q)
                for ti in range(Th):
                    vol[b, ti, ci] = g
        atmos_clim[k] = torch.from_numpy(vol).to(device=device, dtype=torch.float32)

    meta = Metadata(
        lat=lat_t.to(device),
        lon=lon_t.to(device),
        time=reference_batch.metadata.time,
        atmos_levels=reference_batch.metadata.atmos_levels,
    )
    return Batch(
        surf_vars=surf_clim,
        static_vars={k: v.to(device) for k, v in reference_batch.static_vars.items()},
        atmos_vars=atmos_clim,
        metadata=meta,
    )


def calculate_acc(
    pred: xr.DataArray,
    obs: xr.DataArray,
    ds_clim: xr.Dataset,
    clim_var_name: Optional[str] = None,
) -> xr.DataArray:
    """
    xarray 版 ACC：pred / obs 需含 time 與空間維度；氣候態以 dayofyear、hour 對齊。

    Args:
        pred: 預測場 DataArray。
        obs: 分析場 / 真值 DataArray。
        ds_clim: WB2 氣候態 Dataset。
        clim_var_name: ds_clim 中的變數名；若 None 則以 AURORA_TO_WB2[str(pred.name)] 或 pred.name 推斷。
    """
    lat_n = _find_coord_name(pred, ("latitude", "lat"))
    lon_n = _find_coord_name(pred, ("longitude", "lon"))

    day_of_year = pred.time.dt.dayofyear
    hour = pred.time.dt.hour
    clim = ds_clim.sel(dayofyear=day_of_year, hour=hour, method="nearest")

    vname = clim_var_name
    if vname is None:
        vname = AURORA_TO_WB2.get(str(pred.name), str(pred.name))
    c_pred = clim[vname]
    c_obs = clim[vname]

    pred_anomaly = pred - c_pred
    obs_anomaly = obs - c_obs

    weights = np.cos(np.deg2rad(pred[lat_n]))
    weights = weights / float(weights.mean())

    num = (weights * pred_anomaly * obs_anomaly).sum(dim=[lat_n, lon_n])
    dp = (weights * pred_anomaly**2).sum(dim=[lat_n, lon_n])
    do = (weights * obs_anomaly**2).sum(dim=[lat_n, lon_n])
    den = np.sqrt(dp * do)
    acc = num / xr.where(den == 0, np.nan, den)
    return acc.mean(dim="time", skipna=True)
