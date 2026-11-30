import glob
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta


# ============================================================
# Helper: Crop Height, Weight to multiple-of-4 (for Aurora) 
# ============================================================
def crop_to_multiple_of_4_numpy(arr, crop_size=None):
    """Crop array to multiple-of-4 and optionally to fixed (H,W)."""
    if arr.ndim == 2:
        h, w = arr.shape
        new_h, new_w = (h // 4) * 4, (w // 4) * 4
        arr = arr[:new_h, :new_w]
    elif arr.ndim == 3:
        c, h, w = arr.shape
        new_h, new_w = (h // 4) * 4, (w // 4) * 4
        arr = arr[:, :new_h, :new_w]

    if crop_size is not None:
        H, W = crop_size
        if arr.ndim == 2:
            arr = arr[:H, :W]
        elif arr.ndim == 3:
            arr = arr[:, :H, :W]

    return arr


# ============================================================
# >>> NEW: Flip helper function <<<
# ============================================================
def flip_south_to_north(arr):
    """Flip SOUTH→NORTH (HRRR) to NORTH→SOUTH for Aurora."""
    if arr.ndim == 2:
        return np.flipud(arr).copy()  # <<< FIX HERE
    elif arr.ndim == 3:
        return np.flip(arr, axis=1).copy()  # <<< FIX HERE
    return arr.copy()

# ============================================================
# HRRR Dataset for Aurora
# ============================================================
class HRRR(Dataset):
    def __init__(self, split, root, leadtime, step, dev=False, crop_size=(528, 896)):
        self.crop_size = crop_size
        print(f"[HRRR] Crop size = {self.crop_size}")

        splits = {
            'train': ['2021'],
            'val':   ['2021'],
            'test':  ['2021'],
        }

        years = splits[split]
        self.root = root

        # Collect all *_sfc.nc files
        self.sfc_dir = []
        for y in years:
            self.sfc_dir += sorted(glob.glob(f"{root}/{y}/*/*/*_sfc.nc"))

        if dev : 
            self.sfc_dir = self.sfc_dir[:int(len(self.sfc_dir) * 0.002)]
        
        # print(len(self.sfc_dir))

        # Determine dataset start time from filename
        first_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(first_name, "%Y%m%d%H")

        # Load static once
        self.static_ds = xr.open_mfdataset(f"{root}/static/*.nc")

        self.leadtime = leadtime
        self.step = step if split == 'test' else 1

    # ------------------------------------------------------------
    # the first (self.step + 1) * self.leadtime don't have t-1 and t, so they are not data
    def __len__(self):
        return len(self.sfc_dir) - (self.step + 1) * self.leadtime

    # ------------------------------------------------------------
    def __getitem__(self, index):

        # ---------------- time steps ----------------
        time_list = [
            self.start_time + timedelta(hours=index + i * self.leadtime)
            for i in range(self.step + 2)
        ]

        sfc_list = [
            xr.open_dataset(f'{self.root}/{t:%Y}/{t:%Y%m}/{t:%Y%m%d}/{t:%Y%m%d%H}_sfc.nc')
            for t in time_list
        ]
        upper_list = [
            xr.open_dataset(f'{self.root}/{t:%Y}/{t:%Y%m}/{t:%Y%m%d}/{t:%Y%m%d%H}_upper.nc')
            for t in time_list
        ]

        # ============================================================
        # Latitude / longitude
        # ============================================================
        lat_np = upper_list[0]["latitude"].values.astype(np.float32)
        lon_np = upper_list[0]["longitude"].values.astype(np.float32)

        # Crop consistently
        lat_np = lat_np[:self.crop_size[0]]
        lon_np = lon_np[:self.crop_size[1]]

        # >>> CHANGED: flip latitude array <<<
        if lat_np[0] < lat_np[-1]:
            print("[HRRR] Flipping LAT to North→South")
            lat_np = lat_np[::-1]

        lat = torch.tensor(lat_np)
        lon = torch.tensor(lon_np)
        atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))

        # ============================================================
        # Helper: load & crop 
        # ============================================================
        def load_field(xr_field):
            """Load xarray var → numpy → crop → flip SOUTH→NORTH."""
            arr = xr_field.values[0]

            print(f"in load_field, arr shape = {arr.shape}")

            arr = crop_to_multiple_of_4_numpy(arr, self.crop_size).astype(np.float32)

            # >>> CHANGED: flip all loaded fields <<<
            arr = flip_south_to_north(arr)

            return torch.tensor(arr)

        # ============================================================
        # Prepare INPUT (2 time steps)
        # ============================================================
        input_surf = {
            "2t":  torch.stack([load_field(sfc_list[0]["t2m"]), load_field(sfc_list[1]["t2m"])], dim=0),
            "10u": torch.stack([load_field(sfc_list[0]["u10"]), load_field(sfc_list[1]["u10"])], dim=0),
            "10v": torch.stack([load_field(sfc_list[0]["v10"]), load_field(sfc_list[1]["v10"])], dim=0),
            "msl": torch.stack([load_field(sfc_list[0]["msl"]), load_field(sfc_list[1]["msl"])], dim=0),
        }

        input_atmos = {
            "t": torch.stack([load_field(upper_list[0]["t"]), load_field(upper_list[1]["t"])], dim=0),
            "u": torch.stack([load_field(upper_list[0]["u"]), load_field(upper_list[1]["u"])], dim=0),
            "v": torch.stack([load_field(upper_list[0]["v"]), load_field(upper_list[1]["v"])], dim=0),
            "q": torch.stack([load_field(upper_list[0]["q"]), load_field(upper_list[1]["q"])], dim=0),
            "z": torch.stack([load_field(upper_list[0]["z"]), load_field(upper_list[1]["z"])], dim=0),
        }

        # ============================================================
        # Static vars
        # ============================================================
        static_vars = {}
        for varname in ["z", "slt", "lsm"]:
            arr = self.static_ds[varname].values[0]
            arr = crop_to_multiple_of_4_numpy(arr, self.crop_size).astype(np.float32)

            # >>> CHANGED: flip static fields <<<
            arr = flip_south_to_north(arr)

            static_vars[varname] = torch.tensor(arr)

        # ===================== INPUT =====================
        input = {
            "surf_vars": input_surf,
            "atmos_vars": input_atmos,
            "static_vars": static_vars,
            "lat": lat,
            "lon": lon,
            "time": time_list[1].strftime("%Y%m%d%H"),
            "atmos_levels": atmos_levels,
        }

        # ============================================================
        # LABELS (future step)
        # ============================================================
        labels = []
        for i in range(self.step):
            tstep = {}

            tstep["surf_vars"] = {
                "2t":  load_field(sfc_list[i+2]["t2m"]).unsqueeze(0),
                "10u": load_field(sfc_list[i+2]["u10"]).unsqueeze(0),
                "10v": load_field(sfc_list[i+2]["v10"]).unsqueeze(0),
                "msl": load_field(sfc_list[i+2]["msl"]).unsqueeze(0),
            }

            tstep["atmos_vars"] = {
                "t": load_field(upper_list[i+2]["t"]).unsqueeze(0),
                "u": load_field(upper_list[i+2]["u"]).unsqueeze(0),
                "v": load_field(upper_list[i+2]["v"]).unsqueeze(0),
                "q": load_field(upper_list[i+2]["q"]).unsqueeze(0),
                "z": load_field(upper_list[i+2]["z"]).unsqueeze(0),
            }

            tstep["static_vars"] = static_vars
            tstep["lat"] = lat
            tstep["lon"] = lon
            tstep["time"] = time_list[2].strftime("%Y%m%d%H")
            tstep["atmos_levels"] = atmos_levels

            labels.append(tstep)

        return input, labels

if __name__ == "__main__":
    root = "/work/u9224358/hrrr_nc_check" 
    train_dataset = HRRR(split='train', root=root, leadtime=6, step=1)
    train_dataset[0]