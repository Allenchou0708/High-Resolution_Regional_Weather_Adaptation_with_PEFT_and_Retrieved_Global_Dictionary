import glob
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import time
import ipdb

class East_Asia_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2023'],
            'val': ['2023'],
            'test': ['2023'],
        }

        years = splits[split]
        self.root = root
        self.sfc_dir = []
        for year in years:
            sfc_path = f'{root}/{year}/*/*/*_sfc.nc'
            self.sfc_dir += sorted(glob.glob(sfc_path))
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name,"%Y%m%d%H")

        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)

        self.lat_min = 5.0
        self.lat_max = 40.0
        self.lon_min = 100.0
        self.lon_max = 145.0

        self._init_spatial_indices()
        self._preprocess_static_data()

        self.leadtime = leadtime
        self.step = step if (split == 'test') else 1
        self.lat_slice = slice(self.lat_start_idx, self.lat_end_idx)
        self.lon_slice = slice(self.lon_start_idx, self.lon_end_idx)
        self.n_lat = self.lat_end_idx - self.lat_start_idx - 1  # -1 for [:-1]
        self.n_lon = self.lon_end_idx - self.lon_start_idx - 1
        self.spatial_shape = (self.n_lat, self.n_lon)
        self.sfc_var_map = [("2t", "t2m"), ("10u", "u10"), ("10v", "v10"), ("msl", "msl")]
        self.atmos_var_list = ["t", "u", "v", "q", "z"]

    def _init_spatial_indices(self):
        """Initialize spatial indices by reading coordinates from first file."""
        # Read first file to get coordinate structure
        sample_file = self.sfc_dir[0]
        sample_ds = xr.open_dataset(sample_file.replace('_sfc.nc', '_upper.nc'))

        # Get latitude and longitude arrays
        lat_array = sample_ds["latitude"].values
        lon_array = sample_ds["longitude"].values

        # Find latitude indices (5N ~ 40N)
        # Note: ERA5 lat is typically descending (90N to -90S)
        lat_mask = (lat_array >= self.lat_min) & (lat_array <= self.lat_max)
        lat_indices = np.where(lat_mask)[0]

        if len(lat_indices) == 0:
            sample_ds.close()
            raise ValueError(f"No latitude indices found for range [{self.lat_min}, {self.lat_max}]. "
                           f"Available range: [{lat_array.min():.2f}, {lat_array.max():.2f}]")

        # Ensure indices are in correct order (start < end)
        self.lat_start_idx = int(min(lat_indices))
        self.lat_end_idx = int(max(lat_indices)) + 1  # +1 for slice (exclusive end)

        # Find longitude indices (100E ~ 145E)
        # Handle both 0-360 and -180-180 formats
        lon_mask = (lon_array >= self.lon_min) & (lon_array <= self.lon_max)
        lon_indices = np.where(lon_mask)[0]

        if len(lon_indices) == 0:
            # Try alternative: if lon is in 0-360 format, values are already correct
            # If lon is in -180-180 format, we need to check if range wraps around
            if lon_array.min() < 0 and lon_array.max() <= 180:
                # -180 to 180 format: 100-145 is already correct, but might not exist
                # This case should have been caught above, so this is a fallback
                pass
            elif lon_array.max() > 180:
                # 0-360 format: 100-145 should work directly
                # If still no match, there might be an issue with the data
                pass

            sample_ds.close()
            raise ValueError(f"No longitude indices found for range [{self.lon_min}, {self.lon_max}]. "
                           f"Available range: [{lon_array.min():.2f}, {lon_array.max():.2f}]. "
                           f"Format: {'0-360' if lon_array.max() > 180 else '-180-180'}")

        # Handle longitude wrapping: ensure indices are contiguous
        # For 0-360 format, indices should be contiguous
        # For -180-180 format, if range crosses 180, indices might wrap
        if len(lon_indices) > 1 and lon_indices[-1] - lon_indices[0] != len(lon_indices) - 1:
            # Non-contiguous indices - might indicate wrapping issue
            # For now, take the first contiguous block
            lon_indices = np.array(sorted(lon_indices))
            # Find the largest contiguous block
            diff = np.diff(lon_indices)
            breaks = np.where(diff > 1)[0]
            if len(breaks) > 0:
                # Take the first contiguous block
                lon_indices = lon_indices[:breaks[0]+1]

        self.lon_start_idx = int(min(lon_indices))
        self.lon_end_idx = int(max(lon_indices)) + 1  # +1 for slice (exclusive end)

        sample_ds.close()

    def _preprocess_static_data(self):
        """Pre-crop static data to avoid repeated processing in __getitem__."""
        # Crop static variables once during initialization
        static_z_full = self.static_ds["z"].values
        static_z_cropped = static_z_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
        self.static_z = torch.tensor(static_z_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

        static_slt_full = self.static_ds["slt"].values
        static_slt_cropped = static_slt_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
        self.static_slt = torch.tensor(static_slt_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

        static_lsm_full = self.static_ds["lsm"].values
        static_lsm_cropped = static_lsm_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
        self.static_lsm = torch.tensor(static_lsm_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

    def __len__(self):
        return len(self.sfc_dir) - (self.step + 1) * self.leadtime

    def __getitem__(self, index):
        total_start = time.time()
        time_list = [self.start_time + timedelta(hours=index+i*self.leadtime)
                     for i in range(self.step+2)]

        # === FILE OPENING ===
        file_open_start = time.time()
        sfc_list = []
        upper_list = []

        for i in range(self.step+2):
            sfc_path = f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_sfc.nc'
            upper_path = sfc_path.replace('_sfc.nc', '_upper.nc')

            try:
                sfc_list.append(xr.open_dataset(sfc_path, engine='netcdf4', decode_times=False))
                upper_list.append(xr.open_dataset(upper_path, engine='netcdf4', decode_times=False))
            except:
                sfc_list.append(xr.open_dataset(sfc_path, decode_times=False))
                upper_list.append(xr.open_dataset(upper_path, decode_times=False))
        file_open_time = time.time() - file_open_start

        # === COORDINATE EXTRACTION ===
        coord_start = time.time()
        # latitude and longitude are 1D coordinate variables, no need for isel
        lat = torch.from_numpy(upper_list[0]["latitude"].values[self.lat_start_idx:self.lat_end_idx][:-1].astype(np.float32))
        lon = torch.from_numpy(upper_list[0]["longitude"].values[self.lon_start_idx:self.lon_end_idx][:-1].astype(np.float32))
        atmos_levels = torch.from_numpy(upper_list[0]["pressure_level"].values.astype(np.int32))
        coord_time = time.time() - coord_start

        # === DATA PROCESSING ===
        data_process_start = time.time()

        n_surf_vars = 4
        n_atmos_vars = 5
        n_levels = len(atmos_levels)

        input_surf_vars = torch.empty((n_surf_vars, 2, *self.spatial_shape), dtype=torch.float32)
        input_atmos_vars = torch.empty((n_atmos_vars, 2, n_levels, *self.spatial_shape), dtype=torch.float32)

        # Surface variables
        # Match Raw_ERA5 exactly: first select time (index 0), then crop spatial region, then apply [:-1,:-1]
        # Raw_ERA5: sfc_list[0]["t2m"].values[0,:-1,:-1]
        # This means: select time[0], then apply [:-1,:-1] to lat and lon dimensions
        # CRITICAL: Must match Raw_ERA5's approach: .values[0,:-1,:-1] after spatial cropping
        for var_idx, (_, actual_name) in enumerate(self.sfc_var_map):
            for time_idx in range(2):
                # First, get full data with time dimension: .values[0] selects time dimension
                # Then crop spatial region using numpy slicing (matching Raw_ERA5's approach)
                full_data = sfc_list[time_idx][actual_name].values[0]  # Shape: (lat_full, lon_full)
                # Crop to East Asia region using numpy slicing
                cropped = full_data[self.lat_start_idx:self.lat_end_idx,
                                   self.lon_start_idx:self.lon_end_idx]  # Shape: (lat_size, lon_size)
                # Apply [:-1, :-1] slicing to match Raw_ERA5 format exactly
                data = cropped[:-1, :-1]  # Shape: (lat_size-1, lon_size-1)
                # Convert to float32 and ensure C-contiguous
                input_surf_vars[var_idx, time_idx] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )

        # Atmospheric variables
        # Match Raw_ERA5 exactly: first select time (index 0), then crop spatial region, then apply [:,:-1,:-1]
        # Raw_ERA5: upper_list[0]["t"].values[0,:,:-1,:-1]
        # This means: select time[0], keep all levels [:], then apply [:-1,:-1] to lat and lon dimensions
        for var_idx, var_name in enumerate(self.atmos_var_list):
            for time_idx in range(2):
                # First, get full data with time dimension: .values[0] selects time dimension
                # Then crop spatial region using numpy slicing (matching Raw_ERA5's approach)
                full_data = upper_list[time_idx][var_name].values[0]  # Shape: (n_levels, lat_full, lon_full)
                # Crop to East Asia region using numpy slicing
                cropped = full_data[:, self.lat_start_idx:self.lat_end_idx,
                                   self.lon_start_idx:self.lon_end_idx]  # Shape: (n_levels, lat_size, lon_size)
                # Apply [:, :-1, :-1] slicing to match Raw_ERA5 format exactly
                data = cropped[:, :-1, :-1]  # Shape: (n_levels, lat_size-1, lon_size-1)
                # Convert to float32 and ensure C-contiguous
                input_atmos_vars[var_idx, time_idx] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )

        input = {
            "surf_vars": {k: input_surf_vars[i] for i, (k, _) in enumerate(self.sfc_var_map)},
            "atmos_vars": {k: input_atmos_vars[i] for i, k in enumerate(self.atmos_var_list)},
            "static_vars": {"z": self.static_z, "slt": self.static_slt, "lsm": self.static_lsm},
            "lat": lat, "lon": lon, "atmos_levels": atmos_levels,
            "time": time_list[1].strftime("%Y%m%d%H")
        }
        data_process_time = time.time() - data_process_start

        # === LABEL PROCESSING ===
        label_start = time.time()
        label = []
        label_surf = torch.empty((self.step, n_surf_vars, *self.spatial_shape), dtype=torch.float32)
        label_atmos = torch.empty((self.step, n_atmos_vars, n_levels, *self.spatial_shape), dtype=torch.float32)

        for step_idx in range(self.step):
            ds_idx = step_idx + 2

            for var_idx, (_, actual_name) in enumerate(self.sfc_var_map):
                # Match Raw_ERA5 exactly: sfc_list[i+2]["t2m"].values[0,:-1,:-1]
                # Step 1: Select time dimension (index 0)
                full_data = sfc_list[ds_idx][actual_name].values[0]  # Shape: (lat_full, lon_full)
                # Step 2: Crop to East Asia region using numpy slicing
                cropped = full_data[self.lat_start_idx:self.lat_end_idx,
                                   self.lon_start_idx:self.lon_end_idx]  # Shape: (lat_size, lon_size)
                # Step 3: Apply [:-1, :-1] slicing to match Raw_ERA5 format exactly
                data = cropped[:-1, :-1]  # Shape: (lat_size-1, lon_size-1)
                # Convert to float32 and ensure C-contiguous
                label_surf[step_idx, var_idx] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )

            for var_idx, var_name in enumerate(self.atmos_var_list):
                # Match Raw_ERA5 exactly: upper_list[i+2]["t"].values[0,:,:-1,:-1]
                # Step 1: Select time dimension (index 0)
                full_data = upper_list[ds_idx][var_name].values[0]  # Shape: (n_levels, lat_full, lon_full)
                # Step 2: Crop to East Asia region using numpy slicing
                cropped = full_data[:, self.lat_start_idx:self.lat_end_idx,
                                   self.lon_start_idx:self.lon_end_idx]  # Shape: (n_levels, lat_size, lon_size)
                # Step 3: Apply [:, :-1, :-1] slicing to match Raw_ERA5 format exactly
                data = cropped[:, :-1, :-1]  # Shape: (n_levels, lat_size-1, lon_size-1)
                # Convert to float32 and ensure C-contiguous
                label_atmos[step_idx, var_idx] = torch.from_numpy(
                    np.ascontiguousarray(data, dtype=np.float32)
                )

            label.append({
                "surf_vars": {k: label_surf[step_idx, i] for i, (k, _) in enumerate(self.sfc_var_map)},
                "atmos_vars": {k: label_atmos[step_idx, i] for i, k in enumerate(self.atmos_var_list)},
                "static_vars": {"z": self.static_z, "slt": self.static_slt, "lsm": self.static_lsm},
                "lat": lat, "lon": lon, "atmos_levels": atmos_levels,
                "time": time_list[ds_idx].strftime("%Y%m%d%H")
            })
        label_time = time.time() - label_start

        # === CLEANUP ===
        close_start = time.time()
        for ds in sfc_list + upper_list:
            ds.close()
        close_time = time.time() - close_start

        # === TIMING OUTPUT ===
        total_time = time.time() - total_start
        if index < 3:  # Only print for first 3 samples
            print(f"\n[Sample {index}] Timing breakdown:")
            print(f" File open:     {file_open_time:.2f}s ({file_open_time/total_time*100:.1f}%)")
            print(f" Coord extract:  {coord_time:.2f}s ({coord_time/total_time*100:.1f}%)")
            print(f" Data process:   {data_process_time:.2f}s ({data_process_time/total_time*100:.1f}%)")
            print(f" Label process:  {label_time:.2f}s ({label_time/total_time*100:.1f}%)")
            print(f" File close:     {close_time:.2f}s ({close_time/total_time*100:.1f}%)")
            print(f" Total:          {total_time:.2f}s")

        return input, label

class Global_ERA5_month(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train':['202301','202302', '202303','202304','202305', '202306', '202307',
                     '202308', '202309', '202310', '202311', '202312'],
            'val':  ['202301','202302', '202303','202304','202305', '202306', '202307',
                     '202308', '202309', '202310', '202311', '202312'],
            'test': ['202301','202304', '202307', '202310'],
        }

        # ['202101','202102', '202103','202104','202105', '202106', '202107',
        #              '202108', '202109', '202110', '202111', '202112'],
        # ['202201','202202', '202203','202204','202205', '202206', '202207',
        #              '202208', '202209', '202210', '202211', '202212'],

        months = splits[split]
        self.root = root
        self.sfc_dir = []
        for month in months:
            sfc_path = f'{root}/{month[:-2]}/{month}/*/*_sfc.nc'
            # print(sfc_path)
            self.sfc_dir += sorted(glob.glob(sfc_path))
        # print(self.sfc_dir)
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name,"%Y%m%d%H")

        self.static_ds = xr.open_dataset(f"{root}/static/static.nc")
        self.lat=self.static_ds["latitude"].values[:-1].astype(np.float32)
        self.lon=self.static_ds["longitude"].values.astype(np.float32)

        self.leadtime=leadtime
        self.step=step if (split=='test') else 1

    def __len__(self):
        return len(self.sfc_dir)-(self.step+1)*self.leadtime

    def __getitem__(self, index):
        time_list = [self.start_time + timedelta(hours=index+i*self.leadtime) for i in range(self.step+2)]
        sfc_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_sfc.nc') for i in range(self.step+2)]
        upper_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_upper.nc') for i in range(self.step+2)]
        atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))

        input = {
            "surf_vars" :{
                "2t" : torch.stack([torch.tensor(sfc_list[0]["t2m"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["t2m"].values[0,:-1,:].astype(np.float32))], dim=0),
                "10u": torch.stack([torch.tensor(sfc_list[0]["u10"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["u10"].values[0,:-1,:].astype(np.float32))], dim=0),
                "10v": torch.stack([torch.tensor(sfc_list[0]["v10"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["v10"].values[0,:-1,:].astype(np.float32))], dim=0),
                "msl": torch.stack([torch.tensor(sfc_list[0]["msl"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["msl"].values[0,:-1,:].astype(np.float32))], dim=0),
            },
            "atmos_vars" : {
                "t": torch.stack([torch.tensor(upper_list[0]["t"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["t"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "u": torch.stack([torch.tensor(upper_list[0]["u"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["u"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "v": torch.stack([torch.tensor(upper_list[0]["v"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["v"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "q": torch.stack([torch.tensor(upper_list[0]["q"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["q"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "z": torch.stack([torch.tensor(upper_list[0]["z"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["z"].values[0,:,:-1,:].astype(np.float32))], dim=0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:].astype(np.float32)).squeeze(0),
            },
            "lat" :self.lat,
            "lon" :self.lon,
            "time": time_list[1].strftime("%Y%m%d%H"),
            "atmos_levels":atmos_levels
        }

        label = [{
            "surf_vars" :{
                "2t" : torch.tensor(sfc_list[i+2]["t2m"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "10u": torch.tensor(sfc_list[i+2]["u10"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "10v": torch.tensor(sfc_list[i+2]["v10"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "msl": torch.tensor(sfc_list[i+2]["msl"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
            },
            "atmos_vars" : {
                "t": torch.tensor(upper_list[i+2]["t"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "u": torch.tensor(upper_list[i+2]["u"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "v": torch.tensor(upper_list[i+2]["v"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "q": torch.tensor(upper_list[i+2]["q"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "z": torch.tensor(upper_list[i+2]["z"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:].astype(np.float32)).squeeze(0),
            },
            "lat" :self.lat,
            "lon" :self.lon,
            "time": time_list[2].strftime("%Y%m%d%H"), # don't care
            "atmos_levels":atmos_levels
        } for i in range(self.step)]

        return input, label


class Global_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2021'],
            'val': ['2022'],
            'test': ['2024'],
        }
        years = splits[split]
        self.root = root
        self.sfc_dir = []
        for year in years:
            sfc_path = f'{root}/{year}/*/*/*_sfc.nc'
            self.sfc_dir += sorted(glob.glob(sfc_path))
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name,"%Y%m%d%H")

        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)

        self.leadtime=leadtime
        self.step=step if (split=='test') else 1

    def __len__(self):
        return len(self.sfc_dir)-(self.step+1)*self.leadtime

    def __getitem__(self, index):
        time_list = [self.start_time + timedelta(hours=index+i*self.leadtime) for i in range(self.step+2)]
        sfc_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_sfc.nc') for i in range(self.step+2)]
        upper_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_upper.nc') for i in range(self.step+2)]

        # get lat and lon
        lat = torch.tensor(upper_list[0]["latitude"].values[:-1].astype(np.float32))
        lon = torch.tensor(upper_list[0]["longitude"].values.astype(np.float32))
        atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))

        input = {
            "surf_vars" :{
                "2t" : torch.stack([torch.tensor(sfc_list[0]["t2m"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["t2m"].values[0,:-1,:].astype(np.float32))], dim=0),
                "10u": torch.stack([torch.tensor(sfc_list[0]["u10"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["u10"].values[0,:-1,:].astype(np.float32))], dim=0),
                "10v": torch.stack([torch.tensor(sfc_list[0]["v10"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["v10"].values[0,:-1,:].astype(np.float32))], dim=0),
                "msl": torch.stack([torch.tensor(sfc_list[0]["msl"].values[0,:-1,:].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["msl"].values[0,:-1,:].astype(np.float32))], dim=0),
            },
            "atmos_vars" : {
                "t": torch.stack([torch.tensor(upper_list[0]["t"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["t"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "u": torch.stack([torch.tensor(upper_list[0]["u"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["u"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "v": torch.stack([torch.tensor(upper_list[0]["v"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["v"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "q": torch.stack([torch.tensor(upper_list[0]["q"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["q"].values[0,:,:-1,:].astype(np.float32))], dim=0),
                "z": torch.stack([torch.tensor(upper_list[0]["z"].values[0,:,:-1,:].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["z"].values[0,:,:-1,:].astype(np.float32))], dim=0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:].astype(np.float32)).squeeze(0),
            },
            "lat" : lat,
            "lon" : lon,
            "time": time_list[1].strftime("%Y%m%d%H"),
            "atmos_levels":atmos_levels
        }

        label = [{
            "surf_vars" :{
                "2t" : torch.tensor(sfc_list[i+2]["t2m"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "10u": torch.tensor(sfc_list[i+2]["u10"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "10v": torch.tensor(sfc_list[i+2]["v10"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
                "msl": torch.tensor(sfc_list[i+2]["msl"].values[0,:-1,:].astype(np.float32)).unsqueeze(0),
            },
            "atmos_vars" : {
                "t": torch.tensor(upper_list[i+2]["t"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "u": torch.tensor(upper_list[i+2]["u"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "v": torch.tensor(upper_list[i+2]["v"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "q": torch.tensor(upper_list[i+2]["q"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
                "z": torch.tensor(upper_list[i+2]["z"].values[0,:,:-1,:].astype(np.float32)).unsqueeze(0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:].astype(np.float32)).squeeze(0),
            },
            "lat" : lat,
            "lon" : lon,
            "time": time_list[2].strftime("%Y%m%d%H"), # don't care
            "atmos_levels":atmos_levels
        } for i in range(self.step)]

        return input, label


class Raw_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2023'],
            'val': ['2023'],
            'test': ['2023'],
        }

        years = splits[split]
        self.root = root
        self.sfc_dir = []
        for year in years:
            sfc_path = f'{root}/{year}/*/*/*_sfc.nc'
            self.sfc_dir += sorted(glob.glob(sfc_path))
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name,"%Y%m%d%H")

        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)

        self.leadtime=leadtime
        self.step=step if (split=='test') else 1

    def __len__(self):
        return len(self.sfc_dir)-(self.step+1)*self.leadtime

    def __getitem__(self, index):
        time_list = [self.start_time + timedelta(hours=index+i*self.leadtime) for i in range(self.step+2)]
        sfc_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_sfc.nc') for i in range(self.step+2)]
        upper_list = [xr.open_dataset(f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_upper.nc') for i in range(self.step+2)]

        lat = torch.tensor(upper_list[0]["latitude"].values[:-1].astype(np.float32))
        lon = torch.tensor(upper_list[0]["longitude"].values[:-1].astype(np.float32))
        atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))

        input = {
            "surf_vars" :{
                "2t" : torch.stack([torch.tensor(sfc_list[0]["t2m"].values[0,:-1,:-1].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["t2m"].values[0,:-1,:-1].astype(np.float32))], dim=0),
                "10u": torch.stack([torch.tensor(sfc_list[0]["u10"].values[0,:-1,:-1].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["u10"].values[0,:-1,:-1].astype(np.float32))], dim=0),
                "10v": torch.stack([torch.tensor(sfc_list[0]["v10"].values[0,:-1,:-1].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["v10"].values[0,:-1,:-1].astype(np.float32))], dim=0),
                "msl": torch.stack([torch.tensor(sfc_list[0]["msl"].values[0,:-1,:-1].astype(np.float32)), \
                                    torch.tensor(sfc_list[1]["msl"].values[0,:-1,:-1].astype(np.float32))], dim=0),
            },
            "atmos_vars" : {
                "t": torch.stack([torch.tensor(upper_list[0]["t"].values[0,:,:-1,:-1].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["t"].values[0,:,:-1,:-1].astype(np.float32))], dim=0),
                "u": torch.stack([torch.tensor(upper_list[0]["u"].values[0,:,:-1,:-1].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["u"].values[0,:,:-1,:-1].astype(np.float32))], dim=0),
                "v": torch.stack([torch.tensor(upper_list[0]["v"].values[0,:,:-1,:-1].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["v"].values[0,:,:-1,:-1].astype(np.float32))], dim=0),
                "q": torch.stack([torch.tensor(upper_list[0]["q"].values[0,:,:-1,:-1].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["q"].values[0,:,:-1,:-1].astype(np.float32))], dim=0),
                "z": torch.stack([torch.tensor(upper_list[0]["z"].values[0,:,:-1,:-1].astype(np.float32)), \
                                  torch.tensor(upper_list[1]["z"].values[0,:,:-1,:-1].astype(np.float32))], dim=0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
            },
            "lat" :lat,
            "lon" :lon,
            "time": time_list[1].strftime("%Y%m%d%H"),
            "atmos_levels":atmos_levels
        }

        label = [{
            "surf_vars" :{
                "2t" : torch.tensor(sfc_list[i+2]["t2m"].values[0,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "10u": torch.tensor(sfc_list[i+2]["u10"].values[0,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "10v": torch.tensor(sfc_list[i+2]["v10"].values[0,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "msl": torch.tensor(sfc_list[i+2]["msl"].values[0,:-1,:-1].astype(np.float32)).unsqueeze(0),
            },
            "atmos_vars" : {
                "t": torch.tensor(upper_list[i+2]["t"].values[0,:,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "u": torch.tensor(upper_list[i+2]["u"].values[0,:,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "v": torch.tensor(upper_list[i+2]["v"].values[0,:,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "q": torch.tensor(upper_list[i+2]["q"].values[0,:,:-1,:-1].astype(np.float32)).unsqueeze(0),
                "z": torch.tensor(upper_list[i+2]["z"].values[0,:,:-1,:-1].astype(np.float32)).unsqueeze(0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values[:,:-1,:-1].astype(np.float32)).squeeze(0),
            },
            "lat" :lat,
            "lon" :lon,
            "time": time_list[2].strftime("%Y%m%d%H"),
            "atmos_levels":atmos_levels
        } for i in range(self.step)]
        return input, label

# class East_Asia_ERA5_old(Dataset):
#     """
#     East Asia regional dataset that loads from global data and crops to regional domain.
#     Region: Latitude 5N ~ 40N, Longitude 100E ~ 145E
#     Processing matches Raw_ERA5 format (using [:-1,:-1] slicing).
#     """
#     def __init__(self, split, root, leadtime, step):
#         splits = {
#             'train': ['2023'],
#             'val': ['2023'],
#             'test': ['2023'],
#         }

#         years = splits[split]
#         self.root = root
#         self.sfc_dir = []
#         for year in years:
#             sfc_path = f'{root}/{year}/*/*/*_sfc.nc'
#             self.sfc_dir += sorted(glob.glob(sfc_path))
#         start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
#         self.start_time = datetime.strptime(start_file_name,"%Y%m%d%H")

#         self.static_dir = glob.glob(f"{root}/static/*.nc")
#         self.static_ds = xr.open_mfdataset(self.static_dir)

#         # East Asia region: 5N ~ 40N, 100E ~ 145E
#         # ERA5 latitude is typically from 90N to -90S (descending)
#         # Longitude is typically from 0E to 360E (or -180W to 180E)
#         self.lat_min = 5.0   # 5N
#         self.lat_max = 40.0  # 40N
#         self.lon_min = 100.0 # 100E
#         self.lon_max = 145.0 # 145E

#         # Get lat/lon indices from first file (will be cached)
#         self._init_spatial_indices()

#         # Pre-crop static data to avoid repeated cropping in __getitem__
#         self._preprocess_static_data()

#         # Predefine variable names for batch loading optimization
#         self.sfc_var_names = ["t2m", "u10", "v10", "msl"]
#         self.upper_var_names = ["t", "u", "v", "q", "z"]
#         self.sfc_var_mapping = {"2t": "t2m", "10u": "u10", "10v": "v10", "msl": "msl"}

#         self.leadtime = leadtime
#         self.step = step if (split == 'test') else 1

#     def _init_spatial_indices(self):
#         """Initialize spatial indices by reading coordinates from first file."""
#         # Read first file to get coordinate structure
#         sample_file = self.sfc_dir[0]
#         sample_ds = xr.open_dataset(sample_file.replace('_sfc.nc', '_upper.nc'))

#         # Get latitude and longitude arrays
#         lat_array = sample_ds["latitude"].values
#         lon_array = sample_ds["longitude"].values

#         # Find latitude indices (5N ~ 40N)
#         # Note: ERA5 lat is typically descending (90N to -90S)
#         lat_mask = (lat_array >= self.lat_min) & (lat_array <= self.lat_max)
#         lat_indices = np.where(lat_mask)[0]

#         if len(lat_indices) == 0:
#             sample_ds.close()
#             raise ValueError(f"No latitude indices found for range [{self.lat_min}, {self.lat_max}]. "
#                            f"Available range: [{lat_array.min():.2f}, {lat_array.max():.2f}]")

#         # Ensure indices are in correct order (start < end)
#         self.lat_start_idx = int(min(lat_indices))
#         self.lat_end_idx = int(max(lat_indices)) + 1  # +1 for slice (exclusive end)

#         # Find longitude indices (100E ~ 145E)
#         # Handle both 0-360 and -180-180 formats
#         lon_mask = (lon_array >= self.lon_min) & (lon_array <= self.lon_max)
#         lon_indices = np.where(lon_mask)[0]

#         if len(lon_indices) == 0:
#             # Try alternative: if lon is in 0-360 format, values are already correct
#             # If lon is in -180-180 format, we need to check if range wraps around
#             if lon_array.min() < 0 and lon_array.max() <= 180:
#                 # -180 to 180 format: 100-145 is already correct, but might not exist
#                 # This case should have been caught above, so this is a fallback
#                 pass
#             elif lon_array.max() > 180:
#                 # 0-360 format: 100-145 should work directly
#                 # If still no match, there might be an issue with the data
#                 pass

#             sample_ds.close()
#             raise ValueError(f"No longitude indices found for range [{self.lon_min}, {self.lon_max}]. "
#                            f"Available range: [{lon_array.min():.2f}, {lon_array.max():.2f}]. "
#                            f"Format: {'0-360' if lon_array.max() > 180 else '-180-180'}")

#         # Handle longitude wrapping: ensure indices are contiguous
#         # For 0-360 format, indices should be contiguous
#         # For -180-180 format, if range crosses 180, indices might wrap
#         if len(lon_indices) > 1 and lon_indices[-1] - lon_indices[0] != len(lon_indices) - 1:
#             # Non-contiguous indices - might indicate wrapping issue
#             # For now, take the first contiguous block
#             lon_indices = np.array(sorted(lon_indices))
#             # Find the largest contiguous block
#             diff = np.diff(lon_indices)
#             breaks = np.where(diff > 1)[0]
#             if len(breaks) > 0:
#                 # Take the first contiguous block
#                 lon_indices = lon_indices[:breaks[0]+1]

#         self.lon_start_idx = int(min(lon_indices))
#         self.lon_end_idx = int(max(lon_indices)) + 1  # +1 for slice (exclusive end)

#         sample_ds.close()

#     def _preprocess_static_data(self):
#         """Pre-crop static data to avoid repeated processing in __getitem__."""
#         # Crop static variables once during initialization
#         static_z_full = self.static_ds["z"].values
#         static_z_cropped = static_z_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
#         self.static_z = torch.tensor(static_z_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

#         static_slt_full = self.static_ds["slt"].values
#         static_slt_cropped = static_slt_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
#         self.static_slt = torch.tensor(static_slt_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

#         static_lsm_full = self.static_ds["lsm"].values
#         static_lsm_cropped = static_lsm_full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
#         self.static_lsm = torch.tensor(static_lsm_cropped[:, :-1, :-1].astype(np.float32)).squeeze(0)

#     def __len__(self):
#         return len(self.sfc_dir) - (self.step + 1) * self.leadtime

#     def __getitem__(self, index):
#         total_start = time.time()

#         time_list = [self.start_time + timedelta(hours=index+i*self.leadtime) for i in range(self.step+2)]

#         # Open datasets - use engine='netcdf4' for better performance
#         # Load only what we need immediately to reduce memory
#         file_open_start = time.time()
#         sfc_list = []
#         upper_list = []
#         for i in range(self.step+2):
#             sfc_path = f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_sfc.nc'
#             upper_path = f'{self.root}/{time_list[i].strftime("%Y")}/{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/{time_list[i].strftime("%Y%m%d%H")}_upper.nc'

#             # Open with minimal overhead
#             try:
#                 sfc_ds = xr.open_dataset(sfc_path, engine='netcdf4', decode_times=False)
#                 upper_ds = xr.open_dataset(upper_path, engine='netcdf4', decode_times=False)
#             except:
#                 # Fallback if netcdf4 engine not available
#                 sfc_ds = xr.open_dataset(sfc_path, decode_times=False)
#                 upper_ds = xr.open_dataset(upper_path, decode_times=False)

#             sfc_list.append(sfc_ds)
#             upper_list.append(upper_ds)
#         file_open_time = time.time() - file_open_start

#         # Get lat/lon - crop immediately
#         coord_start = time.time()
#         full_lat = upper_list[0]["latitude"].values
#         full_lon = upper_list[0]["longitude"].values
#         lat_cropped = full_lat[self.lat_start_idx:self.lat_end_idx]
#         lon_cropped = full_lon[self.lon_start_idx:self.lon_end_idx]
#         lat = torch.tensor(lat_cropped[:-1].astype(np.float32))
#         lon = torch.tensor(lon_cropped[:-1].astype(np.float32))
#         atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))
#         del full_lat, full_lon, lat_cropped, lon_cropped
#         coord_time = time.time() - coord_start

#         def extract_and_crop_surf(ds, var_name, time_idx=0):
#             """Extract and crop surface variable, return float32 contiguous array"""
#             # Using .values[] - faster for small regions (direct numpy slicing)
#             full_data = ds[var_name].values[time_idx]
#             cropped = full_data[self.lat_start_idx:self.lat_end_idx,
#                                self.lon_start_idx:self.lon_end_idx]
#             # Apply Raw_ERA5 style: [:-1,:-1]
#             result = cropped[:-1, :-1]
#             # Convert to float32 and ensure C-contiguous for torch.from_numpy()
#             result = np.ascontiguousarray(result, dtype=np.float32)
#             del full_data, cropped
#             return result

#         def extract_and_crop_atmos(ds, var_name, time_idx=0):
#             """Extract and crop atmospheric variable, return float32 contiguous array"""
#             # Using .values[] - faster for small regions
#             full_data = ds[var_name].values[time_idx]
#             cropped = full_data[:, self.lat_start_idx:self.lat_end_idx,
#                                self.lon_start_idx:self.lon_end_idx]
#             # Apply Raw_ERA5 style: [:,:-1,:-1]
#             result = cropped[:, :-1, :-1]
#             # Convert to float32 and ensure C-contiguous for torch.from_numpy()
#             result = np.ascontiguousarray(result, dtype=np.float32)
#             del full_data, cropped
#             return result

#         # Process input data - extract and crop efficiently
#         data_process_start = time.time()

#         # Batch load variables to reduce I/O overhead
#         # Load all surface variables at once for each time step
#         sfc_0_loaded = sfc_list[0][self.sfc_var_names].load()
#         sfc_1_loaded = sfc_list[1][self.sfc_var_names].load()
#         upper_0_loaded = upper_list[0][self.upper_var_names].load()
#         upper_1_loaded = upper_list[1][self.upper_var_names].load()

#         input_surf_vars = {}
#         for var_name in ["2t", "10u", "10v", "msl"]:
#             var_key = self.sfc_var_mapping[var_name]
#             data_t0 = extract_and_crop_surf(sfc_0_loaded, var_key, 0)
#             data_t1 = extract_and_crop_surf(sfc_1_loaded, var_key, 0)
#             # Use torch.from_numpy() - data is already float32 and C-contiguous from extract_and_crop
#             input_surf_vars[var_name] = torch.stack([
#                 torch.from_numpy(data_t0),
#                 torch.from_numpy(data_t1)
#             ], dim=0)
#             del data_t0, data_t1

#         input_atmos_vars = {}
#         for var_name in ["t", "u", "v", "q", "z"]:
#             data_t0 = extract_and_crop_atmos(upper_0_loaded, var_name, 0)
#             data_t1 = extract_and_crop_atmos(upper_1_loaded, var_name, 0)
#             # Use torch.from_numpy() - data is already float32 and C-contiguous from extract_and_crop
#             input_atmos_vars[var_name] = torch.stack([
#                 torch.from_numpy(data_t0),
#                 torch.from_numpy(data_t1)
#             ], dim=0)
#             del data_t0, data_t1

#         # Clean up loaded datasets
#         del sfc_0_loaded, sfc_1_loaded, upper_0_loaded, upper_1_loaded
#         data_process_time = time.time() - data_process_start

#         # Use pre-processed static vars (already cropped in __init__)
#         input = {
#             "surf_vars": input_surf_vars,
#             "atmos_vars": input_atmos_vars,
#             "static_vars": {
#                 "z": self.static_z,
#                 "slt": self.static_slt,
#                 "lsm": self.static_lsm,
#             },
#             "lat": lat,
#             "lon": lon,
#             "time": time_list[1].strftime("%Y%m%d%H"),
#             "atmos_levels": atmos_levels
#         }

#         # Process label data
#         label_start = time.time()
#         label = []
#         for i in range(self.step):
#             # Batch load variables for label time steps
#             sfc_label_loaded = sfc_list[i+2][self.sfc_var_names].load()
#             upper_label_loaded = upper_list[i+2][self.upper_var_names].load()

#             label_surf_vars = {}
#             for var_name in ["2t", "10u", "10v", "msl"]:
#                 var_key = self.sfc_var_mapping[var_name]
#                 data = extract_and_crop_surf(sfc_label_loaded, var_key, 0)
#                 # Use torch.from_numpy() - data is already float32 and C-contiguous
#                 label_surf_vars[var_name] = torch.from_numpy(data).unsqueeze(0)
#                 del data

#             label_atmos_vars = {}
#             for var_name in ["t", "u", "v", "q", "z"]:
#                 data = extract_and_crop_atmos(upper_label_loaded, var_name, 0)
#                 # Use torch.from_numpy() - data is already float32 and C-contiguous
#                 label_atmos_vars[var_name] = torch.from_numpy(data).unsqueeze(0)
#                 del data

#             # Clean up loaded datasets
#             del sfc_label_loaded, upper_label_loaded

#             label.append({
#                 "surf_vars": label_surf_vars,
#                 "atmos_vars": label_atmos_vars,
#                 "static_vars": {
#                     "z": self.static_z.clone(),
#                     "slt": self.static_slt.clone(),
#                     "lsm": self.static_lsm.clone(),
#                 },
#                 "lat": lat,
#                 "lon": lon,
#                 "time": time_list[i+2].strftime("%Y%m%d%H"),
#                 "atmos_levels": atmos_levels
#             })
#         label_time = time.time() - label_start

#         # Close datasets
#         close_start = time.time()
#         for ds in sfc_list + upper_list:
#             ds.close()
#         del sfc_list, upper_list
#         close_time = time.time() - close_start

#         # Print timing information (only for first few samples to avoid spam)
#         total_time = time.time() - total_start
#         if index < 3:  # Only print for first 3 samples
#             print(f"\n[Sample {index}] Timing breakdown:")
#             print(f" File open:     {file_open_time:.2f}s ({file_open_time/total_time*100:.1f}%)")
#             print(f" Coord extract:  {coord_time:.2f}s ({coord_time/total_time*100:.1f}%)")
#             print(f" Data process:  {data_process_time:.2f}s ({data_process_time/total_time*100:.1f}%)")
#             print(f" Label process: {label_time:.2f}s ({label_time/total_time*100:.1f}%)")
#             print(f" File close:    {close_time:.2f}s ({close_time/total_time*100:.1f}%)")
#             print(f" Total:         {total_time:.2f}s")

#         return input, label