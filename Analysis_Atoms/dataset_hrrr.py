import glob
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta


def crop_helper(arr, patch_size, crop_mode, crop_size=None, zone=None):
    
    """
        crop_byzone_bymode_bypatchsize
        Crop array to multiple-of-4 and optionally to fixed (H,W).
        Determin slice first, cut later

        1D data : return lat_slice, lon_slice
        2D, 3D, 4D data : return arr
    """

    if zone is not None :
        if zone == "central" : 
            lat_slice = slice(265, 533) # 268
            lon_slice = slice(450, 902) # 452
        elif zone == "west" :
            lat_slice = slice(0, 268)
            lon_slice = slice(0, 452)
        elif zone == "east" :
            lat_slice = slice(265, 533)
            lon_slice = slice(1346, 1796) # 900 1349 1799
        else : 
            raise f"zone error !!!"


    elif crop_mode is not None:

        # now only for patch size == 4

        if crop_mode == "1/4" : 

            # if patch_size == you can extend here for different patch size

            lat_slice = slice(0, 528)
            lon_slice = slice(0, 900)
            
        elif crop_mode == "1/9" : 

            lat_slice = slice(353, 709)
            lon_slice = slice(600, 1200)

        elif crop_mode == "1/16" : # Central Area

            lat_slice = slice(265, 533)
            lon_slice = slice(450, 902)


    else : # cut to patch size

        if arr.ndim == 2:
            h, w = arr.shape
        elif arr.ndim == 3:
            c, h, w = arr.shape        
        elif arr.ndim == 4:
            b, c, h, w = arr.shape

        new_h, new_w = (h // patch_size) * patch_size, (w // patch_size) * patch_size
        lat_slice = slice(0, new_h)
        lon_slice = slice(0, new_w)

    if arr.ndim == 1:
        return lat_slice, lon_slice
    elif arr.ndim == 2:
        h, w = arr.shape # 1059, 1799 265, 450
        arr = arr[lat_slice, lon_slice]
    elif arr.ndim == 3:
        c, h, w = arr.shape
        arr = arr[:, lat_slice, lon_slice]
    elif arr.ndim == 4:
        b, c, h, w = arr.shape
        arr = arr[:, :, lat_slice, lon_slice]


    return arr


def flip_south_to_north(arr):
    """Flip SOUTH→NORTH (HRRR) to NORTH→SOUTH for Aurora."""
    if arr.ndim == 2:
        return np.flipud(arr).copy()  # <<< FIX HERE
    elif arr.ndim == 3:
        return np.flip(arr, axis=1).copy()  # <<< FIX HERE
    return arr.copy()


def regrid_nc_var(xr_field, weight_array, idx_array, patch_size, crop_mode, crop_size=None):
    
    """
        Load xarray var → flip SOUTH to NORTH → crop -> regrid → torch tensor
    """
    
    arr = xr_field.values[0]
     
    arr = flip_south_to_north(arr)

    
    _, k = weight_array.shape

    if arr.ndim == 2 : 

        H, W = arr.shape
        arr = arr.flatten()

        neighbor_values = arr[idx_array] # HW * K
        neighbor_values = neighbor_values.reshape(H, W, k)
        neighbor_values = neighbor_values.transpose(2, 0, 1)
        neighbor_values = crop_helper(
            neighbor_values, patch_size, crop_mode, crop_size
        )
        neighbor_values = neighbor_values.transpose(1, 2, 0)
        new_H, new_W, k = neighbor_values.shape
        neighbor_values = neighbor_values.reshape(-1, k)
        
        interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(new_H, new_W).astype(np.float32)

    
    elif arr.ndim == 3 : 

        C, H, W = arr.shape

        interpolated_grid = []

        for c_idx in range(C) : 

            arr_c = arr[c_idx].flatten()
            neighbor_values = arr_c[idx_array]
            neighbor_values = neighbor_values.reshape(H, W, k)
            neighbor_values = neighbor_values.transpose(2, 0, 1)
            neighbor_values = crop_helper(
                neighbor_values, patch_size, crop_mode, crop_size
            )
            neighbor_values = neighbor_values.transpose(1, 2, 0)
            new_H, new_W, k = neighbor_values.shape
            neighbor_values = neighbor_values.reshape(-1, k)
            this_interpolated_grid = (neighbor_values * weight_array).sum(axis=1).reshape(new_H, new_W).astype(np.float32)
            interpolated_grid.append(this_interpolated_grid)

        interpolated_grid = np.stack(interpolated_grid, axis=0)

    else : 
        raise "arr.shape error"

    return torch.tensor(interpolated_grid)



class HRRR(Dataset): # 1/4, 1/9, 1/16
    def __init__(self, split, root, leadtime, step, dataset_years, zone=None, dev=False, use_month=False, patch_size=4, whether_revert=True, crop_mode="1/4", whether_regrid=True, divergence_mode="none"):

        self.whether_revert = whether_revert
        self.whether_regrid = whether_regrid
        self.crop_mode = crop_mode
        self.crop_size = (528, 896) # useless
        self.patch_size = patch_size
        self.root = root
        self.leadtime = leadtime
        self.step = step if split == 'test' else 1
        self.divergence_mode = divergence_mode
        self.zone = zone
            
        """
            Collect all *_sfc.nc files
        """
        
        years = dataset_years
        
        self.sfc_dir = []

        if use_month:
            for yyyymm in years:
                yyyymm = datetime.strptime(yyyymm, "%Y%m")
                self.sfc_dir += sorted(glob.glob(f"{root}/{yyyymm:%Y}/{yyyymm:%Y%m}/*/*_sfc.nc"))
        else : 
            for y in years:
                self.sfc_dir += sorted(glob.glob(f"{root}/{y}/*/*/*_sfc.nc"))

        if dev : 
            self.sfc_dir = self.sfc_dir[:20]

        # Determine dataset start time from filename
        first_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(first_name, "%Y%m%d%H")        

        print(f"zone = {zone}")
        print(f"In dataset Hrrr, # {split} hour = {len(self.sfc_dir)}")
        print(f"Use years : {years}")


        """
            prepare weight array and idx array for on the fly regrid
        """

        if self.whether_regrid == True : # original_data (on the fly regrid)

            weight_array = np.load("./regrid_code/hrrr_regrid_weight_array.npyy")  # shape: (1059,)

            H, W, k = weight_array.shape
            weight_array = weight_array.transpose(2, 0, 1)
            weight_array = crop_helper(
                weight_array, self.patch_size, self.crop_mode, self.crop_size
            )
            k, new_H, new_W = weight_array.shape
            weight_array = weight_array.transpose(1, 2, 0)
            self.weight_array = weight_array.reshape(-1, k)


            self.idx_array = np.load("./regrid_code/hrrr_regrid_nearst_location.npyy") # shape: (1799,)

            new_lat = np.load("./regrid_code/hrrr_regrid_latitude.npyy") # H
            new_lon = np.load("./regrid_code/hrrr_regrid_longitude.npyy") # W

            new_lat_slice, new_lon_slice = crop_helper(new_lat, self.patch_size, self.crop_mode, self.crop_size)
            self.new_lat, self.new_lon = new_lat[new_lat_slice], new_lon[new_lon_slice]

        """
            Read Static vars (regrided data)
        """
        static_ds = xr.open_mfdataset(f"{root}/static_regrid_hrrr/*.nc")        

        self.static_vars = {}
        for varname in ["z", "slt", "lsm"]:
            arr = static_ds[varname].values[0]

            arr = crop_helper(arr, self.patch_size, self.crop_mode, self.crop_size, self.zone).astype(np.float32)

            if self.zone == "east" :
                last_val = arr[..., -3:-2]
                pad = np.repeat(last_val, 2, axis=-1)
                arr = np.concatenate([arr, pad], axis=-1)

            self.static_vars[varname] = torch.tensor(arr)

    
    # the first (self.step + 1) * self.leadtime don't have t-1 and t, so they are not data
    def __len__(self):
        return len(self.sfc_dir) - (self.step + 1) * self.leadtime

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

        atmos_levels = torch.tensor(upper_list[0]["pressure_level"].values.astype(np.int32))

        # need to be here because input and output was seperated by for loop
        def load_field(xr_field):       
            arr = xr_field.values[0]
            if self.zone == "east" : 
                last_val = arr[..., -3:-2]
                pad = np.repeat(last_val, 2, axis=-1)
                arr = np.concatenate([arr, pad], axis=-1)
            return torch.tensor(arr)

        # process input by on the fly regrid and dieractly load data

        if self.whether_regrid == True :
            
            lat = torch.tensor(self.new_lat)
            lon = torch.tensor(self.new_lon)
        
            input_surf = {
                "2t":  torch.stack([regrid_nc_var(sfc_list[0]["t2m"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(sfc_list[1]["t2m"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "10u": torch.stack([regrid_nc_var(sfc_list[0]["u10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(sfc_list[1]["u10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "10v": torch.stack([regrid_nc_var(sfc_list[0]["v10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(sfc_list[1]["v10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "msl": torch.stack([regrid_nc_var(sfc_list[0]["msl"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(sfc_list[1]["msl"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
            }

            input_atmos = {
                "t": torch.stack([regrid_nc_var(upper_list[0]["t"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["t"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "u": torch.stack([regrid_nc_var(upper_list[0]["u"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["u"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "v": torch.stack([regrid_nc_var(upper_list[0]["v"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["v"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "q": torch.stack([regrid_nc_var(upper_list[0]["q"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["q"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
                "z": torch.stack([regrid_nc_var(upper_list[0]["z"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["z"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0),
            }

            if self.divergence_mode == "vertical":
                input_atmos["w"] = torch.stack([regrid_nc_var(upper_list[0]["w"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size), regrid_nc_var(upper_list[1]["w"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size)], dim=0)

        else : 

            

            # IMPORTANT : need to be check whether the numeric is right
            lat_np = upper_list[0]["latitude"].values.astype(np.float32)
            lon_np = upper_list[0]["longitude"].values.astype(np.float32)

            if self.zone == "east" :
                delta = lon_np[-1] - lon_np[-2]
                extra = np.array([lon_np[-1] + delta, lon_np[-1] + 2*delta])
                lon_np = np.concatenate([lon_np, extra])

            lat = torch.tensor(lat_np)
            lon = torch.tensor(lon_np)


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



        # ===================== INPUT =====================
        input = {
            "surf_vars": input_surf,
            "atmos_vars": input_atmos,
            "static_vars": self.static_vars,
            "lat": lat,
            "lon": lon,
            "time": time_list[1].strftime("%Y%m%d%H"),
            "atmos_levels": atmos_levels,
        }

        # process labels

        labels = []

        for i in range(self.step):
            tstep = {}

            if self.whether_regrid == True : 

                tstep["surf_vars"] = {
                    "2t":  regrid_nc_var(sfc_list[i+2]["t2m"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "10u": regrid_nc_var(sfc_list[i+2]["u10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "10v": regrid_nc_var(sfc_list[i+2]["v10"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "msl": regrid_nc_var(sfc_list[i+2]["msl"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                }

                tstep["atmos_vars"] = {
                    "t": regrid_nc_var(upper_list[i+2]["t"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "u": regrid_nc_var(upper_list[i+2]["u"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "v": regrid_nc_var(upper_list[i+2]["v"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "q": regrid_nc_var(upper_list[i+2]["q"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                    "z": regrid_nc_var(upper_list[i+2]["z"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0),
                }

                if self.divergence_mode == "vertical" or self.divergence_mode == "horizontal" :
                    tstep["atmos_vars"]["w"] = regrid_nc_var(upper_list[i+2]["w"], self.weight_array, self.idx_array, self.patch_size, self.crop_mode, self.crop_size).unsqueeze(0)

            else : 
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

                if self.divergence_mode == "vertical" or self.divergence_mode == "horizontal" :
                    tstep["atmos_vars"]["w"] = load_field(upper_list[i+2]["w"]).unsqueeze(0)



            tstep["static_vars"] = self.static_vars
            tstep["lat"] = lat
            tstep["lon"] = lon
            tstep["time"] = time_list[2].strftime("%Y%m%d%H")
            tstep["atmos_levels"] = atmos_levels

            labels.append(tstep)

        return input, labels


if __name__ == "__main__":
    data_root = "/scratch3/allenchou78/test_hrrr_regrid_nc"
    train_dataset = HRRR(split='train', root=data_root, leadtime=6, step=1, dev=False, use_month=True, patch_size=4, whether_revert=False, crop_mode="1/16", whether_regrid=False)
    print(type(train_dataset[0]))
