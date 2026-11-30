import glob
import numpy as np
import torch
import xarray as xr #
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import ipdb


"""
   Regional Data 
"""
class Raw_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step, dev=False):
        splits = {
            'train': ['2021'],
            'val': ['2022'],
            'test': ['2022'],
        }

        years = splits[split]
        self.root = root
        self.sfc_dir = []
        for year in years:
            sfc_path = f'{root}/{year}/*/*/*_sfc.nc'
            self.sfc_dir += sorted(glob.glob(sfc_path))

        if dev : 
            self.sfc_dir = self.sfc_dir[:int(len(self.sfc_dir) * 0.002)]
            # print(len(self.sfc_dir))
        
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



"""
    Global Data for Dictionary
"""
class Global_ERA5_month(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train':['202101', '202104', '202107','202110'],
            'val':  ['202201', '202204', '202207','202210'],
            'test': ['202201'],
        }

        # ['202101','202102', '202103','202104','202105', '202106', '202107',
        #             '202108', '202109', '202110', '202111', '202112'],
        # ['202201','202202', '202203','202204','202205', '202206', '202207',
        #             '202208', '202209', '202210', '202211', '202212']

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
        sfc_list = []
        upper_list = []

        try:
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

        finally:
            for ds in sfc_list:
                if hasattr(ds, 'close'):
                    ds.close()
            for ds in upper_list:
                if hasattr(ds, 'close'):
                    ds.close()


class Global_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2021'],
            'val': ['2022'],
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

        # get lat and lon
        lat = torch.tensor(upper_list[0]["latitude"].values[:-1].astype(np.float32))
        lon = torch.tensor(upper_list[0]["longitude"].values.astype(np.float32))  # 保留所有經度點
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