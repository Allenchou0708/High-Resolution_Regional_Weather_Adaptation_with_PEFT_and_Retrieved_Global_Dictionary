import glob
import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from datetime import datetime, timedelta
import ipdb

class Raw_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2013','2014','2015','2016','2017','2018','2019','2020','2021','2022'],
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

class Global_ERA5_month(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train':['202201'],
            'val':  ['202301'],
            'test': ['202301'],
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
            'train': ['2019','2020','2021','2022','2023'],
            'val': ['2024'],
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


class Global_ERA5_1year(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train': ['2023'],
            'val': ['2024'],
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


class Global_ERA5_plot(Global_ERA5):
    """Single-year ERA5 for ``--date YYYYMMDDHH`` inference (same indexing as plot scripts)."""

    def __init__(self, root, leadtime, step, year):
        self.root = root
        year = str(year)
        self.sfc_dir = sorted(glob.glob(f"{root}/{year}/*/*/*_sfc.nc"))
        if not self.sfc_dir:
            raise FileNotFoundError(f"No ERA5 sfc files under {root}/{year}")
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name, "%Y%m%d%H")
        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)
        self.leadtime = leadtime
        self.step = step


# ---------------------------------------------------------------------------
# Regional crop from global ERA5 (taiwan / us east|central|west boxes)
# Same spatial-crop loader as Stage3_pq / repo_1225.
# ---------------------------------------------------------------------------

# Named boxes from plot/plot.sh (lon in 0–360 ERA5 convention)
REGION_BOUNDS = {
    "taiwan":  {"lat_min": 19.00, "lat_max": 28.00, "lon_min": 116.00, "lon_max": 126.00},
    "west":    {"lat_min": 43.60, "lat_max": 50.01, "lon_min": 236.50, "lon_max": 249.55},
    "central": {"lat_min": 37.23, "lat_max": 43.65, "lon_min": 249.52, "lon_max": 262.57},
    "east":    {"lat_min": 37.23, "lat_max": 43.65, "lon_min": 275.53, "lon_max": 288.52},
}


def resolve_region_bounds(region: str | None = None,
                          lat_min=None, lat_max=None, lon_min=None, lon_max=None):
    """Resolve lat/lon crop from a named region and/or explicit bounds."""
    if region is not None:
        key = str(region).lower().strip()
        if key not in REGION_BOUNDS:
            valid = ", ".join(sorted(REGION_BOUNDS))
            raise ValueError(f"Unknown region={region!r}. Choose from: {valid}")
        bounds = dict(REGION_BOUNDS[key])
        # Explicit flags override the named box when provided
        if lat_min is not None:
            bounds["lat_min"] = lat_min
        if lat_max is not None:
            bounds["lat_max"] = lat_max
        if lon_min is not None:
            bounds["lon_min"] = lon_min
        if lon_max is not None:
            bounds["lon_max"] = lon_max
        return bounds
    vals = (lat_min, lat_max, lon_min, lon_max)
    if all(v is not None for v in vals):
        return {"lat_min": lat_min, "lat_max": lat_max, "lon_min": lon_min, "lon_max": lon_max}
    if any(v is not None for v in vals):
        raise ValueError(
            "Spatial crop requires all of lat_min/lat_max/lon_min/lon_max "
            f"(got lat_min={lat_min}, lat_max={lat_max}, lon_min={lon_min}, lon_max={lon_max})"
        )
    return None


class ERA5_Global_Crop(Dataset):
    """Load global ERA5 NetCDFs and crop to a lat/lon box (regional SoftVQ)."""

    def __init__(self, split, root, leadtime, step,
                 lat_min=None, lat_max=None, lon_min=None, lon_max=None,
                 use_month=False, month_splits=None, year_splits=None):
        self.lat_min = float(lat_min) if lat_min is not None else 5.0
        self.lat_max = float(lat_max) if lat_max is not None else 40.0
        self.lon_min = float(lon_min) if lon_min is not None else 100.0
        self.lon_max = float(lon_max) if lon_max is not None else 145.0
        self.use_month = use_month

        if use_month:
            if month_splits is None:
                month_splits = {
                    "train": ["202201"],
                    "val": ["202301"],
                    "test": ["202301"],
                }
            time_periods = month_splits[split]
            self.root = root
            self.sfc_dir = []
            for month in time_periods:
                sfc_path = f"{root}/{month[:-2]}/{month}/*/*_sfc.nc"
                self.sfc_dir += sorted(glob.glob(sfc_path))
        else:
            if year_splits is None:
                year_splits = {
                    "train": ["2023"],
                    "val": ["2024"],
                    "test": ["2024"],
                }
            years = year_splits[split]
            self.root = root
            self.sfc_dir = []
            for year in years:
                sfc_path = f"{root}/{year}/*/*/*_sfc.nc"
                self.sfc_dir += sorted(glob.glob(sfc_path))

        if len(self.sfc_dir) == 0:
            raise ValueError(f"No files found for split '{split}' with use_month={use_month}")

        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name, "%Y%m%d%H")

        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)

        self._init_spatial_indices()
        self._preprocess_static_data()

        self.leadtime = leadtime
        self.step = step if (split == "test") else 1
        self.n_lat = self.lat_end_idx - self.lat_start_idx - 1  # after [:-1]
        self.n_lon = self.lon_end_idx - self.lon_start_idx - 1
        self.spatial_shape = (self.n_lat, self.n_lon)
        self.sfc_var_map = [("2t", "t2m"), ("10u", "u10"), ("10v", "v10"), ("msl", "msl")]
        self.atmos_var_list = ["t", "u", "v", "q", "z"]

    def _init_spatial_indices(self):
        sample_file = self.sfc_dir[0]
        sample_ds = xr.open_dataset(sample_file.replace("_sfc.nc", "_upper.nc"))
        lat_array = sample_ds["latitude"].values
        lon_array = sample_ds["longitude"].values

        lat_indices = np.where((lat_array >= self.lat_min) & (lat_array <= self.lat_max))[0]
        if len(lat_indices) == 0:
            sample_ds.close()
            raise ValueError(
                f"No latitude indices for [{self.lat_min}, {self.lat_max}]. "
                f"Available: [{lat_array.min():.2f}, {lat_array.max():.2f}]"
            )
        self.lat_start_idx = int(min(lat_indices))
        self.lat_end_idx = int(max(lat_indices)) + 1

        lon_indices = np.where((lon_array >= self.lon_min) & (lon_array <= self.lon_max))[0]
        if len(lon_indices) == 0:
            sample_ds.close()
            raise ValueError(
                f"No longitude indices for [{self.lon_min}, {self.lon_max}]. "
                f"Available: [{lon_array.min():.2f}, {lon_array.max():.2f}]"
            )
        if len(lon_indices) > 1 and lon_indices[-1] - lon_indices[0] != len(lon_indices) - 1:
            lon_indices = np.array(sorted(lon_indices))
            breaks = np.where(np.diff(lon_indices) > 1)[0]
            if len(breaks) > 0:
                lon_indices = lon_indices[: breaks[0] + 1]

        self.lon_start_idx = int(min(lon_indices))
        self.lon_end_idx = int(max(lon_indices)) + 1
        sample_ds.close()

    def _preprocess_static_data(self):
        static_z = self.static_ds["z"].values[
            :, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx
        ]
        self.static_z = torch.tensor(static_z[:, :-1, :-1].astype(np.float32)).squeeze(0)
        static_slt = self.static_ds["slt"].values[
            :, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx
        ]
        self.static_slt = torch.tensor(static_slt[:, :-1, :-1].astype(np.float32)).squeeze(0)
        static_lsm = self.static_ds["lsm"].values[
            :, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx
        ]
        self.static_lsm = torch.tensor(static_lsm[:, :-1, :-1].astype(np.float32)).squeeze(0)

    def __len__(self):
        return len(self.sfc_dir) - (self.step + 1) * self.leadtime

    def __getitem__(self, index):
        time_list = [
            self.start_time + timedelta(hours=index + i * self.leadtime)
            for i in range(self.step + 2)
        ]
        sfc_list, upper_list = [], []
        for i in range(self.step + 2):
            sfc_path = (
                f'{self.root}/{time_list[i].strftime("%Y")}/'
                f'{time_list[i].strftime("%Y%m")}/{time_list[i].strftime("%Y%m%d")}/'
                f'{time_list[i].strftime("%Y%m%d%H")}_sfc.nc'
            )
            upper_path = sfc_path.replace("_sfc.nc", "_upper.nc")
            try:
                sfc_list.append(xr.open_dataset(sfc_path, engine="netcdf4", decode_times=False))
                upper_list.append(xr.open_dataset(upper_path, engine="netcdf4", decode_times=False))
            except Exception:
                sfc_list.append(xr.open_dataset(sfc_path, decode_times=False))
                upper_list.append(xr.open_dataset(upper_path, decode_times=False))

        lat = torch.from_numpy(
            upper_list[0]["latitude"].values[self.lat_start_idx:self.lat_end_idx][:-1].astype(np.float32)
        )
        lon = torch.from_numpy(
            upper_list[0]["longitude"].values[self.lon_start_idx:self.lon_end_idx][:-1].astype(np.float32)
        )
        atmos_levels = torch.from_numpy(upper_list[0]["pressure_level"].values.astype(np.int32))
        n_surf_vars, n_atmos_vars, n_levels = 4, 5, len(atmos_levels)

        input_surf = torch.empty((n_surf_vars, 2, *self.spatial_shape), dtype=torch.float32)
        input_atmos = torch.empty((n_atmos_vars, 2, n_levels, *self.spatial_shape), dtype=torch.float32)

        for var_idx, (_, actual_name) in enumerate(self.sfc_var_map):
            for time_idx in range(2):
                full = sfc_list[time_idx][actual_name].values[0]
                cropped = full[self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
                input_surf[var_idx, time_idx] = torch.from_numpy(
                    np.ascontiguousarray(cropped[:-1, :-1], dtype=np.float32)
                )

        for var_idx, var_name in enumerate(self.atmos_var_list):
            for time_idx in range(2):
                full = upper_list[time_idx][var_name].values[0]
                cropped = full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
                input_atmos[var_idx, time_idx] = torch.from_numpy(
                    np.ascontiguousarray(cropped[:, :-1, :-1], dtype=np.float32)
                )

        input_batch = {
            "surf_vars": {k: input_surf[i] for i, (k, _) in enumerate(self.sfc_var_map)},
            "atmos_vars": {k: input_atmos[i] for i, k in enumerate(self.atmos_var_list)},
            "static_vars": {"z": self.static_z, "slt": self.static_slt, "lsm": self.static_lsm},
            "lat": lat,
            "lon": lon,
            "atmos_levels": atmos_levels,
            "time": time_list[1].strftime("%Y%m%d%H"),
        }

        label = []
        label_surf = torch.empty((self.step, n_surf_vars, *self.spatial_shape), dtype=torch.float32)
        label_atmos = torch.empty(
            (self.step, n_atmos_vars, n_levels, *self.spatial_shape), dtype=torch.float32
        )
        for step_idx in range(self.step):
            ds_idx = step_idx + 2
            for var_idx, (_, actual_name) in enumerate(self.sfc_var_map):
                full = sfc_list[ds_idx][actual_name].values[0]
                cropped = full[self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
                label_surf[step_idx, var_idx] = torch.from_numpy(
                    np.ascontiguousarray(cropped[:-1, :-1], dtype=np.float32)
                )
            for var_idx, var_name in enumerate(self.atmos_var_list):
                full = upper_list[ds_idx][var_name].values[0]
                cropped = full[:, self.lat_start_idx:self.lat_end_idx, self.lon_start_idx:self.lon_end_idx]
                label_atmos[step_idx, var_idx] = torch.from_numpy(
                    np.ascontiguousarray(cropped[:, :-1, :-1], dtype=np.float32)
                )
            label.append({
                "surf_vars": {
                    k: label_surf[step_idx, i].unsqueeze(0)
                    for i, (k, _) in enumerate(self.sfc_var_map)
                },
                "atmos_vars": {
                    k: label_atmos[step_idx, i].unsqueeze(0)
                    for i, k in enumerate(self.atmos_var_list)
                },
                "static_vars": {"z": self.static_z, "slt": self.static_slt, "lsm": self.static_lsm},
                "lat": lat,
                "lon": lon,
                "atmos_levels": atmos_levels,
                "time": time_list[ds_idx].strftime("%Y%m%d%H"),
            })

        for ds in sfc_list + upper_list:
            ds.close()
        return input_batch, label
