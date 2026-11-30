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
            'train_Full': ['2013', '2014', '2015', '2016', '2017', '2018'],
            'train_New': ['2013','2014','2015','2016','2017','2018','2019','2020','2021','2022'],
            'val': ['2023'],
            'test': ['2023'],
            'plot': ['2023'],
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
            'train': ['202101'],
            'val': ['202201'],
            'test': ['202301','202302','202303','202304','202305','202306','202307','202308','202309','202310','202311','202312'],
        }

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
            'test': ['202101','202102', '202103','202104','202105', '202106'], #'202102', '202103','202104','202105', '202106'
        }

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

class Regrid_ERA5(Dataset):
    def __init__(self, split, root, leadtime, step):
        splits = {
            'train_Full': ['2013', '2014', '2015', '2016', '2017', '2018'],
            'train_Sub': ['2013'],
            'val': ['2021'],
            'test': ['2022'],
        }

        years = splits[split]
        self.root = root
        self.sfc_dir = []
        for year in years:
            sfc_path = f'{root}/era5_data_regrid/local/{year}/*/*/*_sfc.nc'
            self.sfc_dir += sorted(glob.glob(sfc_path))
        start_file_name = self.sfc_dir[0].split("/")[-1].split("_")[0]
        self.start_time = datetime.strptime(start_file_name,"%Y%m%d")

        self.static_dir = glob.glob(f"{root}/static/*.nc")
        self.static_ds = xr.open_mfdataset(self.static_dir)
        self.static_ds = self.static_ds.sel(lat=slice(None, None, -1))

        self.leadtime=leadtime
        self.step=step

    def __len__(self):
        return len(self.sfc_dir)*24-(self.step+1)*self.leadtime

    def __getitem__(self, index):
        t1 = self.start_time + timedelta(hours=index)
        t2 = t1 + timedelta(hours=self.leadtime)
        t3 = t1 + timedelta(hours=(self.step+1)*self.leadtime)

        t1_sfc = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t1.strftime("%Y")}/{t1.strftime("%Y%m")}/{t1.strftime("%Y%m%d")}/{t1.strftime("%Y%m%d")}_sfc.nc')
        t1_sfc = t1_sfc.sel(lat=slice(None, None, -1), time=np.datetime64(t1))
        t1_upper = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t1.strftime("%Y")}/{t1.strftime("%Y%m")}/{t1.strftime("%Y%m%d")}/{t1.strftime("%Y%m%d")}_upper.nc')
        t1_upper = t1_upper.sel(lat=slice(None, None, -1), time=np.datetime64(t1))

        t2_sfc = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t2.strftime("%Y")}/{t2.strftime("%Y%m")}/{t2.strftime("%Y%m%d")}/{t2.strftime("%Y%m%d")}_sfc.nc')
        t2_sfc = t2_sfc.sel(lat=slice(None, None, -1), time=np.datetime64(t2))
        t2_upper = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t2.strftime("%Y")}/{t2.strftime("%Y%m")}/{t2.strftime("%Y%m%d")}/{t2.strftime("%Y%m%d")}_upper.nc')
        t2_upper = t2_upper.sel(lat=slice(None, None, -1), time=np.datetime64(t2))

        t3_sfc = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t3.strftime("%Y")}/{t3.strftime("%Y%m")}/{t3.strftime("%Y%m%d")}/{t3.strftime("%Y%m%d")}_sfc.nc')
        t3_sfc = t3_sfc.sel(lat=slice(None, None, -1), time=np.datetime64(t3))
        t3_upper = xr.open_dataset(f'{self.root}/era5_data_regrid/local/{t3.strftime("%Y")}/{t3.strftime("%Y%m")}/{t3.strftime("%Y%m%d")}/{t3.strftime("%Y%m%d")}_upper.nc')
        t3_upper = t3_upper.sel(lat=slice(None, None, -1), time=np.datetime64(t3))
        input = {
            "surf_vars" :{
                "2t" : torch.stack([torch.tensor(t1_sfc["t2m"].values.astype(np.float32)), \
                                    torch.tensor(t2_sfc["t2m"].values.astype(np.float32))], dim=0),
                "10u": torch.stack([torch.tensor(t1_sfc["u10"].values.astype(np.float32)), \
                                    torch.tensor(t2_sfc["u10"].values.astype(np.float32))], dim=0),
                "10v": torch.stack([torch.tensor(t1_sfc["v10"].values.astype(np.float32)), \
                                    torch.tensor(t2_sfc["v10"].values.astype(np.float32))], dim=0),
                "msl": torch.stack([torch.tensor(t1_sfc["msl"].values.astype(np.float32)), \
                                    torch.tensor(t2_sfc["msl"].values.astype(np.float32))], dim=0),
            },
            "atmos_vars" : {
                "t": torch.stack([torch.tensor(t1_upper["t"].values.astype(np.float32)), \
                                  torch.tensor(t2_upper["t"].values.astype(np.float32))], dim=0),
                "u": torch.stack([torch.tensor(t1_upper["u"].values.astype(np.float32)), \
                                  torch.tensor(t2_upper["u"].values.astype(np.float32))], dim=0),
                "v": torch.stack([torch.tensor(t1_upper["v"].values.astype(np.float32)), \
                                  torch.tensor(t2_upper["v"].values.astype(np.float32))], dim=0),
                "q": torch.stack([torch.tensor(t1_upper["q"].values.astype(np.float32)), \
                                  torch.tensor(t2_upper["q"].values.astype(np.float32))], dim=0),
                "z": torch.stack([torch.tensor(t1_upper["z"].values.astype(np.float32)), \
                                  torch.tensor(t2_upper["z"].values.astype(np.float32))], dim=0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values.astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values.astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values.astype(np.float32)).squeeze(0),
            },
            "lat" :torch.tensor(t1_upper["lat"].values.astype(np.float32)),
            "lon" :torch.tensor(t1_upper["lon"].values.astype(np.float32)),
            "time": t2.strftime("%Y%m%d%H"),
            "atmos_levels":torch.tensor(t1_upper["pressure_level"].values.astype(np.int32)),
        }

        label = {
            "surf_vars" :{
                "2t" : torch.tensor(t3_sfc["t2m"].values.astype(np.float32)).unsqueeze(0),
                "10u": torch.tensor(t3_sfc["u10"].values.astype(np.float32)).unsqueeze(0),
                "10v": torch.tensor(t3_sfc["v10"].values.astype(np.float32)).unsqueeze(0),
                "msl": torch.tensor(t3_sfc["msl"].values.astype(np.float32)).unsqueeze(0),
            },
            "atmos_vars" : {
                "t": torch.tensor(t3_upper["t"].values.astype(np.float32)).unsqueeze(0),
                "u": torch.tensor(t3_upper["u"].values.astype(np.float32)).unsqueeze(0),
                "v": torch.tensor(t3_upper["v"].values.astype(np.float32)).unsqueeze(0),
                "q": torch.tensor(t3_upper["q"].values.astype(np.float32)).unsqueeze(0),
                "z": torch.tensor(t3_upper["z"].values.astype(np.float32)).unsqueeze(0),
            },
            "static_vars" : {
                "z"  : torch.tensor(self.static_ds["z"  ].values.astype(np.float32)).squeeze(0),
                "slt": torch.tensor(self.static_ds["slt"].values.astype(np.float32)).squeeze(0),
                "lsm": torch.tensor(self.static_ds["lsm"].values.astype(np.float32)).squeeze(0),
            },
            "lat" :torch.tensor(t3_upper["lat"].values.astype(np.float32)),
            "lon" :torch.tensor(t3_upper["lon"].values.astype(np.float32)),
            "time": t3.strftime("%Y%m%d%H"),
            "atmos_levels":torch.tensor(t3_upper["pressure_level"].values.astype(np.int32))
        }
        return input, label
