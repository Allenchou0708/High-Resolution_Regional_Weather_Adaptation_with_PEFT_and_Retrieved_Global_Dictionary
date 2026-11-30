#!/usr/bin/env python3

import os
import pickle
import numpy as np
import torch
from aurora.batch import Batch, Metadata
from datetime import datetime, timedelta
import mmap
import gc

class ClimatologyLoader:
    def __init__(self, climatology_path):
        """簡化的氣候數據載入器，只支援每日平均值"""
        self.climatology_path = climatology_path
        self.climatology_data = None
        self.mmap_file = None
        self.mmap_data = None

        if os.path.exists(climatology_path):
            file_size = os.path.getsize(climatology_path) / (1024**3)
            print(f"Climatology File: {file_size:.2f} GB")

        self.load_climatology()

    def load_climatology(self):
        if not os.path.exists(self.climatology_path):
            raise FileNotFoundError(f"Didn't find: {self.climatology_path}")

        file_ext = os.path.splitext(self.climatology_path)[1].lower()

        if file_ext == '.pkl':
            self._load_pkl_with_memory_mapping()
        elif file_ext == '.npz':
            self.climatology_data = self._load_npz_climatology()
        else:
            raise ValueError(f"Can not support: {file_ext}")


    def _load_pkl_with_memory_mapping(self):
        try:
            self.mmap_file = open(self.climatology_path, 'rb')
            self.mmap_data = mmap.mmap(self.mmap_file.fileno(), 0, access=mmap.ACCESS_READ)
            self.climatology_data = pickle.load(self.mmap_data)

        except Exception as e:
            self._load_traditional()

    def _load_traditional(self):
        with open(self.climatology_path, 'rb') as f:
            self.climatology_data = pickle.load(f)

    def _load_npz_climatology(self):
        try:
            data = np.load(self.climatology_path, mmap_mode='r')

            climatology = {
                'surf_vars': {},
                'atmos_vars': {},
                'metadata': {}
            }

            climatology['metadata']['lat'] = data['lat']
            climatology['metadata']['lon'] = data['lon']
            climatology['metadata']['levels'] = data['levels']

            surf_vars = ["2t", "10u", "10v", "msl"]
            for var_name in surf_vars:
                climatology['surf_vars'][var_name] = {}
                for key in data.keys():
                    if key.startswith(f'surf_{var_name}_'):
                        date_key = key.replace(f'surf_{var_name}_', '')
                        climatology['surf_vars'][var_name][date_key] = data[key]

            atmos_vars = ["t", "u", "v", "q", "z"]
            for var_name in atmos_vars:
                climatology['atmos_vars'][var_name] = {}
                for key in data.keys():
                    if key.startswith(f'atmos_{var_name}_'):
                        date_key = key.replace(f'atmos_{var_name}_', '')
                        climatology['atmos_vars'][var_name][date_key] = data[key]

            print("Loaded NPZ successful")
            return climatology

        except Exception as e:
            print(f"Error: {e}")

            data = np.load(self.climatology_path)

            climatology = {
                'surf_vars': {},
                'atmos_vars': {},
                'metadata': {}
            }

            climatology['metadata']['lat'] = data['lat']
            climatology['metadata']['lon'] = data['lon']
            climatology['metadata']['levels'] = data['levels']

            surf_vars = ["2t", "10u", "10v", "msl"]
            for var_name in surf_vars:
                climatology['surf_vars'][var_name] = {}
                for key in data.keys():
                    if key.startswith(f'surf_{var_name}_'):
                        date_key = key.replace(f'surf_{var_name}_', '')
                        climatology['surf_vars'][var_name][date_key] = data[key]

            atmos_vars = ["t", "u", "v", "q", "z"]
            for var_name in atmos_vars:
                climatology['atmos_vars'][var_name] = {}
                for key in data.keys():
                    if key.startswith(f'atmos_{var_name}_'):
                        date_key = key.replace(f'atmos_{var_name}_', '')
                        climatology['atmos_vars'][var_name][date_key] = data[key]

            return climatology

    def get_date_key(self, date):
        """簡化的日期鍵生成，只支援每日平均值"""
        if isinstance(date, str):
            # (YYYYMMDDHH)
            date_obj = datetime.strptime(date, '%Y%m%d%H')
        elif isinstance(date, datetime):
            date_obj = date
        else:
            raise ValueError(f"不支援的日期格式: {date}")

        # 固定為日平均：月-日格式
        return f"{date_obj.month:02d}-{date_obj.day:02d}"

    def get_climatology_at_key(self, date_key):
        climatology_data = {
            'surf_vars': {},
            'atmos_vars': {}
        }

        for var_name in self.climatology_data['surf_vars']:
            if date_key in self.climatology_data['surf_vars'][var_name]:
                climatology_data['surf_vars'][var_name] = self.climatology_data['surf_vars'][var_name][date_key]
            else:
                climatology_data['surf_vars'][var_name] = None

        for var_name in self.climatology_data['atmos_vars']:
            if date_key in self.climatology_data['atmos_vars'][var_name]:
                climatology_data['atmos_vars'][var_name] = self.climatology_data['atmos_vars'][var_name][date_key]
            else:
                climatology_data['atmos_vars'][var_name] = None

        return climatology_data

    def create_climatology_batch(self, target_batch, device=None):
        """
        Args:
            target_batch: Batch
            device: CPU/GPU

        Returns:
            climatology_batch: Batch
        """
        if self.climatology_data is None:
            raise ValueError("氣候數據未載入")

        target_time = target_batch.metadata.time[0] if target_batch.metadata.time else None

        if target_time is None:
            climatology_data = self.get_climatology_at_key("01-01")
        else:
            # 簡化版本：直接使用每日平均值，不需要插值
            date_key = self.get_date_key(target_time)
            climatology_data = self.get_climatology_at_key(date_key)

        climatology_batch = Batch(
            surf_vars={},
            atmos_vars={},
            static_vars=target_batch.static_vars,
            metadata=target_batch.metadata
        )

        for var_name in target_batch.surf_vars.keys():
            if var_name in climatology_data['surf_vars']:
                clim_data = climatology_data['surf_vars'][var_name]
                if clim_data is not None:
                    clim_tensor = torch.from_numpy(clim_data).float()

                    target_shape = target_batch.surf_vars[var_name].shape
                    if clim_tensor.dim() == 2:  # (H, W)
                        clim_tensor = clim_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                        clim_tensor = clim_tensor.expand(target_shape)

                    climatology_batch.surf_vars[var_name] = clim_tensor
                else:
                    print(f"[Warming] didn't find {var_name}, by default")
                    climatology_batch.surf_vars[var_name] = torch.zeros_like(target_batch.surf_vars[var_name])
            else:
                climatology_batch.surf_vars[var_name] = torch.zeros_like(target_batch.surf_vars[var_name])

        for var_name in target_batch.atmos_vars.keys():
            if var_name in climatology_data['atmos_vars']:
                clim_data = climatology_data['atmos_vars'][var_name]
                if clim_data is not None:
                    clim_tensor = torch.from_numpy(clim_data).float()

                    target_shape = target_batch.atmos_vars[var_name].shape
                    if clim_tensor.dim() == 3:  # (C, H, W)
                        clim_tensor = clim_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, C, H, W)
                        clim_tensor = clim_tensor.expand(target_shape)

                    climatology_batch.atmos_vars[var_name] = clim_tensor
                else:
                    print(f"[Warming] didn't find {var_name}, by default")
                    climatology_batch.atmos_vars[var_name] = torch.zeros_like(target_batch.atmos_vars[var_name])
            else:
                climatology_batch.atmos_vars[var_name] = torch.zeros_like(target_batch.atmos_vars[var_name])

        if device is not None:
            climatology_batch = climatology_batch.to(device)

        return climatology_batch

    def close(self):
        if self.mmap_data is not None:
            self.mmap_data.close()
        if self.mmap_file is not None:
            self.mmap_file.close()
        self.climatology_data = None
        gc.collect()

    def __del__(self):
        self.close()

    def get_available_dates(self):
        if self.climatology_data is None:
            return []

        if self.climatology_data['surf_vars']:
            first_var = list(self.climatology_data['surf_vars'].keys())[0]
            return list(self.climatology_data['surf_vars'][first_var].keys())

        return []

    def print_summary(self):
        if self.climatology_data is None:
            print("氣候數據未載入")
            return

        print("氣候數據摘要:")
        print(f"  檔案路徑: {self.climatology_path}")
        print(f"  表面變數: {list(self.climatology_data['surf_vars'].keys())}")
        for var_name, var_data in self.climatology_data['surf_vars'].items():
            print(f"    {var_name}: {len(var_data)} 個日期")

        print(f"  大氣變數: {list(self.climatology_data['atmos_vars'].keys())}")
        for var_name, var_data in self.climatology_data['atmos_vars'].items():
            print(f"    {var_name}: {len(var_data)} 個日期")

        if 'metadata' in self.climatology_data:
            metadata = self.climatology_data['metadata']
            print(f"  緯度範圍: {metadata['lat'].min():.2f} 到 {metadata['lat'].max():.2f}")
            print(f"  經度範圍: {metadata['lon'].min():.2f} 到 {metadata['lon'].max():.2f}")
            print(f"  壓力層級: {len(metadata['levels'])} 層")

        available_dates = self.get_available_dates()
        print(f"  可用日期: {len(available_dates)} 個")
        if available_dates:
            print(f"    範圍: {min(available_dates)} 到 {max(available_dates)}")

def test_climatology_loader():
    climatology_path = "/scratch1/byron/repo/climatology/climatology_6h.pkl"

    try:
        loader = ClimatologyLoader(climatology_path)
        loader.print_summary()
        print("氣候數據讀取器測試成功！")

        loader.close()
        print("資源清理完成")

    except Exception as e:
        print(f"氣候數據讀取器測試失敗: {e}")

if __name__ == "__main__":
    test_climatology_loader()