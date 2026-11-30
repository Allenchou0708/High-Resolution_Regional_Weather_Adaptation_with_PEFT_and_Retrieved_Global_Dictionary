#!/usr/bin/env python3
"""
ERA5 Climatology
基於特定地點 (i,j) 在一年中特定日期 t 的「每日平均值」
"""

import os
import glob
import numpy as np
import xarray as xr
import torch
from datetime import datetime, timedelta
from tqdm import tqdm
import argparse
import pickle
from collections import defaultdict

class ClimatologyComputer:
    def __init__(self, data_root, output_dir, start_year=2013, end_year=2022, batch_size=30):
        self.data_root = data_root
        self.output_dir = output_dir
        self.start_year = start_year
        self.end_year = end_year
        self.batch_size = batch_size
        self.hour_scale = 24

        self.surf_vars = ["2t", "10u", "10v", "msl"]
        self.atmos_vars = ["t", "u", "v", "q", "z"]

        os.makedirs(output_dir, exist_ok=True)

        self.climatology_data = {
            'surf_vars': defaultdict(lambda: defaultdict(list)),
            'atmos_vars': defaultdict(lambda: defaultdict(list)),
            'metadata': {}
        }

        self.memory_usage = []

    def get_memory_usage(self):
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            return memory_info.rss / 1024 / 1024  # MB
        except ImportError:
            return 0

    def log_memory_usage(self, stage=""):
        memory_mb = self.get_memory_usage()
        self.memory_usage.append((stage, memory_mb))
        if memory_mb > 0:
            print(f"Memory usage {stage}: {memory_mb:.1f} MB")

    def clear_memory(self):
        import gc
        gc.collect()
        if hasattr(torch, 'cuda'):
            torch.cuda.empty_cache()
        print("Memory cleared")

    def get_date_key(self, date):
        # 固定為每日平均值，格式為 "MM-DD"
        return f"{date.month:02d}-{date.day:02d}"

    def load_hourly_data(self, year, month, day, hour):
        try:
            date_str = f"{year}{month:02d}{day:02d}"
            hour_str = f"{hour:02d}"
            month_str = f"{year}{month:02d}"

            sfc_path = f"{self.data_root}/{year}/{month_str}/{date_str}/{date_str}{hour_str}_sfc.nc"
            upper_path = f"{self.data_root}/{year}/{month_str}/{date_str}/{date_str}{hour_str}_upper.nc"
            if not os.path.exists(sfc_path) or not os.path.exists(upper_path):
                return None, None

            sfc_data = xr.open_dataset(sfc_path)
            upper_data = xr.open_dataset(upper_path)

            return sfc_data, upper_data

        except Exception as e:
            print(f"Failed Loading {year}/{month_str}/{date_str}/{hour:02d}: {e}")
            return None, None

    def extract_variables(self, sfc_data, upper_data):
        """From ERA5 dataset"""
        if sfc_data is None or upper_data is None:
            return None

        try:
            surf_vars = {
                "2t": sfc_data["t2m"].values[0, :-1, :-1].astype(np.float32),
                "10u": sfc_data["u10"].values[0, :-1, :-1].astype(np.float32),
                "10v": sfc_data["v10"].values[0, :-1, :-1].astype(np.float32),
                "msl": sfc_data["msl"].values[0, :-1, :-1].astype(np.float32),
            }

            atmos_vars = {
                "t": upper_data["t"].values[0, :, :-1, :-1].astype(np.float32),
                "u": upper_data["u"].values[0, :, :-1, :-1].astype(np.float32),
                "v": upper_data["v"].values[0, :, :-1, :-1].astype(np.float32),
                "q": upper_data["q"].values[0, :, :-1, :-1].astype(np.float32),
                "z": upper_data["z"].values[0, :, :-1, :-1].astype(np.float32),
            }

            return {
                'surf_vars': surf_vars,
                'atmos_vars': atmos_vars,
                'lat': upper_data["latitude"].values[:-1].astype(np.float32),
                'lon': upper_data["longitude"].values[:-1].astype(np.float32),
                'levels': upper_data["pressure_level"].values.astype(np.int32)
            }

        except Exception as e:
            print(f"Failed: {e}")
            return None

    def compute_climatology(self):
        print("Computing Daily Climatology (24-hour average)")
        print(f"Batch size: {self.batch_size} days per batch")

        total_days = 0
        for year in range(self.start_year, self.end_year + 1):
            start_date = datetime(year, 1, 1)
            end_date = datetime(year, 12, 31)
            total_days += (end_date - start_date).days + 1

        print(f"Total days to process: {total_days}")
        print(f"Estimated batches: {total_days // self.batch_size + 1}")

        processed_days = 0
        batch_count = 0

        self.log_memory_usage("Initial")

        for year in range(self.start_year, self.end_year + 1):
            print(f"\nWorking on year: {year}")

            self.climatology_data = {
                'surf_vars': defaultdict(lambda: defaultdict(list)),
                'atmos_vars': defaultdict(lambda: defaultdict(list)),
                'metadata': {}
            }

            start_date = datetime(year, 1, 1)
            end_date = datetime(year, 12, 31)
            days_in_year = (end_date - start_date).days + 1

            with tqdm(total=days_in_year, desc=f"Year {year}", unit="day", ncols=100) as year_pbar:
                current_date = start_date

                while current_date <= end_date:
                    self._process_daily_period(current_date)

                    current_date += timedelta(days=1)
                    processed_days += 1
                    year_pbar.update(1)

                    if processed_days % self.batch_size == 0:
                        batch_count += 1
                        self.log_memory_usage(f"Batch {batch_count}")

                        current_memory = self.get_memory_usage()
                        if current_memory > 8000:  # 8GB 警告
                            print(f"Warning: High memory usage ({current_memory:.1f} MB), clearing...")
                            self.clear_memory()

                    if processed_days % 10 == 0:
                        total_progress = (processed_days / total_days) * 100
                        year_pbar.set_postfix({
                            'Total Progress': f'{total_progress:.1f}%',
                            'Processed': f'{processed_days}/{total_days}',
                            'Batches': batch_count
                        })

            print(f"\nSaving year {year} results...")
            self._save_year_results(year)

            self.clear_memory()

        self.log_memory_usage("Final")
        self.clear_memory()

    def _save_intermediate_results(self, batch_count):
        intermediate_path = os.path.join(self.output_dir, f"climatology_batch_{batch_count}.pkl")

        intermediate_data = {
            'surf_vars': {},
            'atmos_vars': {},
            'metadata': self.climatology_data['metadata'],
            'batch_count': batch_count,
            'memory_usage': self.memory_usage
        }

        for var_name in self.surf_vars:
            intermediate_data['surf_vars'][var_name] = {}
            for date_key in self.climatology_data['surf_vars'][var_name]:
                daily_values = self.climatology_data['surf_vars'][var_name][date_key]
                if daily_values:
                    intermediate_data['surf_vars'][var_name][date_key] = np.mean(daily_values, axis=0)

        for var_name in self.atmos_vars:
            intermediate_data['atmos_vars'][var_name] = {}
            for date_key in self.climatology_data['atmos_vars'][var_name]:
                daily_values = self.climatology_data['atmos_vars'][var_name][date_key]
                if daily_values:
                    intermediate_data['atmos_vars'][var_name][date_key] = np.mean(daily_values, axis=0)

        with open(intermediate_path, 'wb') as f:
            pickle.dump(intermediate_data, f)

        print(f"Intermediate results saved: {intermediate_path}")

        for var_name in self.surf_vars:
            self.climatology_data['surf_vars'][var_name].clear()
        for var_name in self.atmos_vars:
            self.climatology_data['atmos_vars'][var_name].clear()

        self.clear_memory()

    def _save_year_results(self, year):
        year_output_dir = os.path.join(self.output_dir, f"year_{year}")
        os.makedirs(year_output_dir, exist_ok=True)

        year_climatology = self.compute_final_climatology()

        year_climatology['year'] = year
        year_climatology['hour_scale'] = 24
        npz_path = os.path.join(year_output_dir, "climatology_daily.npz")

        save_dict = {}
        save_dict['lat'] = year_climatology['metadata']['lat']
        save_dict['lon'] = year_climatology['metadata']['lon']
        save_dict['levels'] = year_climatology['metadata']['levels']
        save_dict['year'] = year_climatology['year']
        save_dict['hour_scale'] = year_climatology['hour_scale']

        for var_name, var_data in year_climatology['surf_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'surf_{var_name}_{date_key}'] = data

        for var_name, var_data in year_climatology['atmos_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'atmos_{var_name}_{date_key}'] = data

        np.savez_compressed(npz_path, **save_dict)

        print(f"Year {year} results saved: {npz_path}")

        surf_count = sum(len(year_climatology['surf_vars'][var]) for var in self.surf_vars)
        atmos_count = sum(len(year_climatology['atmos_vars'][var]) for var in self.atmos_vars)
        print(f"  Surface variables: {surf_count} time points")
        print(f"  Atmospheric variables: {atmos_count} time points")

    def _get_scale_name(self):
        return "Daily (24-hour average)"

    def _process_daily_period(self, current_date):
        date_key = self.get_date_key(current_date)
        daily_surf_data = defaultdict(list)
        daily_atmos_data = defaultdict(list)

        for hour in range(24):
            sfc_data, upper_data = self.load_hourly_data(
                current_date.year,
                current_date.month,
                current_date.day,
                hour
            )

            if sfc_data is not None and upper_data is not None:
                extracted_data = self.extract_variables(sfc_data, upper_data)

                if extracted_data is not None:
                    for var_name, var_data in extracted_data['surf_vars'].items():
                        daily_surf_data[var_name].append(var_data)

                    for var_name, var_data in extracted_data['atmos_vars'].items():
                        daily_atmos_data[var_name].append(var_data)

                    if 'lat' not in self.climatology_data['metadata']:
                        self.climatology_data['metadata'] = {
                            'lat': extracted_data['lat'],
                            'lon': extracted_data['lon'],
                            'levels': extracted_data['levels']
                        }

        if daily_surf_data and daily_atmos_data:
            for var_name, var_list in daily_surf_data.items():
                if var_list:
                    daily_mean = np.mean(var_list, axis=0)
                    self.climatology_data['surf_vars'][var_name][date_key].append(daily_mean)

            for var_name, var_list in daily_atmos_data.items():
                if var_list:
                    daily_mean = np.mean(var_list, axis=0)
                    self.climatology_data['atmos_vars'][var_name][date_key].append(daily_mean)

    def compute_final_climatology(self):
        print("Finalizing climatology computation...")

        final_climatology = {
            'surf_vars': {},
            'atmos_vars': {},
            'metadata': self.climatology_data['metadata']
        }

        print("Processing surface variables...")
        with tqdm(total=len(self.surf_vars), desc="Surface vars", unit="var", ncols=80) as surf_pbar:
            for var_name in self.surf_vars:
                var_climatology = {}

                for date_key in self.climatology_data['surf_vars'][var_name]:
                    daily_values = self.climatology_data['surf_vars'][var_name][date_key]
                    if daily_values:
                        var_climatology[date_key] = np.mean(daily_values, axis=0)

                final_climatology['surf_vars'][var_name] = var_climatology
                surf_pbar.update(1)
                surf_pbar.set_postfix({'Var': var_name})

        print("Processing atmospheric variables...")
        with tqdm(total=len(self.atmos_vars), desc="Atmospheric vars", unit="var", ncols=80) as atmos_pbar:
            for var_name in self.atmos_vars:
                var_climatology = {}

                for date_key in self.climatology_data['atmos_vars'][var_name]:
                    daily_values = self.climatology_data['atmos_vars'][var_name][date_key]
                    if daily_values:
                        var_climatology[date_key] = np.mean(daily_values, axis=0)

                final_climatology['atmos_vars'][var_name] = var_climatology
                atmos_pbar.update(1)
                atmos_pbar.set_postfix({'Var': var_name})

        return final_climatology

    def save_climatology(self, climatology):
        print("Saving as NPZ format...")

        # 保存為 NPZ 格式
        npz_path = os.path.join(self.output_dir, "climatology_daily.npz")
        save_dict = {}

        save_dict['lat'] = climatology['metadata']['lat']
        save_dict['lon'] = climatology['metadata']['lon']
        save_dict['levels'] = climatology['metadata']['levels']

        for var_name, var_data in climatology['surf_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'surf_{var_name}_{date_key}'] = data

        for var_name, var_data in climatology['atmos_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'atmos_{var_name}_{date_key}'] = data

        np.savez_compressed(npz_path, **save_dict)

        print(f"NPZ: {npz_path}")

    def run(self):
        import time
        start_time = time.time()

        print("Starting climatology computation...")
        print(f"Time period: {self.start_year} - {self.end_year}")
        print(f"Time scale: Daily (24-hour average)")
        print(f"Data root: {self.data_root}")
        print(f"Output directory: {self.output_dir}")
        print("-" * 60)

        self.compute_climatology()

        print("\n" + "-" * 60)
        print("Computing final climatology statistics...")
        final_climatology = self.compute_final_climatology()

        print("\n" + "-" * 60)
        print("Saving climatology data...")
        self.save_climatology(final_climatology)

        end_time = time.time()
        elapsed_time = end_time - start_time

        print("\n" + "=" * 60)
        print("Climatology computation completed!")
        print(f"Total time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")

        total_days = 0
        for year in range(self.start_year, self.end_year + 1):
            start_date = datetime(year, 1, 1)
            end_date = datetime(year, 12, 31)
            total_days += (end_date - start_date).days + 1

        if total_days > 0:
            days_per_second = total_days / elapsed_time
            print(f"Processing speed: {days_per_second:.2f} days/second")

            if self.start_year == 2013 and self.end_year == 2022:
                print(f"Estimated time for 2013-2022 (10 years): {elapsed_time * 10:.2f} seconds ({elapsed_time * 10 / 3600:.2f} hours)")
            elif self.start_year == 2013 and self.end_year == 2013:
                print(f"Estimated time for 2013-2022 (10 years): {elapsed_time * 10:.2f} seconds ({elapsed_time * 10 / 3600:.2f} hours)")

        print("=" * 60)

    def merge_yearly_results(self, start_year=None, end_year=None):
        if start_year is None:
            start_year = self.start_year
        if end_year is None:
            end_year = self.end_year

        print(f"Merging climatology data: {start_year} - {end_year}")
        print("=" * 60)

        merged_data = {
            'surf_vars': defaultdict(lambda: defaultdict(list)),
            'atmos_vars': defaultdict(lambda: defaultdict(list)),
            'metadata': None
        }

        loaded_years = []

        for year in range(start_year, end_year + 1):
            year_data = self._load_year_data(year)
            if year_data is not None:
                loaded_years.append(year)

                if merged_data['metadata'] is None:
                    merged_data['metadata'] = year_data['metadata']

                for var_name in self.surf_vars:
                    if var_name in year_data['surf_vars']:
                        for date_key, data in year_data['surf_vars'][var_name].items():
                            merged_data['surf_vars'][var_name][date_key].append(data)

                for var_name in self.atmos_vars:
                    if var_name in year_data['atmos_vars']:
                        for date_key, data in year_data['atmos_vars'][var_name].items():
                            merged_data['atmos_vars'][var_name][date_key].append(data)

        print(f"Successfully loaded {len(loaded_years)} years: {loaded_years}")

        if not loaded_years:
            print("No year data found!")
            return None

        print("\nComputing final climatology statistics...")
        print("=" * 60)

        final_climatology = {
            'surf_vars': {},
            'atmos_vars': {},
            'metadata': merged_data['metadata'],
            'years': f"{start_year}-{end_year}",
            'hour_scale': self.hour_scale
        }

        print("Processing surface variables...")
        with tqdm(total=len(self.surf_vars), desc="Surface vars", unit="var", ncols=80) as surf_pbar:
            for var_name in self.surf_vars:
                var_climatology = {}

                for date_key in merged_data['surf_vars'][var_name]:
                    yearly_values = merged_data['surf_vars'][var_name][date_key]
                    if yearly_values:
                        var_climatology[date_key] = np.mean(yearly_values, axis=0)

                final_climatology['surf_vars'][var_name] = var_climatology
                surf_pbar.update(1)
                surf_pbar.set_postfix({'Var': var_name})

        print("Processing atmospheric variables...")
        with tqdm(total=len(self.atmos_vars), desc="Atmospheric vars", unit="var", ncols=80) as atmos_pbar:
            for var_name in self.atmos_vars:
                var_climatology = {}

                for date_key in merged_data['atmos_vars'][var_name]:
                    yearly_values = merged_data['atmos_vars'][var_name][date_key]
                    if yearly_values:
                        var_climatology[date_key] = np.mean(yearly_values, axis=0)

                final_climatology['atmos_vars'][var_name] = var_climatology
                atmos_pbar.update(1)
                atmos_pbar.set_postfix({'Var': var_name})

        self._save_final_climatology(final_climatology)

        print("\n" + "=" * 60)
        print("Climatology merging completed!")
        print(f"Years processed: {loaded_years}")
        print("=" * 60)

        return final_climatology

    def _load_year_data(self, year):
        year_dir = os.path.join(self.output_dir, f"year_{year}")
        npz_path = os.path.join(year_dir, "climatology_daily.npz")

        if not os.path.exists(npz_path):
            print(f"Warning: Year {year} data not found: {npz_path}")
            return None

        try:
            data = np.load(npz_path, mmap_mode='r')

            year_data = {
                'surf_vars': {},
                'atmos_vars': {},
                'metadata': {
                    'lat': data['lat'],
                    'lon': data['lon'],
                    'levels': data['levels']
                },
                'year': int(data['year']),
                'hour_scale': int(data['hour_scale'])
            }

            for key in data.keys():
                if key.startswith('surf_'):
                    parts = key.split('_', 2)  # surf_var_date
                    if len(parts) == 3:
                        var_name = parts[1]
                        date_key = parts[2]
                        if var_name not in year_data['surf_vars']:
                            year_data['surf_vars'][var_name] = {}
                        year_data['surf_vars'][var_name][date_key] = data[key]

            for key in data.keys():
                if key.startswith('atmos_'):
                    parts = key.split('_', 2)  # atmos_var_date
                    if len(parts) == 3:
                        var_name = parts[1]
                        date_key = parts[2]
                        if var_name not in year_data['atmos_vars']:
                            year_data['atmos_vars'][var_name] = {}
                        year_data['atmos_vars'][var_name][date_key] = data[key]

            data.close()
            print(f"Loaded year {year}: {npz_path}")
            return year_data
        except Exception as e:
            print(f"Error loading year {year}: {e}")
            return None

    def _save_final_climatology(self, final_climatology):
        print("\nSaving final climatology as NPZ...")

        npz_path = os.path.join(self.output_dir, "climatology_daily.npz")
        save_dict = {}

        save_dict['lat'] = final_climatology['metadata']['lat']
        save_dict['lon'] = final_climatology['metadata']['lon']
        save_dict['levels'] = final_climatology['metadata']['levels']
        save_dict['years'] = final_climatology['years']
        save_dict['hour_scale'] = final_climatology['hour_scale']

        for var_name, var_data in final_climatology['surf_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'surf_{var_name}_{date_key}'] = data

        for var_name, var_data in final_climatology['atmos_vars'].items():
            for date_key, data in var_data.items():
                save_dict[f'atmos_{var_name}_{date_key}'] = data

        np.savez_compressed(npz_path, **save_dict)

        print("\nFinal climatology statistics:")
        for var_name in self.surf_vars:
            count = len(final_climatology['surf_vars'][var_name])
            print(f"  {var_name}: {count} time points")

        for var_name in self.atmos_vars:
            count = len(final_climatology['atmos_vars'][var_name])
            print(f"  {var_name}: {count} time points")

def main():
    parser = argparse.ArgumentParser(description="Computing Climatology")
    parser.add_argument('--mode', type=str, default='compute',choices=['compute', 'merge', 'single_year'])
    parser.add_argument('--data_root', type=str,default="/scratch1/era5_data/13level_local")
    parser.add_argument('--output_dir', type=str,default="/scratch1/byron/repo/climatology")
    parser.add_argument('--start_year', type=int, default=2013)
    parser.add_argument('--end_year', type=int, default=2022)
    parser.add_argument('--year', type=int)
    parser.add_argument('--batch_size', type=int, default=365)

    args = parser.parse_args()

    print("ERA5 Climatology Computation Tool")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Data root: {args.data_root}")
    print(f"Output directory: {args.output_dir}")
    print(f"Time scale: Daily (24-hour average)")
    print(f"Batch size: {args.batch_size}")
    print("=" * 60)

    if args.mode == 'single_year':
        if args.year is None:
            print("Error: --year is required for single_year mode")
            return
        print(f"Single year computation: {args.year}")

        computer = ClimatologyComputer(
            data_root=args.data_root,
            output_dir=args.output_dir,
            start_year=args.year,
            end_year=args.year,
            batch_size=args.batch_size
        )
        computer.run()

    elif args.mode == 'merge':
        print(f"Merging years: {args.start_year} - {args.end_year}")

        computer = ClimatologyComputer(
            data_root=args.data_root,
            output_dir=args.output_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            batch_size=args.batch_size
        )
        computer.merge_yearly_results(args.start_year, args.end_year)

    elif args.mode == 'compute':
        print(f"Computing years: {args.start_year} - {args.end_year}")

        computer = ClimatologyComputer(
            data_root=args.data_root,
            output_dir=args.output_dir,
            start_year=args.start_year,
            end_year=args.end_year,
            batch_size=args.batch_size
        )
        computer.run()

        print("\n" + "=" * 60)
        print("Computing completed. Starting merge process...")
        computer.merge_yearly_results(args.start_year, args.end_year)

if __name__ == "__main__":
    main()