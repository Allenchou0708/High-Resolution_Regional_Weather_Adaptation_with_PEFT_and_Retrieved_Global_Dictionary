import os
import subprocess
from datetime import datetime, timedelta
import argparse
from tqdm import tqdm
import xarray as xr
import sys

"""
    Check NetCDF files integrity by attempting to open them using ncdump -h
    Similar to nc_file_check.py but verifies file readability instead of size
    Falls back to Python xarray if ncdump is not available
"""

parser = argparse.ArgumentParser(description='NetCDF File Integrity Checker')
parser.add_argument('--check_root', type=str, default="/scratch5/users/nccu/era5_data/13level_global")
parser.add_argument('--start', type=str, default="20240101")
parser.add_argument('--end', type=str, default="20241231", help="not included")
parser.add_argument('--zone', type=str, default="central", help="not included")
parser.add_argument("--years", type=int, nargs="+", default=[2024],
                    help="Years to process (required), e.g. --years 2021 2022 2023")
parser.add_argument('--no_w', action='store_true', help='only training, no testing')

args = parser.parse_args()
start = datetime.strptime(args.start, "%Y%m%d")
end = datetime.strptime(args.end, "%Y%m%d")

# inspect for these years like 2021, 2022, 2023
# inspect start ~ end (not included, before end) in these years ex : 1/1 ~ 2/28

ROOT = args.check_root
years = args.years

# 驗證 years 不為空
if not years:
    parser.error("--years must be provided with at least one year")

# Check if ncdump is available
ncdump_available = False
try:
    result = subprocess.run(['ncdump', '-h'], capture_output=True, timeout=1)
    ncdump_available = True
except (FileNotFoundError, subprocess.TimeoutExpired):
    ncdump_available = False

if ncdump_available:
    print("Using ncdump -h to check files...")
else:
    print("ncdump not found, using Python xarray to check files...")

print(f"years to check: {years}")

missing_files = []
corrupted_files = []

def check_file_with_ncdump(file_path, require_w=False):
    """Check file using ncdump -h command and validate structure"""
    try:
        result = subprocess.run(
            ['ncdump', '-h', file_path],
            capture_output=True,
            timeout=30,
            text=True
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip() if result.stderr else "Unknown error"
            return False, error_msg

        header = result.stdout

        # ---- 檢查 lat / lon size ----
        lat_ok = False
        lon_ok = False

        lon_standard = 450 if args.zone == "east" else 452

        for line in header.splitlines():
            line = line.strip()
            # print(line)
            if line.startswith("lat ="):
                lat_val = int(line.split("=")[1].replace(";", "").strip())
                lat_ok = (lat_val == 268)
            elif line.startswith("lon ="):
                lon_val = int(line.split("=")[1].replace(";", "").strip())
                lon_ok = (lon_val == lon_standard)

        # sys.exit()
        if not lat_ok or not lon_ok:
            return False, f"Invalid lat/lon size (lat_ok={lat_ok}, lon_ok={lon_ok})"

        # ---- 檢查 upper 是否有 w ----
        if require_w:
            if args.no_w : 
                
                return True, None
            if "float w(" not in header:
                return False, "Missing variable 'w'"

        return True, None

    except subprocess.TimeoutExpired:
        return False, "Timeout (file check took too long)"
    except Exception as e:
        return False, str(e)


def check_file_with_xarray(file_path, require_w=False):
    """Check file using Python xarray and validate structure"""
    try:
        ds = xr.open_dataset(file_path)

        # ---- 檢查 lat / lon size ----
        if "lat" not in ds.dims or "lon" not in ds.dims:
            ds.close()
            return False, "Missing lat/lon dimension"

        lon_standard = 450 if args.zone == "east" else 452
        

        if ds.dims["lat"] != 268 or ds.dims["lon"] != lon_standard:
            ds.close()
            return False, f"Invalid lat/lon size (lat={ds.dims['lat']}, lon={ds.dims['lon']})"



        # ---- 檢查 upper 是否有 w ----
        if require_w:

            if args.no_w :
                ds.close()
                return True, None

            if "w" not in ds.variables:
                ds.close()
                return False, "Missing variable 'w'"

        ds.close()
        return True, None

    except Exception as e:
        return False, str(e)


for year in years:

    print(f"start = {start }, end = {end} for year {year}")

    total_hours = int((end - start).total_seconds() // 3600)  # 與 while t < end 對應的 steps

    with tqdm(total=total_hours, desc=f"Year {year}", unit='h') as pbar:

        t = start

        while t < end:
            yYY = t.strftime("%Y")
            yYYMM = t.strftime("%Y%m")
            yYYMMDD = t.strftime("%Y%m%d")
            yYYMMDDHH = t.strftime("%Y%m%d%H")

            folder = f"{ROOT}/{yYY}/{yYYMM}/{yYYMMDD}"
            sfc_path   = f"{folder}/{yYYMMDDHH}_sfc.nc"
            upper_path = f"{folder}/{yYYMMDDHH}_upper.nc"

            # Check existence
            if not os.path.exists(sfc_path):
                missing_files.append(sfc_path)
            else:
                # Try to open the file
                if ncdump_available:
                    success, error = check_file_with_ncdump(sfc_path, require_w=False)
                else:
                    success, error = check_file_with_xarray(sfc_path, require_w=False)

                if not success:
                    corrupted_files.append((sfc_path, error))

            if not os.path.exists(upper_path):
                missing_files.append(upper_path)
            else:
                # Try to open the file
                if ncdump_available:
                    success, error = check_file_with_ncdump(upper_path, require_w=True)
                else:
                    success, error = check_file_with_xarray(upper_path, require_w=True)

                if not success:
                    corrupted_files.append((upper_path, error))

            t += timedelta(hours=1)
            pbar.update(1)

print("\n=== Missing Files ===")
if len(missing_files) == 0:
    print("All files exist.")
else:
    for f in missing_files:
        print(f)

print("\n=== Corrupted Files (Cannot be opened) ===")
if len(corrupted_files) == 0:
    print("All files can be opened successfully.")
else:
    for path, error in corrupted_files:
        print(f"{path}")
        print(f"  Error: {error}")

