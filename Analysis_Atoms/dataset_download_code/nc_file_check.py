import os
from datetime import datetime, timedelta
import argparse
from tqdm import tqdm

"""
    check the whole year data in hrrr_nc_check
    including existing or not and file capacity
"""

parser = argparse.ArgumentParser(description='Aurora Trainer')
parser.add_argument('--check_root', type=str, required=True, help='root folder to check nc files')
parser.add_argument('--start', type=str, required=True, help='start of the data date')
parser.add_argument('--end', type=str, required=True, help='end of the data date (not included)')
parser.add_argument("--years",type=int,nargs="+",required=True,help="Years to process, e.g. --years 2021 2022 2023")
args = parser.parse_args()
start = datetime.strptime(args.start, "%Y%m%d")
end = datetime.strptime(args.end, "%Y%m%d")

# inspect for these years like 2021, 2022, 2023
# inspect start ~ end (not included, before end) in these years ex : 1/1 ~ 2/28

ROOT = args.check_root # hrrr_nc_check root
years = args.years

print(f"years to check: {years}")

# expected size range (bytes)
SFC_MIN, SFC_MAX = 5*1024**2, 15*1024**2      # 5–15 MB
UP_MIN,  UP_MAX  = 80*1024**2, 200*1024**2    # 80–200 MB

missing_files = []
bad_sizes = []

for year in years:

    print(f"start = {start }, end = {end} for year {year}")
    # start = datetime(year, 1, 1, 0)
    # end   = datetime(year+1, 1, 1, 0)

    # start = datetime(2023, 1, 31, 0)
    # end   = datetime(2023, 2, 3, 0)

    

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
            if not os.path.exists(upper_path):
                missing_files.append(upper_path)

            # Check sizes if exist
            if os.path.exists(sfc_path):
                size = os.path.getsize(sfc_path)
                if not (SFC_MIN <= size <= SFC_MAX):
                    bad_sizes.append((sfc_path, size))

            if os.path.exists(upper_path):
                size = os.path.getsize(upper_path)
                if not (UP_MIN <= size <= UP_MAX):
                    bad_sizes.append((upper_path, size))

            t += timedelta(hours=1)
            pbar.update(1)

print("\n=== Missing Files ===")
if len(missing_files) == 0:
    print("All files exist.")
else:
    for f in missing_files:
        print(f)

print("\n=== Wrong File Sizes ===")
if len(bad_sizes) == 0:
    print("All file sizes are normal.")
else:
    for path, size in bad_sizes:
        print(f"{path}  ->  {size/1024**2:.2f} MB")