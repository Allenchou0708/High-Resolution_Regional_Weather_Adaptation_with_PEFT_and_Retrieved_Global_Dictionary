from google.cloud import storage
import os

from datetime import date, timedelta, datetime
from tqdm import tqdm
import argparse

def download_public_file(bucket_name, source_blob_name, destination_file_name):
    """Download a public HRRR GRIB2 file from Google Cloud Storage."""
    os.makedirs(os.path.dirname(destination_file_name), exist_ok=True)
    storage_client = storage.Client.create_anonymous_client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)

    # Skip if file already exists (for resume capability)
    if os.path.exists(destination_file_name):
        return

    blob.download_to_filename(destination_file_name)

"""
    Download hrrr dataset (all variable)
    if there are data originally in the data restore repository, we will omit the download
"""

# parser = argparse.ArgumentParser(description='Aurora Trainer')
# parser.add_argument('--LOCAL_BASE_PATH', type=str ,required=True, help='Type of the model')
# parser.add_argument('--YEAR', type = int, help='inlcuded')
# parser.add_argument('--Month', type = int, help='inlcuded')
# args = parser.parse_args()

parser = argparse.ArgumentParser(description='Aurora Trainer')
parser.add_argument('--start', type=str, required=True, help='start of the data date')
parser.add_argument('--end', type=str, required=True, help='end of the data date (included)')
parser.add_argument('--save_root', type=str, required=True, help='end of the data date (included)')
args = parser.parse_args()



# --- CONFIG ---
BUCKET_NAME = "high-resolution-rapid-refresh"
FORECAST_HOUR = "f00"  # 'f00' = analysis (no forecast)

# data store repository
# LOCAL_BASE_PATH = "/home/aimlab/ylchou109/hrrr_check" # ntu
LOCAL_BASE_PATH = args.save_root  # 115

start_date = datetime.strptime(args.start, "%Y%m%d").date()
end_date = datetime.strptime(args.end, "%Y%m%d").date()
YEAR = start_date.year

# --- PREP LOOP RANGE ---

days = (end_date - start_date).days + 1
total_files = days * 24 * 2  # 2 files per hour: sfc + prs

# --- INIT PROGRESS BAR ---
pbar = tqdm(total=total_files, desc=f"Downloading HRRR {YEAR}", unit="files")

storage_client = storage.Client.create_anonymous_client()
bucket = storage_client.bucket(BUCKET_NAME)

current = start_date
while current <= end_date:
    yyyymm = current.strftime("%Y%m")
    yyyymmdd = current.strftime("%Y%m%d")
    date_folder = f"hrrr.{yyyymmdd}/conus"

    for hour in range(0, 24):
        hour_str = f"{hour:02d}"
        cycle_hour = f"t{hour_str}z"

        # --- Local save paths ---
        sfc_local = f"{LOCAL_BASE_PATH}/{YEAR}/{yyyymm}/{yyyymmdd}/sfc/hrrr.{cycle_hour}.wrfsfc{FORECAST_HOUR}.grib2"
        prs_local = f"{LOCAL_BASE_PATH}/{YEAR}/{yyyymm}/{yyyymmdd}/prs/hrrr.{cycle_hour}.wrfprs{FORECAST_HOUR}.grib2"

        # --- Remote GCS paths ---
        sfc_blob = f"{date_folder}/hrrr.{cycle_hour}.wrfsfc{FORECAST_HOUR}.grib2"
        prs_blob = f"{date_folder}/hrrr.{cycle_hour}.wrfprs{FORECAST_HOUR}.grib2"

        # --- Download SFC + PRS ---
        try:
            # surface
            if not os.path.exists(sfc_local):
                blob = bucket.blob(sfc_blob)
                os.makedirs(os.path.dirname(sfc_local), exist_ok=True)
                blob.download_to_filename(sfc_local)
            pbar.update(1)

            # pressure
            if not os.path.exists(prs_local):
                blob = bucket.blob(prs_blob)
                os.makedirs(os.path.dirname(prs_local), exist_ok=True)
                blob.download_to_filename(prs_local)
            pbar.update(1)

        except Exception as e:
            print(f"⚠️  Missing: {yyyymmdd} {cycle_hour} — {e}")
            # still increment to avoid hanging bar
            pbar.update(2)

    current += timedelta(days=1)

pbar.close()
print("\n✅ Finished downloading HRRR 2022 SFC + PRS GRIB2 files.")