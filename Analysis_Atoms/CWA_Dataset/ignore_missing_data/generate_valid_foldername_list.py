import os
from datetime import datetime, timedelta
import csv
from tqdm import tqdm

#-------------- Hyper Parameters --------------------

step = 1
leadtime = 6

#------------------------------------------


root_dirs = [
    "/scratch6/rwrf",
    "/scratch6/rwrf_data"
]

output_csv = f"step{step}_leadtime{leadtime}_valid_folders.csv"

# -----------------------
# collect all folders
# -----------------------
folder_set = set()

for root in root_dirs:
    print(f"collect folders from {root}")
    for name in tqdm(os.listdir(root)):
        try : 
            current = datetime.strptime(name, "%Y-%m-%d_%H")
        except:
            print(f"error file name : {name}")
            continue

        file_time = current + timedelta(hours=4)
        file_name = file_time.strftime("%Y-%m-%d_%H")
        file_name = f"wrfout_d01_{file_name}_interp.nc"
        folder_path = os.path.join(root, name)
        file_path = os.path.join(folder_path, file_name)

        if os.path.isdir(folder_path) and os.path.isfile(file_path):
            folder_set.add(name)

# 轉成 datetime
time_list = []

for name in folder_set:
    try:
        t = datetime.strptime(name, "%Y-%m-%d_%H")
        time_list.append(t)
    except:
        pass

time_list.sort()

# 用 set 方便查找
time_set = set(time_list)

# -----------------------
# 找合法時間
# -----------------------

valid_times = []

print(f"check valid time : ")
for t in tqdm(time_list):

    ok = True

    for i in range(1, step + 2):

        check_time = t + timedelta(hours=i * leadtime)

        if check_time not in time_set:
            ok = False
            break

    if ok:
        valid_times.append(t)

# -----------------------
# 寫 CSV
# -----------------------

with open(output_csv, "w", newline="") as f:

    writer = csv.writer(f)

    for t in valid_times:
        writer.writerow([t.strftime("%Y-%m-%d_%H")])

print("valid samples:", len(valid_times))
print("saved to:", output_csv)