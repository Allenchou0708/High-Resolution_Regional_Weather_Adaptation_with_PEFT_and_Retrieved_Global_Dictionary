import os
from datetime import datetime, timedelta
from tqdm import tqdm

base_path_1 = "/scratch6/rwrf" # change to your 2018 ~ 2023 path 
base_path_2 = "/scratch6/rwrf_data" # change to your 2024 ~ 2025 path

output_file = "missing_cwa_hour.txt"

def check_range_file_exist(start_time, end_time, base_path):
    current = start_time
    total = 0
    missing = 0
    missing_list = []

    total_hours = int((end_time - start_time).total_seconds() // 3600) + 1

    with tqdm(total=total_hours, desc="Checking hours") as pbar:

        while current <= end_time:
            
            folder_name = current.strftime("%Y-%m-%d_%H") # format
            full_path = os.path.join(base_path, folder_name)

            total += 1

            if not os.path.isdir(full_path):
                missing += 1
                missing_list.append(f"{folder_name}")

            current += timedelta(hours=1)
            pbar.update(1)

    return total, missing, missing_list


start_1 = datetime(2018, 1, 1, 0)
end_1   = datetime(2023, 12, 31, 23)

start_2 = datetime(2024, 1, 1, 0)
end_2   = datetime(2025, 6, 15, 23)

print("Checking 2018/1/1 ~ 2023/12/31 ...")
total_1, missing_1, missing_list_1 = check_range_file_exist(start_1, end_1, base_path_1)

print("Checking 2024/1/1 ~ 2025/6/15 ...")
total_2, missing_2, missing_list_2 = check_range_file_exist(start_2, end_2, base_path_2)

with open(output_file, "w") as f:
    for item in missing_list_1:
        f.write(item + "\n")
    for item in missing_list_2:
        f.write(item + "\n")

print("\n===== statistics =====")

print(f"2018/1/1 ~ 2023/12/31")
print(f"Missing/Total: {missing_1}/{total_1} = {missing_1/total_1:.6f}")

print("\n2024/1/1 ~ 2025/6/15")
print(f"Missing/Total: {missing_2}/{total_2} = {missing_2/total_2:.6f}")

print("\nMissing list written to: ", output_file)