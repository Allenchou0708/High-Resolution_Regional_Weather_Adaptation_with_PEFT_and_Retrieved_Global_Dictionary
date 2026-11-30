import re
from statistics import mean

file_path = "/work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/Test_Time/nohup_Stage3_Test_3year_East_test_time.txt"

values = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        # 抓 "prepare batch dataset: <float> 秒"
        match = re.search(r"prepare batch dataset:\s*([0-9]*\.?[0-9]+)", line)
        if match:
            values.append(float(match.group(1)))

if values:
    print(f"Count: {len(values)}")
    print(f"Average prepare batch dataset time: {mean(values):.6f} 秒")
else:
    print("No valid values found.")
