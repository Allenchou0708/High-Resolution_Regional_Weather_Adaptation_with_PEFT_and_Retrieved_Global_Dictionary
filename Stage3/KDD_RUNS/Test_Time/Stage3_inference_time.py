import re
from statistics import mean

file_path = "/work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/Test_Time/nohup_Stage3_Test_3year_East.txt"

values = []

with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        # 抓 "<float>it/s"
        match = re.search(r"([0-9]*\.?[0-9]+)\s*it/s", line)
        if match:
            values.append(float(match.group(1)))

if values:
    print(f"Count: {len(values)}")
    print(f"Average throughput: {mean(values):.2f} it/s")
else:
    print("No valid values found.")
