#!/bin/bash

set -m   # 啟用 job control，讓 bash 成為 process group leader

python download_era5_w.py \
    --start "2021-10-01" \
    --end "2021-12-31" \
    --save_dir "/home/ylchou109/13level_local_w" \
    --region "local" \
    --levels "13_levels" \
    --no_batch_hours

# & 背景執行

# wait # wait for python done in case of orphant


# "/home/allenchou78/aurora_datasets/downloaded_era5_tw" nano5
# "/home/aimlab/13level_local_w" ntu
# "/home/aimlab/13level_local_w_little" ntu little sample