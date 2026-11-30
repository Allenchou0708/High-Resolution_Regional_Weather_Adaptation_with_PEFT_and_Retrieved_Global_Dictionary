#!/bin/bash

set -m   # 啟用 job control，讓 bash 成為 process group leader

python download_era5_w.py \
    --start "2022-06-01" \
    --end "2022-09-30" \
    --save_dir "/work/allenchou78/13level_local_w" \
    --region "local" \
    --levels "13_levels" \
    --no_batch_hours


# "/home/allenchou78/aurora_datasets/downloaded_era5_tw" nano5
# "/home/aimlab/13level_local_w" ntu
# "/home/aimlab/13level_local_w_little" ntu little sample