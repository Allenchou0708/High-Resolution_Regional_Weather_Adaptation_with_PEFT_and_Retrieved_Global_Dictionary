# ntu

# python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/nc_file_check.py \
#     --start "20221001" \
#     --end "20221017" \
#     --years 2022 \
#     --check_root "/scratch3/allenchou78/13level_local_w"

# 106
python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/dataset_download_code/ncdump_check_hrrr.py \
    --start "20230724" \
    --end "20230725" \
    --years 2023 \
    --check_root "/scratch2/hrrr_nc_check"

python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/dataset_download_code/ncdump_check_hrrr.py \
    --start "20240522" \
    --end "20240523" \
    --years 2024 \
    --check_root "/scratch2/hrrr_nc_check"


# 108
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/dataset_download_code/ncdump_check.py \
#     --start "20240101" \
#     --end "20240201" \
#     --years 2024 \
#     --check_root "/scratch3/allenchou78/hrrr_nc_check"

# inspect for these years like 2021, 2022, 2023
# inspect start ~ end (not included, before end) in these years ex : 1/1 ~ 2/28