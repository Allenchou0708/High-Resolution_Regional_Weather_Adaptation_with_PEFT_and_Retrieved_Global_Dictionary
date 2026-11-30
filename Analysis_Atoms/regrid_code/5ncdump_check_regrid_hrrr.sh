# ntu

# python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/hrrr_aurora/dataset_download_code/nc_file_check.py \
#     --start "20221001" \
#     --end "20221017" \
#     --years 2022 \
#     --check_root "/scratch3/allenchou78/13level_local_w"

# 89
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/dataset_download_code/ncdump_check_regrid_hrrr.py \
#     --start "20230101" \
#     --end "20240101" \
#     --years 2023 \
#     --check_root "/scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data"

# 115
# python /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/ncdump_check_regrid_hrrr.py \
#     --start "20220101" \
#     --end "20230101" \
#     --years 2022 \
#     --check_root "/home/ylchou109/regrid_hrrr_nc_check_east_2022"

# pip install ncdump first
# start : the date we start check nc regrid file
# end : the date we end check nc regrid file (not including, this date will not be checked)
# years : the same as start, REQUIRED, or it will have bugs
# check_root : where nc regrid file store



# 106
# python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/dataset_download_code/ncdump_check_regrid_hrrr.py \
#     --start "20230724" \
#     --end "20230725" \
#     --years 2023 \
#     --check_root "/scratch2/regrid_hrrr_nc_check"

# python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/dataset_download_code/ncdump_check_regrid_hrrr.py \
#     --start "20240522" \
#     --end "20240523" \
#     --years 2024 \
#     --check_root "/scratch2/regrid_hrrr_nc_check"


# 108
python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/ncdump_check_regrid_hrrr.py \
    --start "20210801" \
    --end "20210802" \
    --years 2021 \
    --check_root "/scratch3/allenchou78/test_regrid_hrrr_west" \
    --zone east \
    --no_w

# --no_w : for 2021, 2022
# zone : for east

# python /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/ncdump_check_regrid_hrrr.py \
#     --start "20220101" \
#     --end "20230101" \
#     --years 2022 \
#     --check_root "/home/ylchou109/regrid_hrrr_nc_check_east_2022"


# inspect for these years like 2021, 2022, 2023
# inspect start ~ end (not included, before end) in these years ex : 1/1 ~ 2/28