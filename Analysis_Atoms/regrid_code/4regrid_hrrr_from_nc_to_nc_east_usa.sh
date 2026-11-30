# 89
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch3/users/ylchou109/test_regrid_hrrr_root_dir\
#     --array_root /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/reusable_resource\
#     --target_root /scratch3/users/ylchou109/test_regrid_code_hrrr_data_east_usa \
#     --crop_mode "1/16"\
#     --years 20230408 \
#     --use_date \
#     --zone "east"

# --target_root /scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data \

# 108
python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/regrid_hrrr_from_nc_to_nc.py \
    --root /scratch3/hrrr_data \
    --array_root /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/reusable_resource \
    --target_root /scratch3/allenchou78/regrid_hrrr_east \
    --crop_mode "1/16"\
    --zone "east" \
    --years 20211021 20211022 20211023 20211024 20211025 20211026 20211027 20211028 20211029 20211030 \
    --use_date \
    --not_regrid_w \
    --num_workers 8

# ntu
# python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /home/aimlab/ylchou109/hrrr_w_nc_check\
#     --array_root /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /home/aimlab/ylchou109/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 2022


# 96
# python /home/nccu/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch1/hrrr_nc_check\
#     --array_root /home/nccu/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /scratch1/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 20230724 \
#     --use_date

# python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch2/hrrr_nc_check \
#     --array_root /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /scratch2/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 20240522 \
#     --use_date
#     --years 2023

# 106
# python /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch2/hrrr_nc_check \
#     --array_root /scratch1/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /scratch2/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 202405 \
#     --use_month

# 115
# python /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /home/oopd1011/aurora/hrrr_nc_check \
#     --array_root /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/regrid_code/reusable_resource \
#     --target_root /home/ylchou109/regrid_hrrr_nc_check_east_2022 \
#     --crop_mode "1/16"\
#     --years 2022 \
#     --zone "east" \
#     --not_regrid_w \
#     --num_workers 8

 # root : nc file path (full usa)
 # array root : reusable _resource
 # target_root : where regrid hrrr generate and store
 # years : the year to regrid 
 # zone : west / central / east usa

# nano5
# python /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /work/allenchou78/hrrr_nc_check\
#     --array_root /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource \
#     --target_root /work/allenchou78/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 202409 \
#     --use_month
