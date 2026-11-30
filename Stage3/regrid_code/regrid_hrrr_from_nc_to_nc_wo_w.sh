# 89
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch4/users/yl_hrrr/2021/202101/scratch3/hrrr_data\
#     --array_root /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data \
#     --crop_mode "1/16"\
#     --years 202307 202308 \
#     --use_month

# 108
# python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /scratch3/allenchou78/hrrr_nc_check\
#     --array_root /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /scratch3/allenchou78/test_hrrr_regrid_nc \
#     --crop_mode "1/16"\
#     --years 2023

# # ntu
# python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc.py \
#     --root /home/aimlab/ylchou109/hrrr_w_nc_check\
#     --array_root /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource\
#     --target_root /home/aimlab/ylchou109/regrid_hrrr_nc_check \
#     --crop_mode "1/16"\
#     --years 2022

# 115
python /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/regrid_hrrr_from_nc_to_nc_without_w.py \
    --root /home/oopd1011/aurora/hrrr_nc_check\
    --root /home/oopd1011/aurora/hrrr_nc_check\
    --array_root /home/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/regrid_code/reusable_resource \
    --target_root /home/ylchou109/regrid_hrrr_nc_check_2022 \
    --crop_mode "1/16"\
    --years 202207 202208 202209 202210 202211 202212 \
    --use_month \