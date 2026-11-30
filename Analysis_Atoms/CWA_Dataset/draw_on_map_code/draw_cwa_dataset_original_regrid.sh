python draw_cwa_dataset_original_regrid.py \
    --regrid_data_root /scratch3/users/ylchou109/regrid_cwa/rwrf_data \
    --original_data_root /scratch6/rwrf_data \
    --output_root /scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Stage3/CWA_Dataset/draw_on_map_result \
    --start_time '2024011504'

# start_time like 2024010110, and it will get data from 2024010106, because we use leadtime = 4 data

# please fill in regrid_data_root even if draw_mode == single_original