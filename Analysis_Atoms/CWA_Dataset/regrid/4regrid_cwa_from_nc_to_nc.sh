# 89
cd /scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model

python -m Stage3.CWA_Dataset.regrid.regrid_cwa_from_nc_to_nc \
    --regrid_weight_idx_path Stage3/CWA_Dataset/regrid/reusable_resource \
    --corn_data_path /scratch6 \
    --output_path /scratch3/users/ylchou109/regrid_cwa \
    --use_month \
    --selected_time 202301 202301 \
    --num_workers 8 \
    # --dev

    # selected_time : from_date to_date (included to_date)
    # 20230715 20240115 20240715

# 108

# ntu

# 96

# 106

# 115

# nano5


# corn_data_path : nc file path (full usa)
# regrid_weight_idx_path : reusable _resource
# output_path : where regrid hrrr generate and store
# selected_time : the time range to regrid 
# --use_date
