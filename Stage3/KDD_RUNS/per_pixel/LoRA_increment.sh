# python /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/per_pixel/LoRA_increment.py \
#   --original_output_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage2_Train_3year_Central_LoRA_24 \
#   --adjust_output_path   /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage2_Train_3year_Central_LoRA_24_increment \
#   --incremental_csv_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/per_pixel/LoRA_increment.csv


python /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/per_pixel/LoRA_increment.py \
  --incremental_csv_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/per_pixel/LoRA_increment.csv \
  --original_output_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage2_Train_3year_Central_LoRA_24 \
  --adjust_output_path   /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage2_Train_3year_Central_LoRA_24_increment \

python /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/KDD_RUNS/per_pixel/win_percent_per_pixel.py \
  --exp_name Stage3_vs_LoRA_increment \
  --exp_model_output_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage3_Train_3year_Central_23 \
  --baseline_model_output_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/per_pixels/hrrr_regrid/leadtime_6/test_Stage2_Train_3year_Central_LoRA_24_increment \
  --test_batch_size 8

