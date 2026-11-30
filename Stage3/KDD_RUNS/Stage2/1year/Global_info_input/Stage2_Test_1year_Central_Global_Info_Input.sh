#!/bin/bash

# Usage: bash Stage2_Test_1year_Central_Global_Info_Input.sh GPU_ID /absolute/path/to/checkpoint.pth
GPU=${1:-0}
export CUDA_VISIBLE_DEVICES=$GPU

python /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /scratch4/users/hrrr/regrid_hrrr_central \
    --global_info_input \
    --global_era5_dir /scratch5/users/nccu/era5_data/13level_global \
    --root_dir /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Stage2_Test_1year_Central_Global_Info_Input \
    --test_checkpoint_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Stage2_Train_1year_Central_Global_Info_Input/Stage2_Train_1year_Central_Global_Info_Input_1.pth \
    --leadtime 6 \
    --rollout_step 1 \
    --lr 1e-4 \
    --batch_size 3 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
    --codebook_size 4096 \
    --lambda_rd_init 0.9 \
    --use_zvq_project_layer \
    --zvq_project_layer_lr 1e-4 \
    --alpha_entropy 0.0001 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --train_dataset_years 2023 \
    --val_dataset_years 2024 \
    --test_dataset_years 2024 \
    --num_workers 12 \
    --multiresolution Half_Quarter \
    --alpha_1_2 0.005 \
    --alpha_1_4 0.005 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0 \
    --zone central
