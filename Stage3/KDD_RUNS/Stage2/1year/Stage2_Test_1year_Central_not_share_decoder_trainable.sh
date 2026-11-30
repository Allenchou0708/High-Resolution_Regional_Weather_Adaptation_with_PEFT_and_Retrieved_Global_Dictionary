#!/bin/bash

GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
export CUDA_VISIBLE_DEVICES=$GPU

umask 007

# nano5

python /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /scratch4/users/hrrr/regrid_hrrr_central/ \
    --root_dir /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Stage2_Train_1year_Central_not_share_decoder_trainable \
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
    --peft_method lora_updec \
    --finetune_mode samescale_d \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --zone central \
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
    --not_share_decoder \
    --test_checkpoint_path /scratch3/users/ylchou109/KDD_setting_branch/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Stage2_Train_1year_Central_not_share_decoder_trainable/Stage2_Train_1year_Central_not_share_decoder_trainable_4.pth \

# --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \