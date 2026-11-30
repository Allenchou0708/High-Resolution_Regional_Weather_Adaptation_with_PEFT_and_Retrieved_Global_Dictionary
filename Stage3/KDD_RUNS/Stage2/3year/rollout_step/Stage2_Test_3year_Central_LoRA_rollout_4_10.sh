#!/bin/bash

# GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
# export CUDA_VISIBLE_DEVICES=$GPU

umask 007


python /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /work/allenchou78/regrid_hrrr_central \
    --root_dir /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Stage2_Train_3year_Central_LoRA_rollout_4 \
    --test_checkpoint_path /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Stage2_Train_3year_Central_LoRA/Stage2_Train_3year_Central_LoRA_24.pth \
    --leadtime 6 \
    --rollout_step 4 \
    --lr 1e-4 \
    --batch_size 8 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path /work/allenchou78/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
    --codebook_size 4096 \
    --lambda_rd_init 0.9 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --zone central \
    --train_dataset_years 2021 2022 2023 \
    --val_dataset_years 2024 \
    --test_dataset_years 2024 \
    --num_workers 12 \
    --multiresolution None \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0

python /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /work/allenchou78/regrid_hrrr_central \
    --root_dir /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Stage2_Train_3year_Central_LoRA_rollout_10 \
    --test_checkpoint_path /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Stage2_Train_3year_Central_LoRA/Stage2_Train_3year_Central_LoRA_24.pth \
    --leadtime 6 \
    --rollout_step 10 \
    --lr 1e-4 \
    --batch_size 8 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path /work/allenchou78/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
    --codebook_size 4096 \
    --lambda_rd_init 0.9 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --zone central \
    --train_dataset_years 2021 2022 2023 \
    --val_dataset_years 2024 \
    --test_dataset_years 2024 \
    --num_workers 12 \
    --multiresolution None \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0


# --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \