#!/bin/bash

GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
export CUDA_VISIBLE_DEVICES=$GPU


# nano5
# python /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
#     --mode testing \
#     --log_flag \
#     --count_params \
#     --freeze_aurora \
#     --data_dir /work/allenchou78/regrid_hrrr_central \
#     --root_dir /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
#     --file_prefix Stage3_Test_3year_Central \
#     --leadtime 6 \
#     --rollout_step 1 \
#     --lr 1e-4 \
#     --batch_size 8 \
#     --epochs 30 \
#     --weight_decay 5e-2 \
#     --r 128 \
#     --lora_alpha 256 \
#     --scheduler_type cosine_warmup \
#     --warmup_ratio 0.1 \
#     --codebook_path /work/allenchou78/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
#     --codebook_size 4096 \
#     --lambda_rd_init 0.9 \
#     --use_zvq_project_layer \
#     --zvq_project_layer_lr 1e-4 \
#     --used_entropy entropy \
#     --alpha_entropy 0.0001 \
#     --peft_method lora_updec \
#     --finetune_mode lora_finetune \
#     --test_checkpoint_path /work/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Stage3_Train_3year_Central/Stage3_Train_3year_Central_23.pth \
#     --aurora_model small \
#     --patch_size 4 \
#     --dataset hrrr_regrid \
#     --crop_mode "1/16"\
#     --zone central \
#     --train_dataset_years 2021 2022 2023 \
#     --val_dataset_years 2024 \
#     --test_dataset_years 2024 \
#     --num_workers 12 \
#     --multiresolution Half_Quarter \
#     --alpha_1_2 0.0 \
#     --alpha_1_4 0.0 \
#     --divergence_mode none \
#     --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
#     --alpha_divergence 0.0 \

# ntu
# rollout 4
python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
        --mode testing \
        --log_flag \
        --count_params \
        --freeze_aurora \
        --data_dir  /scratch4/users/hrrr/regrid_hrrr_east \
        --root_dir /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
        --file_prefix Stage3_Test_3year_East_rollout_4 \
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
        --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
        --codebook_size 4096 \
        --lambda_rd_init 0.9 \
        --use_zvq_project_layer \
        --zvq_project_layer_lr 1e-4 \
        --used_entropy entropy \
        --alpha_entropy 0.0001 \
        --peft_method lora_updec \
        --finetune_mode lora_finetune \
        --test_checkpoint_path /scratch3/users/ylchou109/KDD_Best_MODELS/Stage3/3_year/East/Stage3_Train_3year_East_27.pth \
        --aurora_model small \
        --patch_size 4 \
        --dataset hrrr_regrid \
        --crop_mode "1/16"\
        --zone east \
        --train_dataset_years 2023 \
        --val_dataset_years 2023 \
        --test_dataset_years 2024 \
        --num_workers 4 \
        --multiresolution Half_Quarter \
        --alpha_1_2 0.0 \
        --alpha_1_4 0.0 \
        --divergence_mode none \
        --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
        --alpha_divergence 0.0


# rollout 10
python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
        --mode testing \
        --log_flag \
        --count_params \
        --freeze_aurora \
        --data_dir  /scratch4/users/hrrr/regrid_hrrr_east \
        --root_dir /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
        --file_prefix Stage3_Test_3year_East_rollout_10 \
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
        --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
        --codebook_size 4096 \
        --lambda_rd_init 0.9 \
        --use_zvq_project_layer \
        --zvq_project_layer_lr 1e-4 \
        --used_entropy entropy \
        --alpha_entropy 0.0001 \
        --peft_method lora_updec \
        --finetune_mode lora_finetune \
        --test_checkpoint_path /scratch3/users/ylchou109/KDD_Best_MODELS/Stage3/3_year/East/Stage3_Train_3year_East_27.pth \
        --aurora_model small \
        --patch_size 4 \
        --dataset hrrr_regrid \
        --crop_mode "1/16"\
        --zone east \
        --train_dataset_years 2023 \
        --val_dataset_years 2023 \
        --test_dataset_years 2024 \
        --num_workers 4 \
        --multiresolution Half_Quarter \
        --alpha_1_2 0.0 \
        --alpha_1_4 0.0 \
        --divergence_mode none \
        --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
        --alpha_divergence 0.0






#89






#89
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
#     --mode train \
#     --log_flag \
#     --count_params \
#     --data_dir /scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data/ \
#     --root_dir /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
#     --file_prefix Global_64_fixld \
#     --leadtime 6 \
#     --rollout_step 1 \
#     --lr 1e-4 \
#     --batch_size 3 \
#     --epochs 30 \
#     --weight_decay 5e-2 \
#     --r 128 \
#     --lora_alpha 256 \
#     --scheduler_type cosine_warmup \
#     --warmup_ratio 0.1 \
#     --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#     --codebook_size 64 \
#     --lambda_rd_init 0.8 \
#     --peft_method lora_slight \
#     --finetune_mode lora_finetune \
#     --aurora_model small \
#     --patch_size 4 \
#     --dataset hrrr_regrid \
#     --crop_mode "1/16"\
#     --use_month \
#     --num_workers 4 \
#     --multiresolution Half_Quarter \
#     --alpha_1_2 0.005 \
#     --alpha_1_4 0.005 \
#     --divergence_mode horizontal \
#     --div_channel_start 5 \
#     --div_channel_end 13 \
#     --alpha_divergence 1e2 \






# # 108
# python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
#     --mode train \
#     --log_flag \
#     --count_params \
#     --freeze_Stage3 \
#     --data_dir /scratch3/allenchou78/test_hrrr_regrid_nc \
#     --root_dir /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
#     --file_prefix Div_Hdiv \
#     --leadtime 6 \
#     --rollout_step 1 \
#     --lr 1e-4 \
#     --batch_size 3 \
#     --epochs 30 \
#     --weight_decay 5e-2 \
#     --r 128 \
#     --lora_alpha 256 \
#     --scheduler_type cosine_warmup \
#     --warmup_ratio 0.1 \
#     --codebook_path /scratch3/allenchou78/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#     --codebook_size 64 \
#     --lambda_rd_init 0.8 \
#     --peft_method lora_strdec \
#     --finetune_mode samescale_d \
#     --aurora_model small \
#     --patch_size 4 \
#     --dataset hrrr_regrid \
#     --crop_mode "1/16"\
#     --use_month \
#     --num_workers 8 \
#     --multiresolution None \
#     --alpha_1_2 0.0 \
#     --alpha_1_4 0.0 \
#     --divergence_mode horizontal \
#     --alpha_divergence 8e4


# --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \