#!/bin/bash

GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
export CUDA_VISIBLE_DEVICES=$GPU

# 89
# for i in {20..20}; do
#     nohup python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/Encoder_Backboneout.py \
#         --mode testing \
#         --logging_mode test_in_file \
#         --log_flag \
#         --count_params \
#         --freeze_stage2 \
#         --data_dir /scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data/ \
#         --root_dir /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2 \
#         --test_checkpoint_path "/scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/weights/hrrr_regrid/Div_Baseline/Div_Baseline_${i}.pth"\
#         --file_prefix Div_Baseline \
#         --leadtime 6 \
#         --rollout_step 1 \
#         --lr 1e-4 \
#         --batch_size 3 \
#         --epochs 30 \
#         --weight_decay 5e-2 \
#         --r 128 \
#         --lora_alpha 256 \
#         --scheduler_type cosine_warmup \
#         --warmup_ratio 0.1 \
#         --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#         --codebook_size 64 \
#         --lambda_rd_init 0.8 \
#         --peft_method lora_slight \
#         --finetune_mode lora_finetune \
#         --aurora_model small \
#         --patch_size 4 \
#         --dataset hrrr_regrid \
#         --crop_mode "1/16"\
#         --use_month \
#         --num_workers 4 \
#         --multiresolution None \
#         --alpha_1_2 0.0 \
#         --alpha_1_4 0.0 \
#         --divergence_mode horizontal \
#         --div_channel_start 5 \
#         --div_channel_end 13 \
#         --alpha_divergence 1e2 \
#     > "/scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/divergence/nohup_test_div_baseline_${i}.txt" 2>&1
# done

# 108
python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/Encoder_Backboneout.py \
    --mode testing \
    --logging_mode test_in_file \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /scratch3/allenchou78/test_hrrr_regrid_nc \
    --root_dir /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2 \
    --test_checkpoint_path "/scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/weights/hrrr_regrid/Div_Baseline/Div_Baseline_23.pth"\
    --file_prefix Div_Baseline \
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
    --codebook_path /scratch3/allenchou78/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
    --codebook_size 64 \
    --lambda_rd_init 0.8 \
    --peft_method lora_slight \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16"\
    --use_month \
    --num_workers 4 \
    --multiresolution None \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel_start 0 \
    --div_channel_end 13 \
    --alpha_divergence 0.0 \

# --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \