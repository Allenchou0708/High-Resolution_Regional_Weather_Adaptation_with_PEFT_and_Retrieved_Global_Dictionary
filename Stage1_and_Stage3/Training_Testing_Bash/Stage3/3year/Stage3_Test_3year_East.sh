#!/bin/bash

GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
export CUDA_VISIBLE_DEVICES=$GPU

# ntu
python /scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Encoder_Backboneout.py \
    --mode testing \
    --test_checkpoint_path /scratch3/users/ylchou109/KDD_Best_MODELS/Stage3/3_year/East/Stage3_Train_3year_East_27.pth \
    --log_flag \
    --count_params \
    --freeze_aurora \
    --data_dir /scratch3/users/ylchou109/regrid_hrrr_east \
    --root_dir /scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3 \
    --file_prefix Stage3_Train_3year_East \
    --leadtime 6 \
    --rollout_step 1 \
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
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16"\
    --zone east \
    --train_dataset_years 2021 2022 2023 \
    --val_dataset_years 2024 \
    --test_dataset_years 2024 \
    --num_workers 4 \
    --multiresolution Half_Quarter \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0 \
