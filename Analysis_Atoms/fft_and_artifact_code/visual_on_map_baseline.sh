#!/bin/bash
GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0

export CUDA_VISIBLE_DEVICES=$GPU

# python visual_on_map.py \
#     --dataset era5 \
#     --model_name divergence_model \
#     --checkpoint_num 49 \
#     --leadtime 6 \
#     --step 1 \
#     --date 2022060112


python visual_on_map.py \
    --dataset hrrr \
    --model_name baseline \
    --checkpoint_num "24" \
    --leadtime 6 \
    --step 1 \
    --date 2022010112 \
    --lora_finetune \
    --use_month 
    