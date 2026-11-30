#!/bin/bash
GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0

export CUDA_VISIBLE_DEVICES=$GPU

python hrrr_trainer.py \
    --model_name baseline \
    --use_month \
    --no_testing \
    --mode lora_finetune \
    --batch_size 1 \

#--dev