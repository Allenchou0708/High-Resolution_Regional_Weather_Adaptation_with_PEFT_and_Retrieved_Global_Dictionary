#!/bin/bash
GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0

export CUDA_VISIBLE_DEVICES=$GPU

python hrrr_trainer.py \
    --model_name fft_samescale_d \
    --use_month \
    --no_testing \
    --mode samescale_d \
    --aurora_model small \
    --batch_size 1 \
    --patch_size 4 \
    # --dev

#--dev