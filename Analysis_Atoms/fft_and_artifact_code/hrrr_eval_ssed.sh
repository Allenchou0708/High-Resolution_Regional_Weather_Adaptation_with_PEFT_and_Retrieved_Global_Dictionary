#!/bin/bash
GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0

export CUDA_VISIBLE_DEVICES=$GPU

python hrrr_trainer.py \
    --model_name fft_samescale_ed \
    --use_month \
    --only_testing \
    --mode lora_finetune \
    --aurora_model small \
    --batch_size 1 \
    --patch_size 4 \
    --selected_checkpoint_num "8" \
    # --dev

#--dev