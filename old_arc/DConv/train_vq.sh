#!/bin/bash
ROOT_DIR="/scratch1/13level_local"
EPOCHS=10
NUM_WORKERS=8
SCHEDULER_TYPE="cosine_warmup"
CODEBOOK_SIZE=256
FILE_PREFIX="VQ-256random-4mon-dconv"

# GPU
export CUDA_VISIBLE_DEVICES=0

# avoid competing with DataLoader
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# lower glibc memory arena
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=65536

# TF32
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=65536
export TORCH_CUDNN_V8_API_ENABLED=1

python AuroraVQDConv_trainer.py \
    --mode train \
    --root_dir "$ROOT_DIR" \
    --leadtime 6 \
    --rollout_step 1 \
    --file_prefix "$FILE_PREFIX" \
    --train_split train \
    --epochs $EPOCHS \
    --lr 1e-4 \
    --batch_size 1 \
    --num_workers $NUM_WORKERS \
    --scheduler_type $SCHEDULER_TYPE \
    --codebook_size $CODEBOOK_SIZE \
    --r 128 \
    --lora_alpha 256 \
    --peft_method lora \
    --lora_checkpoint_path /scratch2/cks/codebook/Era5_baseline-lora2021.pth \
    --codebook_path /scratch2/cks/codebook/SoftVQ-256random-4mon_1.pth \