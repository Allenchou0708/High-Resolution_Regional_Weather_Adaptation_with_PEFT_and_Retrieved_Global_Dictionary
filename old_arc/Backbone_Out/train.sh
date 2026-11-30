#!/bin/bash

# Clear any existing CUDA environment variables to avoid conflicts
unset CUDA_VISIBLE_DEVICES
unset CUDA_DEVICE_ORDER
unset CUDA_CACHE_DISABLE
unset CUDA_LAUNCH_BLOCKING

# Set clean CUDA environment
export CUDA_VISIBLE_DEVICES=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Training parameters
ROOT_DIR="/work/peiheng0329/era5_13level_local"
EPOCHS=30
NUM_WORKERS=12
SCHEDULER_TYPE="cosine_warmup"
CODEBOOK_SIZE=4096
CODEBOOK_PATH="/work/peiheng0329/dictionary/SoftVQ/SoftVQ-4096K-12mon_12.pth"
FILE_PREFIX="SoftVQ-${CODEBOOK_SIZE}-12mon-2021-0.5-BackboneOut"
LORA_CHECKPOINT_PATH="/work/peiheng0329/dictionary/Era5-LoRA-Local-Baseline-2021-batch16_13.pth"

# Threading and memory optimization
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=65536

# TF32 optimization
export TORCH_CUDNN_V8_API_ENABLED=1

python BackboneOut_trainer.py \
    --mode train \
    --root_dir "$ROOT_DIR" \
    --leadtime 6 \
    --rollout_step 1 \
    --file_prefix "$FILE_PREFIX" \
    --train_split train \
    --epochs $EPOCHS \
    --lr 2e-4 \
    --batch_size 32 \
    --num_workers $NUM_WORKERS \
    --scheduler_type $SCHEDULER_TYPE \
    --codebook_size $CODEBOOK_SIZE \
    --r 128 \
    --lora_alpha 256 \
    --peft_method lora \
    --codebook_path "$CODEBOOK_PATH" \
    --lora_checkpoint_path "$LORA_CHECKPOINT_PATH" \
    --lambda_rd_init 0.5