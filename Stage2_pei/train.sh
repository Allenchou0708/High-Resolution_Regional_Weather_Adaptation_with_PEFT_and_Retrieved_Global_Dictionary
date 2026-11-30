#!/bin/bash

ROOT_DIR="/scratch1/era5_data/13level_local"
EPOCHS=30
NUM_WORKERS=8
SCHEDULER_TYPE="cosine_warmup"
LR=5e-4
BATCH_SIZE=16
CODEBOOK_PATH="/scratch1/Codebook-4096Kmeans-1922_1.pth"
LORA_CHECKPOINT_PATH="/scratch1/checkpoints/baseline/Era5-LoRA-Local-Baseline-2023-batch16.pth"

for CODEBOOK_SIZE in 4096; do
    FILE_PREFIX="S2-Noalign-${CODEBOOK_SIZE}K-1922"
    python Encoder_Backboneout.py \
        --mode train \
        --root_dir "$ROOT_DIR" \
        --leadtime 6 \
        --rollout_step 1 \
        --file_prefix "$FILE_PREFIX" \
        --train_split train \
        --epochs $EPOCHS \
        --lr $LR \
        --batch_size $BATCH_SIZE \
        --num_workers $NUM_WORKERS \
        --scheduler_type $SCHEDULER_TYPE \
        --codebook_size $CODEBOOK_SIZE \
        --r 128 \
        --lora_alpha 256 \
        --peft_method lora \
        --codebook_path "$CODEBOOK_PATH" \
        --lora_checkpoint_path "$LORA_CHECKPOINT_PATH" \
        --lambda_rd_init 0.8

done