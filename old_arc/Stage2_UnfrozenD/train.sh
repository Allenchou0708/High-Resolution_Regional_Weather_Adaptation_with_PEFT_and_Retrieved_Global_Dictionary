#!/bin/bash

ROOT_DIR="/work/peiheng0329/era5_13level_local"
EPOCHS=50
NUM_WORKERS=12
SCHEDULER_TYPE="cosine_warmup"
LR=5e-3
BATCH_SIZE=16
CODEBOOK_PATH="/work/peiheng0329/Encoder_BackboneOut/Noalign-encoder-64K-12mon_13.pth"
LORA_CHECKPOINT_PATH="/work/peiheng0329/dictionary/Era5-LoRA-Local-Baseline-2021-batch16_5.pth"

for CODEBOOK_SIZE in 64; do
    FILE_PREFIX="S2-Noalign-encoder-${CODEBOOK_SIZE}K-lr5e3-12mon"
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