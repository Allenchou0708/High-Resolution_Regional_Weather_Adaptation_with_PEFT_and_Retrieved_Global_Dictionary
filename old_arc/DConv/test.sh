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

# Testing parameters
ROOT_DIR="/scratch1/13level_local"
CODEBOOK_SIZE=16384
CODEBOOK_PATH="/scratch2/16384-SoftVQ/SoftVQ-16384K-0.07-12mon_8.pth"

for epoch in $(seq 20 1 28); do
    echo "Testing checkpoint epoch ${epoch}"
    python AuroraSoftVQDConv_trainer.py \
        --mode testing \
        --root_dir "$ROOT_DIR" \
        --leadtime 6 \
        --rollout_step 1 \
        --codebook_size $CODEBOOK_SIZE \
        --peft_method lora \
        --r 128 \
        --lora_alpha 256 \
        --codebook_path "$CODEBOOK_PATH" \
        --checkpoint_path /scratch2/16384-SoftVQ/DConv/SoftVQ-16384K-12mon-dconv_${epoch}.pth
done