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
CODEBOOK_SIZE=4096
CODEBOOK_PATH="/scratch2/4096-SoftVQ-12mon/SoftVQ-4096K-0.07-12mon_9.pth"

for epoch in $(seq 23 1 30); do
    echo "Testing checkpoint epoch ${epoch}"
    python Residual_trainer.py \
        --mode testing \
        --root_dir "$ROOT_DIR" \
        --leadtime 6 \
        --rollout_step 1 \
        --codebook_size $CODEBOOK_SIZE \
        --peft_method lora \
        --r 128 \
        --lora_alpha 256 \
        --codebook_path "$CODEBOOK_PATH" \
        --checkpoint_path /scratch2/4096-SoftVQ-12mon/DConv_residual/SoftVQ-4096K-12mon-2021residual_${epoch}.pth \
        --train_lora_with_rd
done