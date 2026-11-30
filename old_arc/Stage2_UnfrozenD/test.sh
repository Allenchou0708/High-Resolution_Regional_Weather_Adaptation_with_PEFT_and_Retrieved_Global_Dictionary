#!/bin/bash

ROOT_DIR="/scratch1/13level_local"
EPOCHS=30
CODEBOOK_SIZE=4096
CODEBOOK_PATH="/scratch2/experiment/S2-4096-1mon/Noalign-4096K-1month_12.pth"

for epoch in $(seq 1 1 $EPOCHS); do
    python Encoder_Backboneout.py \
        --mode testing \
        --root_dir "$ROOT_DIR" \
        --leadtime 6 \
        --rollout_step 1 \
        --codebook_size $CODEBOOK_SIZE \
        --codebook_path "$CODEBOOK_PATH" \
        --checkpoint_path /scratch2/experiment/S2-4096-Unfrozen-1mon/S2-Noalign-4096K-UnfrozenD-1mon_${epoch}.pth

done

        # --r 128 \
        # --lora_alpha 256 \
        # --peft_method lora \
        # --lora_checkpoint_path