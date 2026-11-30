#!/bin/bash

ROOT_DIR="/scratch1/era5_data/13level_local"
EPOCHS=30
CODEBOOK_SIZE=4096
CODEBOOK_PATH="/scratch2/4096-SoftVQ/stage1-1mon/Noalign-4096K-1e3-reco5-entro15-tau025-commit025_7.pth"

for epoch in $(seq 1 1 $EPOCHS); do
    python Encoder_Backboneout.py \
        --mode testing \
        --root_dir "$ROOT_DIR" \
        --leadtime 6 \
        --rollout_step 1 \
        --codebook_size $CODEBOOK_SIZE \
        --codebook_path "$CODEBOOK_PATH" \
        --checkpoint_path /scratch1/era5_data/13level_local/weights/S2-Noalign-4096K-1922_${epoch}.pth

done

        # --r 128 \
        # --lora_alpha 256 \
        # --peft_method lora \
        # --lora_checkpoint_path