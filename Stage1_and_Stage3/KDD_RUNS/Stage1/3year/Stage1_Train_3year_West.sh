#!/bin/bash
# Stage 1 three-year West training.  The West dataset directory is expected
# to be created at /scratch3/users/ylchou109/regrid_hrrr_west.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-/scratch3/users/ylchou109/regrid_hrrr_west}"
CODEBOOK_PATH="${CODEBOOK_PATH:-/scratch3/users/ylchou109/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth}"

"${PYTHON_BIN}" "${STAGE_ROOT}/Encoder_Backboneout.py" \
    --mode train \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir "${DATA_DIR}" \
    --root_dir "${STAGE_ROOT}" \
    --file_prefix Stage1_Train_3year_West \
    --leadtime 6 \
    --rollout_step 1 \
    --lr 1e-4 \
    --batch_size 8 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path "${CODEBOOK_PATH}" \
    --codebook_size 4096 \
    --lambda_rd_init 0.9 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --zone west \
    --train_dataset_years 2021 2022 2023 \
    --val_dataset_years 2024 \
    --test_dataset_years 2024 \
    --num_workers 12 \
    --multiresolution Half_Quarter \
    --alpha_1_2 0.005 \
    --alpha_1_4 0.005 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0
