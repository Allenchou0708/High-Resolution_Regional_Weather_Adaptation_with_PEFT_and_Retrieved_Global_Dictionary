#!/bin/bash

# GPU Memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64,expandable_segments:True"
export CUDA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDA_VISIBLE_DEVICES="${1:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-/scratch3/users/ylchou109/era5_data/13level_global}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/scratch3/users/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-4096K-12mon_12.pth}"

echo "[test] checkpoint=${CHECKPOINT_PATH}"
python "${SCRIPT_DIR}/EncoderVQ_trainer.py" \
    --mode testing \
    --root_dir "${ROOT_DIR}" \
    --num_workers 8 \
    --codebook_size 4096 \
    --softvq_tau 0.05 \
    --checkpoint_path "${CHECKPOINT_PATH}"

echo "[Done] Testing finished"
