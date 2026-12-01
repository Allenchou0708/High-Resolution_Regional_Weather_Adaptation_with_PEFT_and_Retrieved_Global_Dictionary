#!/bin/bash
# SoftVQ codebook training (Stage1) — regional ERA5 crop (taiwan / east / central / west).
# Usage: bash train.sh [GPU_ID] [REGION]
#   REGION: taiwan | east | central | west | global
#
# Boxes match plot/plot.sh (ERA5 lon 0–360):
#   taiwan   lat[19, 28]       lon[116, 126]
#   west     lat[43.60, 50.01] lon[236.50, 249.55]
#   central  lat[37.23, 43.65] lon[249.52, 262.57]
#   east     lat[37.23, 43.65] lon[275.53, 288.52]

GPU=${1:-0}
REGION=${2:-central}
export CUDA_VISIBLE_DEVICES=$GPU

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-/scratch3/users/ylchou109/era5_data/13level_global}"
LORA_CKPT="${LORA_CKPT:-/scratch3/users/ylchou109/Pei_heng_weight/new_official_aurora/Era5-LoRA-2021-2023_9.pth}"
CODEBOOK_DIR="${SCRIPT_DIR}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TORCH_CUDNN_V8_API_ENABLED=1

CODEBOOK_SIZE=4096
ERA5_DATASET=5year   # month | 1year | 5year
# t_reg tag written by kmeans.py for 5year
T_REG="2019-2023"
SIZE_TAG="small"
LORA_TAG="Era5-LoRA-2021-2023_9"

REGION_ARGS=()
case "${REGION}" in
  taiwan|east|central|west)
    REGION_ARGS=(--region "${REGION}")
    FILE_PREFIX="LoRA-SoftVQ-${CODEBOOK_SIZE}K-${ERA5_DATASET}_${REGION}"
    KMEANS_NPZ="${KMEANS_NPZ:-${ROOT_DIR}/kmeans_${T_REG}_${REGION}_${SIZE_TAG}/encoder_kmeans_${CODEBOOK_SIZE}_${T_REG}_${REGION}_${SIZE_TAG}_${LORA_TAG}.npz}"
    # Fallback if kmeans was saved under CWD instead of ROOT_DIR:
    if [[ ! -f "${KMEANS_NPZ}" ]]; then
      ALT="kmeans_${T_REG}_${REGION}_${SIZE_TAG}/encoder_kmeans_${CODEBOOK_SIZE}_${T_REG}_${REGION}_${SIZE_TAG}_${LORA_TAG}.npz"
      if [[ -f "${ALT}" ]]; then
        KMEANS_NPZ="${ALT}"
      fi
    fi
    ;;
  global)
    FILE_PREFIX="LoRA-SoftVQ-${CODEBOOK_SIZE}K-${ERA5_DATASET}"
    KMEANS_NPZ="${KMEANS_NPZ:-${ROOT_DIR}/kmeans_${T_REG}_${SIZE_TAG}/encoder_kmeans_${CODEBOOK_SIZE}_${T_REG}_${SIZE_TAG}_${LORA_TAG}.npz}"
    ;;
  *)
    echo "REGION must be taiwan|east|central|west|global, got: ${REGION}" >&2
    exit 1
    ;;
esac

echo "CODEBOOK_SIZE=${CODEBOOK_SIZE}, FILE_PREFIX=${FILE_PREFIX}, REGION=${REGION}"
echo "KMEANS_NPZ=${KMEANS_NPZ}"
python "${CODEBOOK_DIR}/EncoderVQ_trainer.py" \
    --mode train \
    --root_dir "$ROOT_DIR" \
    --file_prefix "$FILE_PREFIX" \
    --train_split train \
    --era5_dataset "$ERA5_DATASET" \
    "${REGION_ARGS[@]}" \
    --epochs 1 \
    --num_workers 12 \
    --scheduler_type constant \
    --codebook_size "$CODEBOOK_SIZE" \
    --lr_codebook 2e-5 \
    --weight_decay_codebook 1e-5 \
    --reco_weight 0.03 \
    --softvq_tau 0.85 \
    --softvq_entropy_weight 600 \
    --dead_code_steps 25000 \
    --enable_dynamic_weights false \
    --kmeans_path "$KMEANS_NPZ" \
    --lora_checkpoint_path "$LORA_CKPT" \
    --lora_peft_method lora \
    --r 128 \
    --lora_alpha 256 \
    --enable_recall_eval true \
    --recall_max_ref 16384 \
    --recall_max_query 4096 \
    --recall_max_batches 30 \
    --recall_seeds 20260508 \
    --recall_ref_ratio 0.8 \
    --rag_min_perplexity 800 \
    --rag_min_coverage 0.90 \
    --recall_early_stop_patience 1 \
    --enable_rag_early_stop true \
    --step_eval_interval 1000 \
    --metric_log_interval 100 \
    --perplexity_stop_window 50

echo "[Done] Training finished: $FILE_PREFIX"
echo "[RAG] Best checkpoint (if any): ${ROOT_DIR}/weights/${FILE_PREFIX}_best_rag.pth"
