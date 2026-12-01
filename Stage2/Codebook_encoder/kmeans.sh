#!/bin/bash
# Encoder k-means init for SoftVQ codebook — regional ERA5 crop.
# Usage: bash kmeans.sh [GPU_ID] [REGION]
#   REGION: taiwan | east | central | west | global
#
# Boxes match plot/plot.sh / train.sh (ERA5 lon 0–360):
#   taiwan   lat[19, 28]       lon[116, 126]
#   west     lat[43.60, 50.01] lon[236.50, 249.55]
#   central  lat[37.23, 43.65] lon[249.52, 262.57]
#   east     lat[37.23, 43.65] lon[275.53, 288.52]
#
# Output NPZ (regional):
#   encoder_kmeans_{K}_{T_REG}_{REGION}_{size}_{lora_tag}.npz
# Output NPZ (global):
#   encoder_kmeans_{K}_{T_REG}_{size}_{lora_tag}.npz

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

K_LIST="${K_LIST:-4096}"
ERA5_DATASET="${ERA5_DATASET:-5year}"   # month | 1year | 5year
PASSES="${PASSES:-20}"
NUM_WORKERS="${NUM_WORKERS:-24}"

REGION_ARGS=()
case "${REGION}" in
  taiwan|east|central|west)
    REGION_ARGS=(--region "${REGION}")
    ;;
  global)
    ;;
  *)
    echo "REGION must be taiwan|east|central|west|global, got: ${REGION}" >&2
    exit 1
    ;;
esac

echo "[kmeans] GPU=${GPU} REGION=${REGION} ERA5_DATASET=${ERA5_DATASET} K_LIST=${K_LIST}"
# Default output under ROOT_DIR so train.sh can find the NPZ
T_REG_DEFAULT="2019-2023"
case "${ERA5_DATASET}" in
  month) T_REG_DEFAULT="202201" ;;
  1year) T_REG_DEFAULT="2023" ;;
  5year) T_REG_DEFAULT="2019-2023" ;;
esac
SIZE_TAG="small"
if [[ "${REGION}" == "global" ]]; then
  OUT_DIR="${OUT_DIR:-${ROOT_DIR}/kmeans_${T_REG_DEFAULT}_${SIZE_TAG}}"
else
  OUT_DIR="${OUT_DIR:-${ROOT_DIR}/kmeans_${T_REG_DEFAULT}_${REGION}_${SIZE_TAG}}"
fi

python "${CODEBOOK_DIR}/kmeans.py" \
    --root_dir "${ROOT_DIR}" \
    --output_dir "${OUT_DIR}" \
    --train_split train \
    --era5_dataset "${ERA5_DATASET}" \
    "${REGION_ARGS[@]}" \
    --k_list "${K_LIST}" \
    --passes "${PASSES}" \
    --num_workers "${NUM_WORKERS}" \
    --lora_checkpoint_path "${LORA_CKPT}" \
    --lora_peft_method lora_full_dec \
    --r 128 \
    --lora_alpha 256

echo "[Done] Regional/global k-means finished for REGION=${REGION}"
echo "[NPZ] ${OUT_DIR}/"
