#!/bin/bash

ROOT_DIR="/work/peiheng0329/era5_13level_global"

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TORCH_CUDNN_V8_API_ENABLED=1

for CODEBOOK_SIZE in 4096; do
    FILE_PREFIX="NoalignPQ-${CODEBOOK_SIZE}K-1month"

    echo "CODEBOOK_SIZE=${CODEBOOK_SIZE}, FILE_PREFIX=${FILE_PREFIX}"
    python EncoderPQ_trainer.py \
        --mode train \
        --root_dir "$ROOT_DIR" \
        --file_prefix "$FILE_PREFIX" \
        --train_split train \
        --epochs 10 \
        --num_workers 12 \
        --scheduler_type cosine_warmup \
        --warmup_ratio 0.1 \
        --codebook_size $CODEBOOK_SIZE \
        --lr_codebook 1e-4 \
        --reco_weight 5.0 \
        --softvq_entropy_weight 1.5 \
        --softvq_tau 0.3 \
        --kmeans_path /work/peiheng0329/kmeans/kmeans-2021-1month/encoder_output_4096_2021-1month.npy \

done