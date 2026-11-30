#!/bin/bash

# GPU Memory optimization
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64,expandable_segments:True"
export CUDA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_CUDNN_V8_API_ENABLED=1
export CUDA_VISIBLE_DEVICES=0

for epoch in $(seq 16 1 18); do
    echo "running checkpoint ${epoch}"

    python BackbonemidVQ_trainer.py \
        --mode testing \
        --root_dir /scratch3/13level_global \
        --num_workers 8 \
        --codebook_size 4096 \
        --softvq_tau 0.05 \
        --checkpoint_path /scratch2/Codebook_encoder/Noalign-encoder-4096K-1mon_${epoch}.pth

done