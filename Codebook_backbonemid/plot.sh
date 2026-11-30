#!/bin/bash

variables=(10u 2t t_850 z_500)

for month in $(seq 1 1); do
    # printf: 1 -> 01, 9 -> 09, 10 -> 10
    formatted_day=$(printf "%02d" $day)
    formatted_month=$(printf "%02d" $month)

    # combine: 2023010100, 2023010200, ...
    date_str="2023${formatted_month}1512"
    echo "Running inference for date: ${date_str}"

    for var in "${variables[@]}"; do
        python plot_codebook.py \
            --root_dir /scratch3/13level_global \
            --output_dir /scratch2/out \
            --leadtime 6 \
            --steps 1 \
            --date "${date_str}" \
            --variable $var \
            --codebook_size 64 \
            --kmeans_path /scratch2/Codebook_encoder/kmeans_2021-1month/encoder_output_64_2021-1month.npy \
            --lora_path /scratch2/Era5-LoRA-Global-Baseline-2021-batch16.pth \
            # --checkpoint_path /scratch2/Codebook_encoder/Noalign-encoder-64K-12mon_12.pth \


    done
done