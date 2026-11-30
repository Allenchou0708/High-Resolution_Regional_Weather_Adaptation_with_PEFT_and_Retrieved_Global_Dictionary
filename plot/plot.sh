#!/bin/bash

# variables=(t_850 z_500)
variables=(10u 2t t_850 z_500)

for month in $(seq 1 1); do
    # printf: 1 -> 01, 9 -> 09, 10 -> 10
    formatted_day=$(printf "%02d" $day)
    formatted_month=$(printf "%02d" $month)

    # combine: 2023010100, 2023010200, ...
    date_str="2023${formatted_month}1512"
    echo "Running inference for date: ${date_str}"

    for var in "${variables[@]}"; do
        python plot_vq.py \
            --root_dir /scratch1/era5_data/13level_local \
            --output_dir /scratch1/out \
            --leadtime 6 \
            --steps 1 \
            --date "${date_str}" \
            --variable $var \
            --checkpoint_path /scratch1/SoftVQ-4096-12mon-2021BackboneOut_test_23.pth \
            --codebook_path /scratch1/SoftVQ-4096K-12mon_23.pth \
            --codebook_size 4096

        # python plot_era5.py \
        #     --root_dir /scratch1/era5_data/13level_local \
        #     --output_dir /scratch1/out \
        #     --leadtime 6 \
        #     --steps 1 \
        #     --checkpoint_path /scratch1/checkpoints/Dconv/VQ-64K-4mon-dconv_5.pth \
        #     --date "${date_str}" \
        #     --variable $var \
        #     --model_type lora

    # python plot_embedding.py \
    #     --root_dir /scratch1/era5_data/13level_global \
    #     --output_dir /scratch1/out \
    #     --leadtime 6 \
    #     --steps 1 \
    #     --date "${date_str}" \
    #     --region_bounds 5 40 100 145 \
    #     --similarity cosine \
    #     --mode average

    done
done

echo "All dates processed."
# Taiwan: region_bounds 22.25 25 120 121.75
# East Asia: region_bounds 5 40 100 145