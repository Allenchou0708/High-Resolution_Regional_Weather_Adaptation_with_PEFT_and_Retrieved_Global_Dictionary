# python visual_on_map.py \
#     --dataset era5 \
#     --model_name divergence_model \
#     --checkpoint_num 49 \
#     --leadtime 6 \
#     --step 1 \
#     --date 2022060112


python visual_on_map_old.py \
    --dataset hrrr \
    --aurora_model small \
    --model_name fft_zero_shot \
    --checkpoint_num "8" \
    --leadtime 6 \
    --step 1 \
    --date 2022010112 \
    --patch_size 4 \
    --zero_shot
    
