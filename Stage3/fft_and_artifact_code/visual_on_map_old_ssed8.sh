# python visual_on_map.py \
#     --dataset era5 \
#     --model_name divergence_model \
#     --checkpoint_num 49 \
#     --leadtime 6 \
#     --step 1 \
#     --date 2022060112


python visual_on_map_old.py \
    --dataset hrrr \
    --model_name fft_samescale_ed \
    --checkpoint_num "8" \
    --leadtime 6 \
    --step 1 \
    --date 2022010112 \
    --lora_finetune \
    --patch_size 4 \
    --aurora_model small
