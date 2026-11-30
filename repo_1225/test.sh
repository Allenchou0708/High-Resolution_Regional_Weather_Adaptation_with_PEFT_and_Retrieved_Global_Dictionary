# !/bin/bash
# only test

for epoch in $(seq 1 1 1); do
    echo "running checkpoint ${epoch}"
# for leadtime in 1 3 6 24; do
#     echo "running test with leadtime ${leadtime}"

    python Aurora_trainer.py \
        --mode only_test \
        --root_dir /scratch1/era5_data/13level_local \
        --leadtime 6 \
        --rollout_step 1 \
        --batch_size 1 \
        --num_workers 8 \

done

        # --r 128 \
        # --lora_alpha 256 \
        # --peft_method lora \
        # --use_regional_crop \
        # --regional_lat_start 5.0 \
        # --regional_lat_end 40.0 \
        # --regional_lon_start 100.0 \
        # --regional_lon_end 145.0

# Taiwan: region_bounds 22.25 25 120 121.75
# East Asia: region_bounds 5 40 100 145