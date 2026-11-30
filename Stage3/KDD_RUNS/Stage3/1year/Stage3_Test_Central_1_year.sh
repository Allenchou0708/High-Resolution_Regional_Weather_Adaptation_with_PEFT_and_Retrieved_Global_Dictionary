# nano5
python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_aurora \
    --data_dir /home/aimlab/ylchou109/KDD_TEST_DATA/regrid_hrrr_central \
    --root_dir /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Stage3_Test_Central_1_year \
    --leadtime 6 \
    --rollout_step 1 \
    --lr 2e-4 \
    --batch_size 3 \
    --epochs 40 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.13 \
    --codebook_path /home/aimlab/ylchou109/Pei_heng_weight/codebook/Codebook-4096Kmeans-1922_1_4year.pth \
    --codebook_size 4096 \
    --test_checkpoint_path /home/aimlab/ylchou109/KDD_BEST_MODE/20260201/Train_Central_Usa_1_16_24.pth \
    --lambda_rd_init 0.9 \
    --use_zvq_project_layer \
    --zvq_project_layer_lr 2e-4 \
    --alpha_entropy 0.0001 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16" \
    --num_workers 12 \
    --multiresolution None \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0 \
    --used_entropy "entropy" \
    --zone central \


# --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \
