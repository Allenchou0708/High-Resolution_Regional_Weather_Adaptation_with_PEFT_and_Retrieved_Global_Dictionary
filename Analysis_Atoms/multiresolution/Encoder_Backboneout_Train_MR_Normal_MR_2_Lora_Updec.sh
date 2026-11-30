#!/bin/bash

GPU=${1:-0}  # 如果使用者沒給參數，就用 GPU 0
export CUDA_VISIBLE_DEVICES=$GPU

# ntu
python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
    --mode testing \
    --log_flag \
    --count_params \
    --freeze_aurora \
    --data_dir /home/aimlab/ylchou109/regrid_hrrr_nc_check \
    --root_dir /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
    --file_prefix Global_4096_12mon_fixld_projection \
    --leadtime 6 \
    --rollout_step 1 \
    --lr 1e-4 \
    --batch_size 3 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path /home/aimlab/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-4096K-12mon_12.pth \
    --codebook_size 4096 \
    --lambda_rd_init 0.8 \
    --use_zvq_project_layer \
    --zvq_project_layer_lr 1e-4 \
    --peft_method lora_updec \
    --finetune_mode lora_finetune \
    --test_checkpoint_path /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/weights/hrrr_regrid/Global_4096_12mon_fixld_projection/Global_4096_12mon_fixld_projection_10.pth \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16"\
    --use_month \
    --num_workers 4 \
    --multiresolution None \
    --alpha_1_2 0.0 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel 0 1 2 3 4 5 6 7 8 9 10 11 12 \
    --alpha_divergence 0.0 \



#89
# python /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
#     --mode train \
#     --log_flag \
#     --count_params \
#     --data_dir /scratch4/users/yl_hrrr/2021/202101/scratch3/regrid_hrrr_data/ \
#     --root_dir /scratch3/users/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
#     --file_prefix Global_64_fixld \
#     --leadtime 6 \
#     --rollout_step 1 \
#     --lr 1e-4 \
#     --batch_size 3 \
#     --epochs 30 \
#     --weight_decay 5e-2 \
#     --r 128 \
#     --lora_alpha 256 \
#     --scheduler_type cosine_warmup \
#     --warmup_ratio 0.1 \
#     --codebook_path /scratch3/users/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#     --codebook_size 64 \
#     --lambda_rd_init 0.8 \
#     --peft_method lora_slight \
#     --finetune_mode lora_finetune \
#     --aurora_model small \
#     --patch_size 4 \
#     --dataset hrrr_regrid \
#     --crop_mode "1/16"\
#     --use_month \
#     --num_workers 4 \
#     --multiresolution Half_Quarter \
#     --alpha_1_2 0.005 \
#     --alpha_1_4 0.005 \
#     --divergence_mode horizontal \
#     --div_channel_start 5 \
#     --div_channel_end 13 \
#     --alpha_divergence 1e2 \

<<<<<<<< HEAD:Analysis_Atoms/multiresolution/Encoder_Backboneout_Train_MR_Normal_MR_2_Lora_Updec.sh
# 108
python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2/Encoder_Backboneout.py \
    --mode train \
    --log_flag \
    --count_params \
    --freeze_stage2 \
    --data_dir /scratch3/allenchou78/test_hrrr_regrid_nc \
    --root_dir /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage2 \
    --file_prefix MR_Normal_MR_2_Lora_Updec \
    --leadtime 6 \
    --rollout_step 1 \
    --lr 1e-4 \
    --batch_size 3 \
    --epochs 30 \
    --weight_decay 5e-2 \
    --r 128 \
    --lora_alpha 256 \
    --scheduler_type cosine_warmup \
    --warmup_ratio 0.1 \
    --codebook_path /scratch3/allenchou78/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
    --codebook_size 64 \
    --lambda_rd_init 0.8 \
    --peft_method lora_updec \
    --lora_checkpoint_path /scratch3/allenchou78/data_transform/MR_Normal_MR_1_Lora_Updec_23.pth \
    --finetune_mode mr_stage2 \
    --aurora_model small \
    --patch_size 4 \
    --dataset hrrr_regrid \
    --crop_mode "1/16"\
    --use_month \
    --num_workers 4 \
    --multiresolution Only_Half \
    --alpha_1_2 0.005 \
    --alpha_1_4 0.0 \
    --divergence_mode none \
    --div_channel_start 0 \
    --div_channel_end 13 \
    --alpha_divergence 0.0



# --data_dir /scratch4/users/era5_us_regrid \


#ntu
# python /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2/Encoder_Backboneout.py \
#     --mode train \
#     --log_flag \
#     --count_params \
#     --freeze_stage2 \
#     --data_dir /home/aimlab/ylchou109/regrid_hrrr_nc_check \
#     --root_dir /home/aimlab/ylchou109/Allen_Taiwan-Aurora-Foundation-Model/Stage2 \
#     --file_prefix MR_Normal_MR_2_Lora_Updec \
========





# # 108
# python /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3/Encoder_Backboneout.py \
#     --mode train \
#     --log_flag \
#     --count_params \
#     --freeze_Stage3 \
#     --data_dir /scratch3/allenchou78/test_hrrr_regrid_nc \
#     --root_dir /scratch3/allenchou78/Allen_Taiwan-Aurora-Foundation-Model/Stage3 \
#     --file_prefix Div_Hdiv \
>>>>>>>> d4ed210a412df01d14ff1e149f2b68221cb711d1:Stage3/Global_MR/History/Encoder_Backboneout_Test_Global_4096_12mon_projection.sh
#     --leadtime 6 \
#     --rollout_step 1 \
#     --lr 1e-4 \
#     --batch_size 3 \
#     --epochs 30 \
#     --weight_decay 5e-2 \
#     --r 128 \
#     --lora_alpha 256 \
#     --scheduler_type cosine_warmup \
#     --warmup_ratio 0.1 \
<<<<<<<< HEAD:Analysis_Atoms/multiresolution/Encoder_Backboneout_Train_MR_Normal_MR_2_Lora_Updec.sh
#     --codebook_path /home/aimlab/ylchou109/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#     --codebook_size 64 \
#     --lambda_rd_init 0.8 \
#     --peft_method lora_updec \
#     --lora_checkpoint_path \
#     --finetune_mode mr_stage2 \
========
#     --codebook_path /scratch3/allenchou78/Pei_heng_weight/codebook/Noalign-encoder-64K-1mon.pth \
#     --codebook_size 64 \
#     --lambda_rd_init 0.8 \
#     --peft_method lora_strdec \
#     --finetune_mode samescale_d \
>>>>>>>> d4ed210a412df01d14ff1e149f2b68221cb711d1:Stage3/Global_MR/History/Encoder_Backboneout_Test_Global_4096_12mon_projection.sh
#     --aurora_model small \
#     --patch_size 4 \
#     --dataset hrrr_regrid \
#     --crop_mode "1/16"\
#     --use_month \
<<<<<<<< HEAD:Analysis_Atoms/multiresolution/Encoder_Backboneout_Train_MR_Normal_MR_2_Lora_Updec.sh
#     --num_workers 4 \
#     --multiresolution Only_Half \
#     --alpha_1_2 0.005 \
#     --alpha_1_4 0.0 \
#     --divergence_mode none \
#     --div_channel_start 0 \
#     --div_channel_end 13 \
#     --alpha_divergence 0.0

========
#     --num_workers 8 \
#     --multiresolution None \
#     --alpha_1_2 0.0 \
#     --alpha_1_4 0.0 \
#     --divergence_mode horizontal \
#     --alpha_divergence 8e4
>>>>>>>> d4ed210a412df01d14ff1e149f2b68221cb711d1:Stage3/Global_MR/History/Encoder_Backboneout_Test_Global_4096_12mon_projection.sh


# # --data_dir /scratch4/users/era5_us_regrid \
    # --enable_lambda_generator \