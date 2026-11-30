#!/bin/bash
for i in $(seq 0 243); do
    python /scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Analysis_Atoms/analysis_atoms/analysis_atom_choice.py \
        --num_atoms 4096 \
        --patch_size 4 \
        --test_batch_size 3 \
        --regrid_hrrr_data_path "/scratch4/users/hrrr/regrid_hrrr_central/2024/202401/20240101/2024010100_sfc.nc" \
        --atom_meaning_path "/scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Analysis_Atoms/analysis_atoms_log/atoms_meaning_image/2023011506" \
        --save_atom_choice_dir "/scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Analysis_Atoms" \
        --atom_choice_path "/scratch3/users/ylchou109/Allen_Backup_for_new_Global_MR/Allen_Taiwan-Aurora-Foundation-Model/Stage3/analysis_atoms_log/l1_0.2/atoms_choice/${i}.pt" 
done