# Safe-to-remove files for the KDD runs

This list is intentionally conservative.  All 20 shell scripts in
`Stage1_and_Stage3/KDD_RUNS` invoke `Encoder_Backboneout.py`; its import chain
requires `dataset.py`, `dataset_hrrr.py`, `global_context.py`, the complete
`aurora/` package, and the complete `CodeFormer/basicsr/` package.  None of
those required paths appear below.

You can remove the following paths manually without changing the behaviour of
the KDD shell scripts:

```text
Stage1_and_Stage3/Analysis_code_pattern.py
Stage1_and_Stage3/Analysis_fusion.py
Stage1_and_Stage3/Encoder_Backboneout_split_hour.py
Stage1_and_Stage3/NWP_vs_HRRR.py
Stage1_and_Stage3/Test_sh_example.sh
Stage1_and_Stage3/Train_sh_example.sh
Stage1_and_Stage3/dataset_hrrr_nwp06.py
Stage1_and_Stage3/SoftVQ/
Stage1_and_Stage3/visualization/
Stage1_and_Stage3/aurora/Encoder_Backboneout_Train_Global_4096_48mon_projection_ld90_entropy_normal.sh
Stage1_and_Stage3/aurora/model/loha.py
Stage1_and_Stage3/aurora/model/lokr.py
Stage1_and_Stage3/CodeFormer/assets/
Stage1_and_Stage3/CodeFormer/docs/
Stage1_and_Stage3/CodeFormer/inputs/
Stage1_and_Stage3/CodeFormer/inference_codeformer.py
Stage1_and_Stage3/CodeFormer/inference_colorization.py
Stage1_and_Stage3/CodeFormer/inference_inpainting.py
Stage1_and_Stage3/CodeFormer/options/
Stage1_and_Stage3/CodeFormer/scripts/
Stage1_and_Stage3/CodeFormer/web-demos/
```

Do **not** delete these paths for the KDD delivery:

```text
Stage1_and_Stage3/KDD_RUNS/
Stage1_and_Stage3/Encoder_Backboneout.py
Stage1_and_Stage3/dataset.py
Stage1_and_Stage3/dataset_hrrr.py
Stage1_and_Stage3/global_context.py
Stage1_and_Stage3/aurora/
Stage1_and_Stage3/CodeFormer/basicsr/
Stage1_and_Stage3/environment_settings/
```

`aurora/model/aurora_vq.py` imports `vqgan_arch` from
`CodeFormer/basicsr`, and importing `basicsr` initializes several of its
subpackages.  Keeping the entire `basicsr/` directory avoids a fragile partial
prune.  The script runtime also depends on external regional data, codebook
files, and test checkpoints; those are not part of this source-file cleanup
list.
