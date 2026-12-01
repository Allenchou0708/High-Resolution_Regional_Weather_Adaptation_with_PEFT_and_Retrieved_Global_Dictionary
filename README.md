# High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary

This is a project...

{
Recent weather foundation models provide efficient global forecasting, but they often struggle to capture mesoscale atmospheric dynamics driven by localized, complex atmospheric interactions. Regional fine-tuning enhances local accuracy, yet it can weaken access to the planetary-scale context learned during global pretraining, which is helpful for reliable predictions. To address this trade-off, we propose a three-stage framework that adapts a pretrained global weather foundation model to high-resolution regional forecasting with Low-Rank Adaptation (LoRA) fine-tuning, multi-resolution supervision, and retrieved global contextual representations from a learned atmospheric dictionary. Experiments on the High-Resolution Rapid Refresh (HRRR) dataset over the contiguous United States (CONUS) and a meteorologically distinct Western Pacific region achieve an average 7% RMSE reduction compared with a LoRA-Only regional baseline, demonstrating enhanced capabilities in high-resolution regional atmospheric forecasting.
}




## KDD run scripts

The delivered run scripts are in `Stage1_and_Stage3/Training_Testing_Bash`.
Use `Stage1_and_Stage3` as `STAGE_ROOT`.

```bash
PROJECT_ROOT=/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary
STAGE_ROOT="$PROJECT_ROOT/Stage1_and_Stage3"
cd "$STAGE_ROOT"
```

Before launching a run, activate an environment containing the dependencies in
`environment_settings/environment.yml` (including PyTorch/CUDA, `peft`,
`wandb`, xarray, and the scientific Python stack).  Each run also needs:

- regional HRRR data at the script's `--data_dir`;
- the codebook file passed through `--codebook_path`;
- a trained checkpoint for every script with `--mode testing`.

Training writes logs, metrics, and weights below
`$STAGE_ROOT/{logs,metrics,weights}`.  Set `CUDA_VISIBLE_DEVICES` before
launching when a specific GPU is required, for example
`CUDA_VISIBLE_DEVICES=0 bash ...`.

### Stage 1: three-year training

Run one of the following commands from `$STAGE_ROOT`.

| Region | Command | Dataset |
| --- | --- | --- |
| Central | `bash Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_Central.sh` | `/scratch3/users/ylchou109/regrid_hrrr_central` |
| West | `bash Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_West.sh` | `/scratch3/users/ylchou109/regrid_hrrr_west` |
| East | `bash Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_East.sh` | `/scratch3/users/ylchou109/regrid_hrrr_east` |

The West and East data directories are intentionally configured even though
they do not yet exist.  Those two scripts accept overrides without editing
the files:

```bash
CUDA_VISIBLE_DEVICES=0 DATA_DIR=/path/to/regrid_hrrr_west \
  CODEBOOK_PATH=/path/to/Codebook-4096Kmeans-1922_1_4year.pth \
  bash Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_West.sh
```

All three Stage 1 training scripts use 2021--2023 for training and 2024 for
validation/testing, lead time 6, and `lora_updec` with `--freeze_stage2`.

### Stage 1: three-year evaluation

| Region | Command |
| --- | --- |
| Central | `bash Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_Central.sh` |
| East | `bash Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_East.sh` |
| West | `bash Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_West.sh` |

The scripts use this account's regional data locations, project root, codebook,
and three-year Stage2 checkpoints. East and West runs become available after
their corresponding regional datasets have been created.

### Stage 3: three-year train and test

The six primary runs are:

| Purpose | Central | East | West |
| --- | --- | --- | --- |
| Train | `Stage3/3year/Stage3_Train_3year_Central.sh` | `Stage3/3year/Stage3_Train_3year_East.sh` | `Stage3/3year/Stage3_Train_3year_West.sh` |
| Test | `Stage3/3year/Stage3_Test_3year_Central.sh` | `Stage3/3year/Stage3_Test_3year_East.sh` | `Stage3/3year/Stage3_Test_3year_West.sh` |

For example:

```bash
bash Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_Central.sh
bash Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_Central.sh
```

Training scripts use 2021--2023 for training; test scripts load their
`--test_checkpoint_path` and evaluate 2024. East and West require their
configured regional datasets to exist.

## Delivery cleanup

See `UNUSED_FILES_FOR_KDD_RUNS.md` for the conservative, safe-to-remove list
derived from the 12 delivery scripts and their Python import chain. Do not remove
the files listed there until the external data, codebook, and checkpoints have
been kept available at the paths configured for the selected run.
