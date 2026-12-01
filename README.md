# High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary

## KDD run scripts

The delivered run scripts are in `Stage1_and_Stage3/KDD_RUNS`.  Although the
older experiment paths in some scripts say `Stage3`, the runnable source tree
in this repository is `Stage1_and_Stage3`; use that directory as `STAGE_ROOT`.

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
| Central | `bash KDD_RUNS/Stage1/3year/Stage1_Train_3year_Central.sh` | `/scratch3/users/ylchou109/regrid_hrrr_central` |
| West | `bash KDD_RUNS/Stage1/3year/Stage1_Train_3year_West.sh` | `/scratch3/users/ylchou109/regrid_hrrr_west` |
| East | `bash KDD_RUNS/Stage1/3year/Stage1_Train_3year_East.sh` | `/scratch3/users/ylchou109/regrid_hrrr_east` |

The West and East data directories are intentionally configured even though
they do not yet exist.  Those two scripts accept overrides without editing
the files:

```bash
CUDA_VISIBLE_DEVICES=0 DATA_DIR=/path/to/regrid_hrrr_west \
  CODEBOOK_PATH=/path/to/Codebook-4096Kmeans-1922_1_4year.pth \
  bash KDD_RUNS/Stage1/3year/Stage1_Train_3year_West.sh
```

All three Stage 1 training scripts use 2021--2023 for training and 2024 for
validation/testing, lead time 6, and `lora_updec` with `--freeze_stage2`.

### Stage 1: three-year evaluation

| Region | Command |
| --- | --- |
| Central | `bash KDD_RUNS/Stage1/3year/Stage1_Test_3year_Central.sh` |
| East | `bash KDD_RUNS/Stage1/3year/Stage1_Test_3year_East.sh` |
| West | `bash KDD_RUNS/Stage1/3year/Stage1_Test_3year_West.sh` |

These are preserved historical evaluation configurations.  Before submitting
them on this machine, update their `--data_dir`, `--root_dir`,
`--codebook_path`, and `--test_checkpoint_path` values: they still point to
the original `/work/allenchou78/...` experiment locations.

### Stage 3: three-year train and test

The six primary runs are:

| Purpose | Central | East | West |
| --- | --- | --- | --- |
| Train | `Stage3/3year/Stage3_Train_3year_Central.sh` | `Stage3/3year/Stage3_Train_3year_East.sh` | `Stage3/3year/Stage3_Train_3year_West.sh` |
| Test | `Stage3/3year/Stage3_Test_3year_Central.sh` | `Stage3/3year/Stage3_Test_3year_East.sh` | `Stage3/3year/Stage3_Test_3year_West.sh` |

For example:

```bash
bash KDD_RUNS/Stage3/3year/Stage3_Train_3year_Central.sh
bash KDD_RUNS/Stage3/3year/Stage3_Test_3year_Central.sh
```

As with the preserved Stage 1 evaluation scripts, inspect and replace the
hard-coded `--data_dir`, `--root_dir`, codebook, and checkpoint paths before
running on another filesystem.  Training scripts use 2021--2023 for training;
the test scripts load their `--test_checkpoint_path` and evaluate 2024.

### Stage 3: lead-time sweeps

Each script loops over the lead times declared near its top and runs a test
for each value:

```bash
bash KDD_RUNS/Stage3/3year/leadtime/Stage3_Test_3year_Central_leadtimes_12_24.sh
bash KDD_RUNS/Stage3/3year/leadtime/Stage3_Test_3year_Central_leadtimes_48_72.sh
bash KDD_RUNS/Stage3/3year/leadtime/Stage3_Test_3year_East_leadtimes.sh
bash KDD_RUNS/Stage3/3year/leadtime/Stage3_Test_3year_West_leadtimes.sh
```

Note that `Stage3_Test_3year_Central_leadtimes_12_24.sh` currently contains
an East-zone configuration despite its filename; review that configuration
before using it as a Central sweep.

### Stage 3: rollout-step tests

```bash
bash KDD_RUNS/Stage3/3year/rollout_step/Stage3_Test_3year_Central_rollout_4.sh
bash KDD_RUNS/Stage3/3year/rollout_step/Stage3_Test_3year_Central_rollout_10.sh
bash KDD_RUNS/Stage3/3year/rollout_step/Stage3_Test_3year_East_rollout.sh
bash KDD_RUNS/Stage3/3year/rollout_step/Stage3_Test_3year_West_rollout.sh
```

The Central scripts run rollout steps 4 and 10 separately.  East and West
scripts each run both rollout steps 4 and 10 in sequence.  They require the
region-specific Stage 3 checkpoint declared in each script.

## Delivery cleanup

See `UNUSED_FILES_FOR_KDD_RUNS.md` for the conservative, safe-to-remove list
derived from the 20 KDD scripts and their Python import chain.  Do not remove
the files listed there until the external data, codebook, and checkpoints have
been kept available at the paths configured for the selected run.
