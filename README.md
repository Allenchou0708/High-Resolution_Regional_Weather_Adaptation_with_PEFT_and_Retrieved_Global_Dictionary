# High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary

This repository reproduces the experiments from *High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary* (accepted by IEEE BigData 2026). It adapts a pretrained global weather foundation model to high-resolution regional forecasting while retaining useful global context. The workflow combines LoRA fine-tuning, multi-resolution supervision, and a learned global atmospheric dictionary whose representations are retrieved during regional prediction. On HRRR over CONUS and a distinct Western Pacific region, the method reduces average RMSE by 7% relative to a LoRA-only regional baseline.

The experiment has three components:

- **Stage 1:** LoRA regional adaptation with multi-resolution loss.
- **Stage 2:** Learn a global-context dictionary from ERA5 latent features.
- **Stage 3:** Retrieve dictionary entries and fuse them into regional latent features.

## Environment Setup

The reference environment was inspected from `/scratch3/users/nccu/my_env/new_aurora_env`. It uses Linux, Python 3.10.16, and PyTorch 2.11.0 with CUDA 12.8. The reproducible dependency baseline is [environment.yml](Stage1_and_Stage3/environment_settings/environment.yml). A GPU host with a compatible NVIDIA driver and the NVIDIA Container Toolkit is required for Docker GPU access.

Build the supplied image from the repository root:

```bash
docker build -t weather-adaptation:latest .
```

Start an interactive GPU container. The Stage 1/3 scripts currently contain the author-machine paths shown below, so mount the project, HRRR folders, and weights at those exact container paths, or edit the paths in the scripts before running them.

```bash
PROJECT="$PWD"

docker run --gpus all --rm -it \
  -v "${PROJECT}:/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary" \
  -v /absolute/path/regrid_hrrr_central:/scratch3/users/ylchou109/regrid_hrrr_central:ro \
  -v /absolute/path/regrid_hrrr_east:/scratch3/users/ylchou109/regrid_hrrr_east:ro \
  -v /absolute/path/regrid_hrrr_west:/scratch3/users/ylchou109/regrid_hrrr_west:ro \
  -v /absolute/path/Pei_heng_weight:/scratch3/users/ylchou109/Pei_heng_weight:ro \
  -v /absolute/path/KDD_Best_MODELS:/scratch3/users/ylchou109/KDD_Best_MODELS:ro \
  -w /scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary \
  weather-adaptation:latest
```

Check the environment inside the container:

```bash
python -c "import torch, xarray, peft; print(torch.__version__, torch.cuda.is_available())"
```

The Docker image installs the project baseline and then pins the PyTorch versions observed in the reference environment. To use a local Conda environment instead, create one with the same file; use an explicit target prefix because the YAML records the original machine's prefix:

```bash
conda env create -p /path/to/conda/env \
  -f Stage1_and_Stage3/environment_settings/environment.yml
conda activate /path/to/conda/env
```

## Dataset Download

The regridded HRRR datasets are hosted on Hugging Face: [Allenchou/regrid-hrrr-regional](https://huggingface.co/datasets/Allenchou/regrid-hrrr-regional). They contain Central, East, and West HRRR data for 2021–2024. East and West archives are split into parts and must be reassembled before extraction.

### 1. Install the Hugging Face CLI

```bash
pip install -U huggingface_hub
```

### 2. Download the datasets

```bash
mkdir -p hrrr_dataset
cd hrrr_dataset

hf download Allenchou/regrid-hrrr-regional --repo-type dataset \
  --include "regrid_hrrr_central_*.tar.zst" --local-dir .
hf download Allenchou/regrid-hrrr-regional --repo-type dataset \
  --include "east/*" --local-dir .
hf download Allenchou/regrid-hrrr-regional --repo-type dataset \
  --include "west/*" --local-dir .
```

### 3. Reconstruct and extract the archives

```bash
cat east/east.part-* > regrid_hrrr_east.tar.zst
cat west/west.part-* > regrid_hrrr_west.tar.zst

for archive in regrid_hrrr_central_*.tar.zst regrid_hrrr_east.tar.zst regrid_hrrr_west.tar.zst; do
  tar --use-compress-program=unzstd -xvf "$archive"
done
```

Place the extracted folders where the selected script expects them. By default, the scripts use `/scratch3/users/ylchou109/regrid_hrrr_{central,east,west}`.

# Experiment Prerequisites

Run commands from the repository root. Before launching an experiment, verify the paths configured in the selected shell script. The submitted presets use the following external resources; they are not included in this repository.

| Resource | Used by | Configuration |
| --- | --- | --- |
| HRRR Central/East/West folders | Stage 1 and Stage 3 | `--data_dir` |
| ERA5 13-level global data | Stage 2 | `ROOT_DIR` (default: `/scratch3/users/ylchou109/era5_data/13level_global`) |
| Global LoRA checkpoint | Stage 2 | `LORA_CKPT` |
| Learned codebook checkpoint | Stage 1 and Stage 3 | `--codebook_path` |
| Regional Stage 1 checkpoints | Stage 3 | `--lora_checkpoint_path` |
| Stage checkpoint to evaluate | test scripts | `--test_checkpoint_path` or `CHECKPOINT_PATH` |

All Stage 1/3 presets are three-year training recipes: train on 2021–2023 and validate/test on 2024. Pass the GPU index as the first argument when the script exposes it, for example `bash <script>.sh 0`.

# Stage 1: PEFT with Multi-Resolution Loss Training

Choose one region and run training before its evaluation. The Stage 1 scripts require an existing dictionary checkpoint at `--codebook_path`.

## HRRR Central Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_Central.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_Central.sh 0
```

## HRRR East Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_East.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_East.sh 0
```

## HRRR West Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_West.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_West.sh 0
```

# Stage 2: Global Context Dictionary Learning

Stage 2 uses global ERA5 data rather than HRRR. First initialise the codebook with k-means, then train it. `kmeans.sh` and `train.sh` accept a GPU ID and one of `taiwan`, `east`, `central`, `west`, or `global` as positional arguments. Set `ROOT_DIR` and `LORA_CKPT` to your ERA5 data and global-LoRA checkpoint.

## K-means++

```bash
ROOT_DIR=/absolute/path/era5_data/13level_global \
LORA_CKPT=/absolute/path/Era5-LoRA-2021-2023_9.pth \
bash Stage2/Codebook_encoder/kmeans.sh 0 central
```

The command writes the initial `.npz` codebook under `${ROOT_DIR}/kmeans_*`.

## Dictionary Learning

### Train

Use the same region as k-means so that `train.sh` can locate its generated `.npz` file.

```bash
ROOT_DIR=/absolute/path/era5_data/13level_global \
LORA_CKPT=/absolute/path/Era5-LoRA-2021-2023_9.pth \
bash Stage2/Codebook_encoder/train.sh 0 central
```

### Test

Set `CHECKPOINT_PATH` to the trained dictionary checkpoint to evaluate.

```bash
ROOT_DIR=/absolute/path/era5_data/13level_global \
CHECKPOINT_PATH=/absolute/path/codebook_checkpoint.pth \
bash Stage2/Codebook_encoder/test.sh 0
```

# Stage 3: Dictionary Retrieval for Latent Feature Fusion

Stage 3 fine-tunes the regional model with retrieved dictionary features. Its training presets load the corresponding Stage 1 LoRA checkpoint through `--lora_checkpoint_path`; update that path if your Stage 1 checkpoint is stored elsewhere.

## HRRR Central Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_Central.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_Central.sh 0
```

## HRRR East Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_East.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_East.sh 0
```

## HRRR West Area

### Train

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_West.sh 0
```

### Test

```bash
bash Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_West.sh 0
```
