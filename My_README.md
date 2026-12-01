# High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary

This is a project to rerun the experiment in High-Resolution Regional Weather Adaptation with PEFT and Retrieved Global Dictionary, which is accept by IEEE BigData 2026. This project
... (please write an introduction according to my abstract below and then delete the abstract)

{
Recent weather foundation models provide efficient global forecasting, but they often struggle to capture mesoscale atmospheric dynamics driven by localized, complex atmospheric interactions. Regional fine-tuning enhances local accuracy, yet it can weaken access to the planetary-scale context learned during global pretraining, which is helpful for reliable predictions. To address this trade-off, we propose a three-stage framework that adapts a pretrained global weather foundation model to high-resolution regional forecasting with Low-Rank Adaptation (LoRA) fine-tuning, multi-resolution supervision, and retrieved global contextual representations from a learned atmospheric dictionary. Experiments on the High-Resolution Rapid Refresh (HRRR) dataset over the contiguous United States (CONUS) and a meteorologically distinct Western Pacific region achieve an average 7% RMSE reduction compared with a LoRA-Only regional baseline, demonstrating enhanced capabilities in high-resolution regional atmospheric forecasting.
}


## Environment Setup
refer to /scratch3/users/nccu/my_env/new_aurora_env, please teach everyone how to restore the env by docker


## Dataset Download


The regridded HRRR datasets used in this project are available on Hugging Face.

**Hugging Face Dataset:**  
https://huggingface.co/datasets/Allenchou/regrid-hrrr-regional

The dataset includes:

- HRRR Central: 2021–2024
- HRRR East: 2021–2024
- HRRR West: 2021–2024

The data are provided as compressed `.tar.zst` archives.

**Note:** Due to the Hugging Face individual file size limit, the East and West datasets are split into multiple parts. These parts must be downloaded and concatenated before extraction.

### 1. Install Hugging Face CLI

```bash
pip install -U huggingface_hub
```

### 2. Download the datasets

```bash
# Create a directory for the dataset
mkdir -p hrrr_dataset
cd hrrr_dataset

# Download Central datasets
hf download Allenchou/regrid-hrrr-regional \
    --repo-type dataset \
    --include "regrid_hrrr_central_*.tar.zst" \
    --local-dir .

# Download East dataset parts
hf download Allenchou/regrid-hrrr-regional \
    --repo-type dataset \
    --include "east/*" \
    --local-dir .

# Download West dataset parts
hf download Allenchou/regrid-hrrr-regional \
    --repo-type dataset \
    --include "west/*" \
    --local-dir .
```

### 3. Reconstruct the original archives

Concatenate the downloaded parts to reconstruct the original `.tar.zst` archives.

```bash
# Reconstruct East dataset
cat east/east.part-* > regrid_hrrr_east.tar.zst

# Reconstruct West dataset
cat west/west.part-* > regrid_hrrr_west.tar.zst
```

### 4. Extract the datasets

Install Zstandard if it is not already installed.

```bash
sudo apt install zstd
```

Extract the archives:

```bash
tar --use-compress-program=unzstd \
    -xvf regrid_hrrr_east.tar.zst

tar --use-compress-program=unzstd \
    -xvf regrid_hrrr_west.tar.zst
```

The original East and West archives are now reconstructed and extracted.

# Experiment Prerequisite

## move to the path...


# Stage-1 PEFT with Multi-Resolution Loss Training

## HRRR Central Area

### Train

/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_Central.sh

### Test

/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_Central.sh

## HRRR East Area

### Train
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_East.sh


### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_East.sh

## HRRR West Area

### Train
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Train_3year_West.sh

### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage1/3year/Stage1_Test_3year_West.sh


# Stage-2 Global Context Dictionary Learning

## Kmeans++
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage2/Codebook_encoder/kmeans.sh

## Dictionary Learning

### Train
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage2/Codebook_encoder/train.sh

### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage2/Codebook_encoder/test.sh


# Stage-3 Dictionary Retrieval for Latent Feature Fusion

## HRRR Central Area

### Train

/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_Central.sh

### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_Central.sh

## HRRR East Area

### Train
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_East.sh

### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_East.sh

## HRRR West Area

### Train
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Train_3year_West.sh

### Test
/scratch3/users/ylchou109/High-Resolution_Regional_Weather_Adaptation_with_PEFT_and_Retrieved_Global_Dictionary/Stage1_and_Stage3/Training_Testing_Bash/Stage3/3year/Stage3_Test_3year_West.sh

