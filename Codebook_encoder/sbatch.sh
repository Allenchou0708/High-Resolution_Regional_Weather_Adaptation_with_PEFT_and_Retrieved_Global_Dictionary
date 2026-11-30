#!/bin/bash
#SBATCH --account=MST114139           # (-A) iService Project ID
#SBATCH --job-name=Code               # (-J) Job name
#SBATCH --partition=normal            # (-p) Slurm partition
#SBATCH --nodes=1                     # (-N) Maximum number of nodes to be allocated
#SBATCH --gpus-per-node=1             # Gpus per node
#SBATCH --cpus-per-task=12            # (-c) Number of cores per MPI task
#SBATCH --ntasks-per-node=1           # Maximum number of tasks on each node
#SBATCH --time=2-00:00:00             # (-t) Wall time limit (days-hrs:min:sec)
#SBATCH --output=jobs/job-%j.out           # (-o) Path to the standard output file
#SBATCH --error=jobs/job-%j.err            # (-e) Path to the standard error file
#SBATCH --mail-type=END,FAIL          # Mail events (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --mail-user=f24094025@gs.ncku.edu.tw  # Where to send mail.  Set this to your email address
source /home/miniconda3/bin/activate aurora
##### for Allen nano
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate aurora
#####

export WANDB_DIR=/work/peiheng0329/wandb_logs/$(date +%Y%m%d_%H%M)
export WANDB_MODE=offline
mkdir -p $WANDB_DIR

srun bash train.sh
#srun bash test.sh