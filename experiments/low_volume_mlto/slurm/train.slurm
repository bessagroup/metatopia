#!/bin/bash -l

# Thor partition compute or gpu
#SBATCH --partition=gpu

# The name of the script is myjob
#SBATCH --job-name="low_vf_top"

# The wall-clock time will be given to this job
#SBATCH --time=120:00:00

# Number of nodes
#SBATCH --nodes=1
#SBATCH --nodelist=gnode03

# Output file
#SBATCH --output=logs/train-%j.out

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate the conda environment
conda activate metatopia_env

# Local path of folder scratch
SCRATCHDIR=$HOME/scratch

cd $SCRATCHDIR/metatopia/experiments/low_volume_mlto

# Create filtered dataset (symlinks) if it doesn't exist yet
python filter_dataset.py

python meta_train.py
