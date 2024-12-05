#!/bin/bash -l

# Thor partition compute or gpu
#SBATCH --partition=gpu

# The name of the script is myjob
#SBATCH --job-name="top"

# The wall-clock time will be given to this job
#SBATCH --time=120:00:00

# Number of nodes
#SBATCH --nodes=1
#SBATCH --nodelist=gnode03

# Activate the conda environment
conda activate jax

# Local path of folder scratch
SCRATCHDIR=$HOME/scratch

cd $SCRATCHDIR/metatopia/experiments/meta_topology_optimization
python meta_train.py