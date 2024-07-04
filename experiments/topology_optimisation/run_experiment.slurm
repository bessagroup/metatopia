#!/bin/bash -l

# Thor partition compute or gpu
#SBATCH --partition=gpu

# The name of the script is myjob
#SBATCH --job-name="top"

# The wall-clock time will be given to this job
#SBATCH --time=48:00:00

# Number of nodes
#SBATCH --nodes=1
#SBATCH --nodelist=gnode04

# Activate the conda environment
conda activate jax

# Local path of folder scratch
SCRATCHDIR=$HOME/scratch

cd $SCRATCHDIR/metatopia/experiments/topology_optimisation
python meta_train.py +experiment=tuned_reptile