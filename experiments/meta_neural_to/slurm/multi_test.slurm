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

# Output file
#SBATCH --output=logs/multi_test-%j.out

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate the conda environment
conda activate metatopia_env

# Let cuDNN get scratch space for large f64 convs (e.g. 256x256 cone filter),
# and fall back off the strict conv algorithm picker if autotune fails.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_strict_conv_algorithm_picker=false --xla_gpu_force_compilation_parallelism=1"

# Suppress C++ error tracebacks from pjrt/XLA — failed batches are caught and
# logged as one-line warnings by our own code.
export TF_CPP_MIN_LOG_LEVEL=3
export GLOG_minloglevel=3

# Local path of folder scratch
SCRATCHDIR=$HOME/scratch

cd $SCRATCHDIR/metatopia/experiments/meta_neural_to
python meta_test.py --multirun