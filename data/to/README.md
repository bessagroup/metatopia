# Dataset for meta-neural TO
This is the dataset used in "Meta-neural Topology Optimization: Knowledge Infusion with Meta-learning" paper.
## Structure
This directory contains several subdirectories, each representing a different meta-dataset. The target folder structure is:
```
metatopia/data/to/
├── train/       # Meta-train dataset with 30k tasks 
├── test_id/     # In-distribution meta-test set with 1k tasks
├── test_ood/    # Out-of-distribution meta-test set with 1k tasks
├── test_cr/     # Cross-resolution meta-test set with 1k tasks
└── valid/       # Validation dataset with 100 tasks
```
Each task dataset has a corresponding `.yaml` file with the TO properties.  

## File format
Each task is represented by 6 distinct numpy (.npy) files
- `*_forces.npy` and `*_normals.npy`: description of the boundary conditions
- `*_reference_compliance.npy` and `*_strain__energy.npy`: compliance and strain energy field for the reference uniform density design
- `*_target_vf.npy`: target volume fraction
- `*_id.npy`: unique task id

**Important:** This dataset structure is specifically designed for use with NVIDIA DALI dataloader. The consistent naming pattern and file organization facilitate efficient parallel loading and processing with DALI pipelines. We reccomend using the data loader implemented in `metatopia\metatopia\dataset\to`.

## Installation
1. Download the ZIP files from Zenodo
2. Extract the contents to the following location in your project:

```
metatopia/data/to/
```