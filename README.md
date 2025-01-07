metatopia
------
***

[![GitHub license](https://img.shields.io/badge/license-BSD-blue)](https://github.com/bessagroup/metatopia)

[**Docs**](https://f3dasm.readthedocs.io/)
| [**Installation**](https://f3dasm.readthedocs.io/en/latest/rst_doc_files/general/installation.html)
| [**GitHub**](https://github.com/bessagroup/metatopia)

## Summary

Metatopia is a JAX library dedicated for meta-learning research in neural topology optimization. Features include
- Optimization-based meta-learners like `MAML` and `Reptile`
- Filtering system which enables learning a subset of the parameters during adaptation (ANIL, BOIL and CAVIA)
- Neural network models for representing structural designs (`Siren`, `ModulatedSiren`, etc.)
- Tools for creating topology optimization tasks with pseudorandom boundary conditions.
- Forward solver and filters used in topology optimization (for now limited to compliance minimization)
- Integration with [hydra](https://hydra.cc/) to easily configure and run experiments.

## Installation
Clone the repository from GitHub using the following command:
```
git clone git@github.com:bessagroup/metatopia.git
```
Set up a conda environment with Python 3.10, and install the latest version of JAX. Detailed instructions for JAX installation can be found here: 
https://jax.readthedocs.io/en/latest/installation.html. We reccomend installing the GPU version of JAX.
```
cd metatopia
conda create --name metatopia_env python=3.10
conda activate metatopia_env
pip install "jax[cuda12]"==0.4.31
```

Install the package with all requirements
```
cd metatopia
pip install -e .
```
Install NVIDIA DALI (optional), a GPU-accelerated library for data loading (assuming CUDA 12.x):
```
pip install --extra-index-url https://pypi.nvidia.com  --upgrade nvidia-dali-cuda120
```

## Getting started
Instructions for getting started with metatopia are available [here](https://bessagroup.github.io/metatopia). Alternatively, you can check out the `experiments` folder, containing examples to get you familiar with the framework.

## Statement of need
Engineers learn from every design they create, building intuition that helps them quickly identify promising solutions for new problems. Topology optimization (TO) - a well-established computational method for designing structures with optimized performance - lacks this ability to learn from experience. Existing approaches treat design tasks in isolation, starting from a "blank canvas" design for each new problem and often requiring many computationally expensive iterations to converge, even when solving similar problems like optimizing structures with varying load conditions or material constraints. Metatopia bridges this gap by combining topology optimization with meta-learning techniques. Built on JAX's efficient automatic differentiation and acceleration capabilities, it enables optimization algorithms to learn general-purpose design strategies from collections of related problems, rapidly adapt to new design scenarios, and transfer knowledge between similar design tasks, thereby reducing computational overhead and accelerating the design process.


## Authorship 
This package was created by Igor Kuszczak (igor.kuszczak.18@ucl.ac.uk). 

## Community Support

If you find any **issues, bugs or problems** in the code, please use the [GitHub issue tracker](https://github.com/bessagroup/metatopia/issues) to report them.

## License
Copyright 2025, Igor Kuszczak

All rights reserved.

This project is licensed under the BSD 3-Clause License. See [LICENSE](https://github.com/bessagroup/metatopia/blob/main/LICENSE) for the full license text.