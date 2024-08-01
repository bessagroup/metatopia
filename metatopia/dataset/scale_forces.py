import glob
import os
from typing import NamedTuple

import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)


def scale_matrix(matrix, factor):
    # New matrix with double the size in each dimension
    rows, cols = matrix.shape
    scaled_matrix = np.zeros((rows * factor - 1, cols * factor - 1))

    # Find indices of nonzero elements in the original matrix
    nonzero_indices = np.nonzero(matrix)

    # Calculate new indices for the nonzero elements in the doubled matrix
    new_indices = (nonzero_indices[0] * factor, nonzero_indices[1] * factor)

    # Assign nonzero elements to their new positions
    scaled_matrix[new_indices] = matrix[nonzero_indices]
    return scaled_matrix


# directory = "experiments/topology_optimisation/data/new/test"
directory = "experiments/topology_optimisation/data/new/test_upscaled"


def process_sample(input):
    # Apply scaling to both [:, :, 0] and [:, :, 1]
    input_0 = input[:, :, 0]
    input_1 = input[:, :, 1]

    scaled_0 = scale_matrix(input_0, 2)
    scaled_1 = scale_matrix(input_1, 2)

    # Concatenate the scaled matrices along the third dimension
    scaled = np.stack((scaled_0, scaled_1), axis=-1)

    return scaled


# Get a list of all .npy files in the dataset
force_files = sorted(glob.glob(os.path.join(directory, "*forces.npy")))
normal_files = sorted(glob.glob(os.path.join(directory, "*normals.npy")))
vf_files = sorted(glob.glob(os.path.join(directory, "*target_vf.npy")))
strain_energy_files = sorted(
    glob.glob(os.path.join(directory, "*strain_energy.npy"))
)
compliance_files = sorted(
    glob.glob(os.path.join(directory, "*reference_compliance.npy"))
)

np.random.seed(0)
Nx, Ny = 128, 128
Lx, Ly = 64, 64


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    young: float
    poisson: float
    young_min: float
    penalty: float
    r_min: float


to_cfg = TopOptConfig(
    Nx=Nx,
    Ny=Ny,
    Lx=Lx,
    Ly=Ly,
    young=1.0,
    poisson=0.3,
    young_min=1e-9,
    penalty=3.0,
    r_min=2.0,
)

import metatopia as mtp

solver = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)


def process_strain_energy(ce):
    # Clip negative zero values
    if np.min(ce) < 0:
        print("Negative value found")
        print(np.min(ce))
    offset = 1e-4
    ce += offset

    ce = np.log(ce)
    ce = 2.0 * (ce - np.min(ce)) / (np.max(ce) - np.min(ce)) - 1.0
    return ce


for i, (
    forces_f,
    normals_f,
    target_vf_f,
    ref_compliance_f,
    strain_energy_f,
) in enumerate(
    zip(
        force_files,
        normal_files,
        vf_files,
        compliance_files,
        strain_energy_files,
    )
):
    # Load the .npy files
    force = np.load(forces_f)
    normal = np.load(normals_f)
    target_vf = np.load(target_vf_f)
    ref_compliance = np.load(ref_compliance_f)

    problem = {
        "forces": force,
        "normals": normal,
        "target_vf": target_vf,
    }

    ref_design = jnp.ones(shape=(Nx, Ny)) * target_vf
    init_compliance, ce = solver(ref_design, problem)

    ce = process_strain_energy(ce)

    compliance_name = ref_compliance_f.split("/")[-1]
    strain_energy_name = strain_energy_f.split("/")[-1]

    print("Proceesing file: ", i)

    np.save(os.path.join(directory, compliance_name), init_compliance)
    np.save(os.path.join(directory, strain_energy_name), ce)

    # print(ref_design)
    # # Load the .npz file
    # input = np.load(file)
    # name = force_file.split("/")[-1]

    # np.save(os.path.join(directory, name), input)

    # print(i)


plt.show()


# forces, normals, strain_energy, target_vf, reference_compliance

# Load a file whose name contains "forces"


# Process each .npz file
