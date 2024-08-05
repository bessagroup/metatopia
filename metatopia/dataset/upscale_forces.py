import glob
import os
from typing import NamedTuple

import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)


input_dir = "dataset_new/test"
output_dir = "dataset_new_upscaled"

# Load all npz files and turn into a dictionary
import os
import numpy as np
import glob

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


matrix = np.array([[0, 1], [1, 0]])
print(scale_matrix(matrix, 2))

# class NpzFileIterator:
#     def __init__(self, input_dir):
#         self.input_dir = input_dir
#         self.npz_files = self.get_npz_files(input_dir)
#         self.current_file_index = 0

#     def get_npz_files(self, input_dir):
#         return glob.glob(os.path.join(input_dir, "*.npz"))

#     def __iter__(self):
#         return self

#     def __next__(self):
#         if self.current_file_index >= len(self.npz_files):
#             raise StopIteration

#         # Load the current .npz file
#         npz_file = self.npz_files[self.current_file_index]
#         self.current_file_index += 1

#         # Load the .npz file and create a dictionary
#         data = np.load(npz_file)
#         file_dict = {
#             key: data[key]
#             for key in data.keys()
#         }

#         return file_dict


# # Using the iterator
# npz_iterator = NpzFileIterator(input_dir)

# problem = next(npz_iterator)
# print(problem)

# def upscale_problem(problem, factor):
#     pass
    # Apply scaling to forces and normals
    # Leave target_vf unchanged
    # Recalculate strain_energy and initial_compliance



# # Directory containing npz files
# input_dir = "path_to_your_directory"

# # Using the iterator
# npz_iterator = NpzFileIterator(input_dir)
# for dict_key, array in npz_iterator:
#     print(f"Key: {dict_key}, Array: {array}")


# def get_npz_files(directory):
#     """
#     Processes all .npz files in the specified directory.

#     Args:
#     directory (str): Path to the directory containing .npz files.
#     remove_npz (bool): Whether to remove .npz files after processing.
#     """
#     # Get a list of all .npz files in the directory
#     npz_files = glob.glob(os.path.join(directory, "*.npz"))

#     return npz_files

# npz_files = get_npz_files(input_dir)

# print(npz_files)
# # Now, we need to load the npz files and turn them into a dictionary

# # Process each .npz file
# for npz_file in npz_files:
#     # Load the .npz file
#     data = np.load(npz_file)

#     # Iterate through each key in the .npz file
#     for key in data.keys():
#         # Create a new .npy filename
#         npy_filename = os.path.splitext(npz_file)[0] + f"_{key}.npy"





# # directory = "experiments/topology_optimisation/data/new/test"
# # directory = "experiments/topology_optimisation/data/new/test_upscaled"


# def process_sample(input):
#     # Apply scaling to both [:, :, 0] and [:, :, 1]
#     input_0 = input[:, :, 0]
#     input_1 = input[:, :, 1]

#     scaled_0 = scale_matrix(input_0, 2)
#     scaled_1 = scale_matrix(input_1, 2)

#     # Concatenate the scaled matrices along the third dimension
#     scaled = np.stack((scaled_0, scaled_1), axis=-1)

#     return scaled


# # Get a list of all .npy files in the dataset
# force_files = sorted(glob.glob(os.path.join(directory, "*forces.npy")))
# normal_files = sorted(glob.glob(os.path.join(directory, "*normals.npy")))
# vf_files = sorted(glob.glob(os.path.join(directory, "*target_vf.npy")))
# strain_energy_files = sorted(
#     glob.glob(os.path.join(directory, "*strain_energy.npy"))
# )
# compliance_files = sorted(
#     glob.glob(os.path.join(directory, "*reference_compliance.npy"))
# )

# np.random.seed(0)
# Nx, Ny = 128, 128
# Lx, Ly = 64, 64


# class TopOptConfig(NamedTuple):
#     Nx: int
#     Ny: int
#     Lx: float
#     Ly: float
#     young: float
#     poisson: float
#     young_min: float
#     penalty: float
#     r_min: float


# to_cfg = TopOptConfig(
#     Nx=Nx,
#     Ny=Ny,
#     Lx=Lx,
#     Ly=Ly,
#     young=1.0,
#     poisson=0.3,
#     young_min=1e-9,
#     penalty=3.0,
#     r_min=2.0,
# )

# import metatopia as mtp

# solver = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)


# def process_strain_energy(ce):
#     # Clip negative zero values
#     if np.min(ce) < 0:
#         print("Negative value found")
#         print(np.min(ce))
#     offset = 1e-4
#     ce += offset

#     ce = np.log(ce)
#     ce = 2.0 * (ce - np.min(ce)) / (np.max(ce) - np.min(ce)) - 1.0
#     return ce


# for i, (
#     forces_f,
#     normals_f,
#     target_vf_f,
#     ref_compliance_f,
#     strain_energy_f,
# ) in enumerate(
#     zip(
#         force_files,
#         normal_files,
#         vf_files,
#         compliance_files,
#         strain_energy_files,
#     )
# ):
#     # Load the .npy files
#     force = np.load(forces_f)
#     normal = np.load(normals_f)
#     target_vf = np.load(target_vf_f)
#     ref_compliance = np.load(ref_compliance_f)

#     problem = {
#         "forces": force,
#         "normals": normal,
#         "target_vf": target_vf,
#     }

#     ref_design = jnp.ones(shape=(Nx, Ny)) * target_vf
#     init_compliance, ce = solver(ref_design, problem)

#     ce = process_strain_energy(ce)

#     compliance_name = ref_compliance_f.split("/")[-1]
#     strain_energy_name = strain_energy_f.split("/")[-1]

#     print("Proceesing file: ", i)

#     np.save(os.path.join(directory, compliance_name), init_compliance)
#     np.save(os.path.join(directory, strain_energy_name), ce)

#     # print(ref_design)
#     # # Load the .npz file
#     # input = np.load(file)
#     # name = force_file.split("/")[-1]

#     # np.save(os.path.join(directory, name), input)

#     # print(i)


# plt.show()


# forces, normals, strain_energy, target_vf, reference_compliance

# Load a file whose name contains "forces"


# Process each .npz file
