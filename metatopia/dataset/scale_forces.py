import glob
import os

import matplotlib.pyplot as plt
import numpy as np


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


directory = "experiments/topology_optimisation/data/new/test"
target_directory = "experiments/topology_optimisation/data/new/test_upscaled"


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
force_files = glob.glob(os.path.join(directory, "*forces.npy"))
normal_files = glob.glob(os.path.join(directory, "*normals.npy"))
vf_files = glob.glob(os.path.join(directory, "*target_vf.npy"))


for i, file in enumerate(vf_files):
    # Load the .npz file
    input = np.load(file)
    name = file.split("/")[-1]
    # scaled_input = process_sample(input)
    np.save(os.path.join(target_directory, name), input)

    print(i)


plt.show()


# forces, normals, strain_energy, target_vf, reference_compliance

# Load a file whose name contains "forces"


# Process each .npz file
