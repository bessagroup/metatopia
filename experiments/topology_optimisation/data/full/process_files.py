import glob
import os

import numpy as np


# Specify the directory containing the .npz files
directory = os.path.join(
    os.getcwd(), "experiments/topology_optimisation/data/full/train"
)


# Get a list of all .npz files in the directory
npz_files = glob.glob(os.path.join(directory, "*.npz"))

# Process each .npz file
for npz_file in npz_files:
    # Load the .npz file
    data = np.load(npz_file)

    # Iterate through each key in the .npz file
    for key in data.keys():
        # Create a new .npy filename
        npy_filename = os.path.splitext(npz_file)[0] + f"_{key}.npy"

        # Save the data under the current key to a .npy file
        np.save(npy_filename, data[key])

    print(f"Processed {npz_file}")
