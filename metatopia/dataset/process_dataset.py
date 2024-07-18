import glob
import os

import numpy as np


def process_files(directory, remove_npz=False):
    """
    Processes all .npz files in the specified directory.

    Args:
    directory (str): Path to the directory containing .npz files.
    remove_npz (bool): Whether to remove .npz files after processing.
    """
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

        # Optionally remove the .npz file
        if remove_npz:
            os.remove(npz_file)
            print(f"Removed {npz_file}")

        


if __name__ == "__main__":
    directory = "experiments/topology_optimisation/data/new/train"
    process_files(directory, remove_npz=True)